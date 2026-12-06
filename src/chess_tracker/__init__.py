# Main call. Calls all other methods as needed.
# Configuration through cli arguments. (Board Type.)
# Run from the repository root: uv sync && uv run chess-tracker
import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from chess_tracker.config import BOARD_SETS, PROJECT_ROOT
from chess_tracker.game.tracker import Tracker
from chess_tracker.io import load, set_photos
from chess_tracker.types import BLACK, WHITE, Observation
from chess_tracker.vision import AlignmentError, calibrate, classify, observe, observe_image, train

# Photos with fewer RANSAC inliers are flagged as unreliable (see docs/03_method-plan.md, step 3).
MIN_INLIERS = 80


def board_text(obs: Observation, types: np.ndarray) -> str:
    """Return the observed board as 8 text lines, rank 8 at the top: upper case = white, lower case = black, . = empty."""

    def symbol(rank: int, file: int) -> str:
        """Return the letter of one square, e.g. "N" for a white knight, "p" for a black pawn."""
        color = int(obs.color[rank, file])
        return types[rank, file] if color == WHITE else types[rank, file].lower() if color == BLACK else "."

    return "\n".join(
        f"{rank + 1} " + " ".join(symbol(rank, file) for file in range(8)) for rank in range(7, -1, -1)
    ) + "\n  a b c d e f g h"


def images(photos: list[Path], video: Path | None) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (name, image at work size) of every photo from 1 on, or of every keyframe of the video."""
    if video is None:
        for photo in photos[1:]:
            yield photo.name, load(photo)
        return
    # Imported here, so the photo run does not depend on the video modules.
    from chess_tracker.keyframes import keyframes
    from chess_tracker.video import read_frames
    for frame in keyframes(read_frames(video)):
        yield frame.source, frame.image


def main() -> None:
    """Calibrate on photos 0 and 1 of the chosen set, then print the observed board of every photo from 1 on.

    With --video, the keyframes of the video take the place of the photos from 1 on. The video must show the board
    of the chosen set and start with the start position; calibration still uses photos 0 and 1 of the set.
    """
    parser = argparse.ArgumentParser(description="Recognise the board state on the photos of one chess set.")
    parser.add_argument("--set", required=True, choices=sorted(BOARD_SETS), help="folder name in data/chess")
    parser.add_argument("--video", type=Path, help="video of the same board, starting at the start position")
    parser.add_argument("--show", action="store_true", help="show a debug image per photo")
    args = parser.parse_args()

    photos = set_photos(args.set)
    calib = calibrate(args.set, photos[0], photos[1])
    print(f"{args.set}: rotation {calib.rotation * 90}°, colour threshold {calib.color_threshold:.0f}")
    if not calib.a1_dark:
        print("warning: a1 is not a dark square - check the orientation or the board")
    print()

    # Step 7: the 32 pieces of the start photo are the training examples for the piece types.
    model = train(observe(photos[1], calib), calib)
    tracker = Tracker()
    # Photo 1 (start position) is included as a check: it must show ranks 1-2 white and 7-8 black.
    # A video replaces photos 1 and later: its first keyframe is the start position.
    for name, image in images(photos, args.video):
        try:
            obs = observe_image(image, calib, name)
        except AlignmentError as err:
            print(f"{name}: skipped, {err}\n")
            continue
        flag = "  UNRELIABLE" if obs.inliers < MIN_INLIERS else ""
        print(f"{name}: {int(obs.occupancy.sum())} pieces, {obs.inliers} inliers{flag}")
        types = classify(obs, calib, model)
        row = tracker.update(obs, types)
        print(board_text(obs, types))
        print(f"-> {row['move']}" + (f": {row['reason']}" if row["reason"] else "") + "\n")
        if args.show:
            # Imported here, so matplotlib only loads when debug images are wanted.
            from chess_tracker.debug import draw_observation, show
            show([draw_observation(obs, calib)], [name], size=6)
    out_path = PROJECT_ROOT / "data" / "moves"
    if not out_path.exists():
        out_path.mkdir(parents=True)
    out = out_path / (f"{args.set}-{args.video.stem}.csv" if args.video else f"{args.set}.csv")

    tracker.write_csv(out)
    print(f"move table written to {out}")
