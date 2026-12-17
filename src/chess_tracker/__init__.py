# Main call. Calls all other methods as needed.
# Configuration through cli arguments. (Board Type.)
# Run from the repository root: uv sync && uv run chess-tracker
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from chess_tracker.config import BOARD_SETS, PROJECT_ROOT
from chess_tracker.game.tracker import MirrorTracker
from chess_tracker.io import load, set_photos
from chess_tracker.types import BLACK, WHITE, Calibration, Observation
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


def process(name: str, image: np.ndarray, calib: Calibration, model: tuple, tracker: MirrorTracker,
            show: bool) -> Observation | None:
    """Recognise one photo or keyframe, update the tracker and print the result. None if alignment failed."""
    try:
        obs = observe_image(image, calib, name)
    except AlignmentError as err:
        print(f"{name}: skipped, {err}\n")
        return None
    flag = "  UNRELIABLE" if obs.inliers < MIN_INLIERS else ""
    print(f"{name}: {int(obs.occupancy.sum())} pieces, {obs.inliers} inliers{flag}")
    types = classify(obs, calib, model)
    row = tracker.update(obs, types)
    print(board_text(obs, types))
    print(f"-> {row['move']}" + (f": {row['reason']}" if row["reason"] else "") + "\n")
    if show:
        # Imported here, so matplotlib only loads when debug images are wanted.
        from chess_tracker.debug import draw_observation, show as show_images
        show_images([draw_observation(obs, calib)], [name], size=6)
    return obs


def run_video(video: Path | int, set_name: str, calib: Calibration | None, tracker: MirrorTracker, show: bool,
              out: Path | None) -> None:
    """Process every keyframe of the video; with out, also write the annotated video there.

    video: a video file, or a camera number for a live game. A camera shows the annotated picture in a window
    until q or Esc is pressed there (or Ctrl+C in the terminal).
    calib None: calibrate from the video itself, which must then start with the empty board (video_calibration).
    """
    # Imported here, so the photo run does not depend on the video modules.
    import cv2

    from chess_tracker.annotate import compose, game_text
    from chess_tracker.debug import draw_observation
    from chess_tracker.keyframes import KeyframeDetector
    from chess_tracker.video import SAMPLE_FPS, read_camera, read_frames
    from chess_tracker.video_calibration import VideoCalibrator, relight

    # Same sampling with and without --out, so the output video never changes which keyframes are found.
    fps = SAMPLE_FPS
    detector, writer, warped, last = KeyframeDetector(), None, None, "waiting for the first still board"
    calibrator = VideoCalibrator(set_name) if calib is None else None
    # Piece type model, trained once the start position is found.
    model = None
    live = isinstance(video, int)
    if live:
        print(f"camera {video}: press q or Esc in the window to end the game\n")
    frames = read_camera(video, sample_fps=fps) if live else read_frames(video, sample_fps=fps)
    try:
        for frame in frames:
            keyframe = detector.update(frame)
            if keyframe is not None and model is None:
                if calibrator is None:
                    # Geometry from the photos; the first keyframe is the start position and gives the light.
                    calib = relight(calib, keyframe.image)
                else:
                    calib = calibrator.update(keyframe)
                if calib is None:
                    last = f"{keyframe.timestamp:.1f}s: " + ("empty board found, waiting for the start position"
                                                           if calibrator.empty is keyframe else "setting up")
                else:
                    # Step 7: the 32 pieces of the start position are the training examples for the piece types.
                    model = train(observe_image(keyframe.image, calib, keyframe.source), calib)
            if keyframe is not None and model is not None:
                obs = process(keyframe.source, keyframe.image, calib, model, tracker, show)
                if obs is not None:
                    # Turn the warped board so a1 is bottom-left, like the position diagram next to it.
                    warped = np.rot90(draw_observation(obs, calib), calib.rotation).copy()
                    row = tracker.rows[-1]
                    last = f"{keyframe.timestamp:.1f}s: " + (f"INVALID ({row['reason'][:40]})"
                                                           if row["reason"] else row["move"])
            if out is None and not live:
                continue
            state = "hand / motion" if detector.moving else "board still"
            game = game_text(tracker.board, 60) + ("   (board read mirrored)" if tracker.mirrored else "")
            lines = [f"{frame.timestamp:6.1f}s   {state}   last: {last}", game]
            image = compose(frame.image, warped, tracker.board, lines, tracker.mirrored)
            if out is not None:
                if writer is None:
                    # cv2.VideoWriter: writes frames to a video file; mp4v is a codec every OpenCV build can write.
                    size = (image.shape[1], image.shape[0])
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise RuntimeError(f"cannot write video: {out}")
                writer.write(image)
            if live:
                # cv2.imshow: shows the picture in a window; waitKey draws it and returns the pressed key (-1: none).
                cv2.imshow(f"chess-tracker - camera {video} (q: end)", image)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        # Ctrl+C ends a live game like q does; the moves so far are still written.
        if not live:
            raise
    finally:
        # Closes the camera right away, not only when the generator is garbage collected.
        frames.close()
        if writer is not None:
            writer.release()
            print(f"annotated video written to {out}")
        if live:
            cv2.destroyAllWindows()
            # On macOS the window only closes once the event loop has run again.
            cv2.waitKey(1)


def main() -> None:
    """Calibrate on photos 0 and 1 of the chosen set, then print the observed board of every photo from 1 on.

    With --video, the keyframes of the video take the place of the photos from 1 on. The video must show the board
    of the chosen set and start with the start position; calibration uses photos 0 and 1 of the set, or with
    --calibrate-from-video the empty board and the start position at the beginning of the video.
    With --camera, the same runs live on the picture of a camera (webcam or document camera) in a window.
    """
    parser = argparse.ArgumentParser(description="Recognise the board state on the photos of one chess set.")
    parser.add_argument("--set", required=True, choices=sorted(BOARD_SETS), help="folder name in data/chess")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="video of the same board, starting at the start position")
    source.add_argument("--camera", type=int, metavar="N",
                        help="follow a game live on camera N (0 = built-in webcam, 1 = usually a USB camera); "
                             "end it with q or Esc in the window")
    parser.add_argument("--out", type=Path, help="with --video or --camera: write an annotated video to this .mp4 file")
    parser.add_argument("--calibrate-from-video", action="store_true",
                        help="with --video or --camera: the picture starts with the empty board, then the start "
                             "position; photos 0 and 1 of the set are not used")
    parser.add_argument("--show", action="store_true", help="show a debug image per photo")
    args = parser.parse_args()
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be 0 or higher")
    # The video file or camera number; None for the photos of the set.
    video = args.video if args.camera is None else args.camera
    if video is None and (args.out is not None or args.calibrate_from_video):
        parser.error("--out and --calibrate-from-video need --video or --camera")
    # Name of the move table: a live game gets its start time, like a phone video (e.g. live-20261217_101500).
    name = (f"live-{datetime.now():%Y%m%d_%H%M%S}" if args.camera is not None
            else args.video.stem if args.video else None)

    tracker = MirrorTracker()
    if args.calibrate_from_video:
        # The video itself shows the empty board first, then the start position.
        run_video(video, args.set, None, tracker, args.show, args.out)
    else:
        photos = set_photos(args.set)
        calib = calibrate(args.set, photos[0], photos[1])
        print(f"{args.set}: rotation {calib.rotation * 90}°, colour threshold {calib.color_threshold:.0f}")
        if not calib.a1_dark:
            print("warning: a1 is not a dark square - check the orientation or the board")
        print()
        if video is None:
            # Step 7: the 32 pieces of the start photo are the training examples for the piece types.
            model = train(observe(photos[1], calib), calib)
            # Photo 1 (start position) is included as a check: it must show ranks 1-2 white and 7-8 black.
            for photo in photos[1:]:
                process(photo.name, load(photo), calib, model, tracker, args.show)
        else:
            # A video replaces photos 1 and later: its first keyframe is the start position.
            run_video(video, args.set, calib, tracker, args.show, args.out)
    out_path = PROJECT_ROOT / "data" / "moves"
    if not out_path.exists():
        out_path.mkdir(parents=True)
    out = out_path / (f"{args.set}-{name}.csv" if name else f"{args.set}.csv")

    if tracker.mirrored:
        print("note: the moves fit the board mirrored (a <-> h) better, e.g. king and queen swapped at setup; "
              "moves are named on the mirrored board")
    tracker.write_csv(out)
    print(f"move table written to {out}")
