"""Compare the recognised boards and moves with the hand-labelled moves in data/truth/<set>.csv.

Run from the repository root: `uv run python -m chess_tracker.evaluation.metrics`

The truth files hold one row per photo with the move played since the previous photo: a move in SAN, "-" for no
move, "?" when the photo cannot be labelled with a legal move (from there on the photos are not scored).
"""
import csv
from dataclasses import dataclass

import chess
import numpy as np

from chess_tracker.config import BOARD_SETS, PROJECT_ROOT
from chess_tracker.game.tracker import MirrorTracker, color_grid
from chess_tracker.io import set_photos
from chess_tracker.vision import AlignmentError, calibrate, classify, observe, train

TRUTH_DIR = PROJECT_ROOT / "data" / "truth"


def read_truth(set_name: str) -> dict[str, str]:
    """Return {photo name: move} from the truth file of a set."""
    with open(TRUTH_DIR / f"{set_name}.csv", newline="") as f:
        return {row["photo"]: row["move"] for row in csv.DictReader(f)}


def type_grid(board: chess.Board) -> np.ndarray:
    """Return the 8x8 piece letters (P, N, B, R, Q, K, "" = empty) of a board in board coordinates."""
    grid = np.full((8, 8), "", "<U1")
    for square, piece in board.piece_map().items():
        grid[chess.square_rank(square), chess.square_file(square)] = piece.symbol().upper()
    return grid


@dataclass
class Score:
    """Counts for one set; see report() for what they mean."""
    photos: int = 0
    squares_correct: int = 0
    pieces: int = 0
    types_correct: int = 0
    moves: int = 0
    moves_found: int = 0
    wrong_moves: int = 0
    missed_moves: int = 0
    positions_correct: int = 0

    def add(self, other: "Score") -> None:
        """Add the counts of another set."""
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def report(self) -> str:
        """Return the scores as text."""
        def pct(a: int, b: int) -> str:
            return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"
        return (f"  squares (colour or empty) correct: {pct(self.squares_correct, 64 * self.photos)}\n"
                f"  piece types correct:              {pct(self.types_correct, self.pieces)}\n"
                f"  moves found:                      {pct(self.moves_found, self.moves)}\n"
                f"  wrong moves played:               {self.wrong_moves}\n"
                f"  moves missed at the end:          {self.missed_moves}\n"
                f"  tracked position correct:         {pct(self.positions_correct, self.photos)}")


def evaluate(set_name: str) -> Score:
    """Run the photo pipeline and tracker on one set and score it against the truth file."""
    truth = read_truth(set_name)
    photos = set_photos(set_name)
    calib = calibrate(set_name, photos[0], photos[1])
    model = train(observe(photos[1], calib), calib)
    tracker, true_board, score = MirrorTracker(), chess.Board(), Score()
    for photo in photos[1:]:
        label = truth[photo.name]
        if label == "?":
            break
        if label != "-":
            true_board.push_san(label)
            score.moves += 1
        try:
            obs = observe(photo, calib)
        except AlignmentError:
            continue
        types = classify(obs, calib, model)
        tracker.update(obs, types)
        score.photos += 1
        score.squares_correct += int((obs.color == color_grid(true_board)).sum())
        # Piece types only count where a piece stands and the vision found it.
        true_types = type_grid(true_board)
        seen = (true_types != "") & obs.occupancy
        score.pieces += int((true_types != "").sum())
        score.types_correct += int((types[seen] == true_types[seen]).sum())
        score.positions_correct += tracker.board.board_fen() == true_board.board_fen()
    # Moves are compared by their place in the game, so a move found one photo late still counts. After the first
    # wrong move the games differ, so every later move of the tracker counts as wrong too.
    played, true = tracker.board.move_stack, true_board.move_stack
    for i, move in enumerate(played):
        if i < len(true) and move == true[i] and score.wrong_moves == 0:
            score.moves_found += 1
        else:
            score.wrong_moves += 1
    score.missed_moves = len(true) - score.moves_found
    return score


def main() -> None:
    """Print the scores per set and in total."""
    total = Score()
    for set_name in sorted(BOARD_SETS):
        score = evaluate(set_name)
        total.add(score)
        print(f"{set_name}:\n{score.report()}")
    print(f"total:\n{total.report()}")


if __name__ == "__main__":
    main()
