"""Self-check of the tracker without photos: run with `PYTHONPATH=src uv run python tests/test_tracker.py`."""
from pathlib import Path

import chess
import numpy as np

from chess_tracker.game.tracker import Tracker, color_grid
from chess_tracker.types import Observation


def obs_after(*sans: str) -> Observation:
    """Return a fake observation whose colours show the position after the given moves."""
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    color = color_grid(board)
    return Observation(photo=Path("x.jpg"), occupancy=color != 0, color=color, score=None, inliers=0, board=None)


def types_of(*sans: str) -> np.ndarray:
    """Return the true 8x8 piece types after the given moves, as classify would give them."""
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    types = np.full((8, 8), "", "<U1")
    for sq, piece in board.piece_map().items():
        types[chess.square_rank(sq), chess.square_file(sq)] = piece.symbol().upper()
    return types


t = Tracker()
assert t.update(obs_after())["move"] == "no move"  # reference photo
assert t.update(obs_after())["move"] == "no move"  # unchanged board
assert t.update(obs_after("e4"), types_of("e4"))["move"] == "e4"
assert t.update(obs_after("e4", "d5"), types_of("e4", "d5"))["move"] == "d5"
assert t.update(obs_after("e4", "d5", "exd5"), types_of("e4", "d5", "exd5"))["move"] == "exd5"  # capture
# Colours jump two moves at once: invalid, state is kept.
fen = t.board.fen()
row = t.update(obs_after("e4", "d5", "exd5", "Nf6", "Nf3"))
assert row["move"] == "INVALID" and t.board.fen() == fen, row
# Right colours, wrong classified piece on the to-square: invalid.
bad = types_of("e4", "d5", "exd5", "Qxd5")
bad[4, 3] = "P"
row = t.update(obs_after("e4", "d5", "exd5", "Qxd5"), bad)
assert row["move"] == "INVALID" and "looks like P" in row["reason"], row
assert t.update(obs_after("e4", "d5", "exd5", "Qxd5"), types_of("e4", "d5", "exd5", "Qxd5"))["move"] == "Qxd5"
# Castling changes 4 squares and still matches as one move.
t2 = Tracker()
moves = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "O-O"]
t2.update(obs_after())
for i in range(len(moves)):
    row = t2.update(obs_after(*moves[:i + 1]), types_of(*moves[:i + 1]))
assert row["move"] == "O-O", row
print("tracker self-check passed")

# A square the vision gets wrong in every photo cancels out, because changes count against the last observation.
t3 = Tracker()
noisy = obs_after()
noisy.color[3, 7] = 1  # false white piece on h4
t3.update(noisy)
moved = obs_after("e4")
moved.color[3, 7] = 1
assert t3.update(moved)["move"] == "e4"
print("noise self-check passed")
