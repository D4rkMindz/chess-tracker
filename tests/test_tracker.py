"""Self-check of the tracker without photos: run with `PYTHONPATH=src uv run python tests/test_tracker.py`."""

import chess
import numpy as np

from chess_tracker.game.tracker import MirrorTracker, Tracker, color_grid, mirror_files
from chess_tracker.types import Observation


def obs_after(*sans: str) -> Observation:
    """Return a fake observation whose colours show the position after the given moves."""
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    color = color_grid(board)
    return Observation(source="x.jpg", occupancy=color != 0, color=color, score=None, inliers=0, board=None)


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
# Colours jump two moves at once (a photo or keyframe was missed): both moves are found.
row = t.update(obs_after("e4", "d5", "exd5", "Nf6", "Nf3"))
assert row["move"] == "Nf6 Nf3", row
# Right colours, wrong classified piece on the to-square: the colours decide, because the classifier is far less
# reliable (56% of the piece types correct on our photos, against 90% of the colours).
bad = types_of("e4", "d5", "exd5", "Nf6", "Nf3", "Nxd5")
bad[4, 3] = "P"
assert t.update(obs_after("e4", "d5", "exd5", "Nf6", "Nf3", "Nxd5"), bad)["move"] == "Nxd5"
# Castling changes 4 squares and still matches as one move.
t2 = Tracker()
moves = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "O-O"]
t2.update(obs_after())
for i in range(len(moves)):
    row = t2.update(obs_after(*moves[:i + 1]), types_of(*moves[:i + 1]))
assert row["move"] == "O-O", row
print("tracker self-check passed")

# A square the vision gets wrong in every photo adds the same cost to every candidate, so it cancels out.
t3 = Tracker()
noisy = obs_after()
noisy.color[3, 7] = 1  # false white piece on h4
t3.update(noisy)
moved = obs_after("e4")
moved.color[3, 7] = 1
assert t3.update(moved)["move"] == "e4"
print("noise self-check passed")

# One bad photo does not affect the following ones: each photo is compared with the expected position.
t4 = Tracker()
t4.update(obs_after())
garbage = obs_after("e4")
garbage.color[2:6] = 1  # 32 squares wrong, e.g. a hand over the board
row = t4.update(garbage)
assert row["move"] == "INVALID" and "obstructed" in row["reason"], row
assert t4.update(obs_after("e4", "e5"))["move"] == "e4 e5"
print("recovery self-check passed")

# With margins, a square the vision is unsure about counts less. The black pawn arrives on d6, but the vision only
# barely sees it (margin -0.1, so occupancy says empty, a few dark pixels changed); d5 is clearly empty.
# d6 still wins over d5. Like the black pawn on d6 in wood-large, which occupancy never finds.
seen = obs_after("e4", "d6")
seen.color[5, 3] = 0
occupied_margin = np.where(seen.color != 0, 1.0, -1.0)
occupied_margin[5, 3] = -0.1
white_margin = np.where(seen.color == 1, 40.0, np.where(seen.color == -1, -40.0, np.nan))
white_margin[5, 3] = -40.0  # the few changed pixels on d6 are dark
soft = Observation(source="x.jpg", occupancy=seen.color != 0, color=seen.color, score=None, inliers=0, board=None,
                   occupied_margin=occupied_margin, white_margin=white_margin)
t5 = Tracker()
assert t5.update(obs_after("e4"))["move"] == "e4"
assert t5.update(soft)["move"] == "d6"
print("margin self-check passed")

# King and queen swapped at setup (board read mirrored, as on the first video). The camera sees the mirror image of
# 1. d4 e5 2. dxe5 Qg5: on the board as seen, the queen move is not legal. MirrorTracker follows the mirrored game.
game = ["d4", "e5", "dxe5", "Qg5"]
t6 = MirrorTracker()
t6.update(mirror_files(obs_after()))
for i in range(len(game)):
    t6.update(mirror_files(obs_after(*game[:i + 1])))
assert t6.mirrored and [r["move"] for r in t6.rows[1:]] == game, t6.rows
assert t6.as_seen.rows[-1]["move"] != "Qg5", t6.as_seen.rows
# A normal game stays on the board as seen, also while both fit equally well.
t7 = MirrorTracker()
for i in range(len(game) + 1):
    t7.update(obs_after(*game[:i]))
assert not t7.mirrored and [r["move"] for r in t7.rows[1:]] == game, t7.rows
print("mirror self-check passed")
