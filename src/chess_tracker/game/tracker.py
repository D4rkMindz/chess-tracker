"""Follow the game: find the legal move (or two) that best explains every observation, or flag it INVALID.

Each candidate is scored by how many squares disagree with the position after the candidate. A square the vision is
sure about counts 1 when it disagrees, an unsure square (occupancy or colour close to its threshold) counts less.
Squares the vision gets wrong in every photo (shadows, leaning pieces) add the same cost to every candidate, so they
do not change which candidate wins. Because every observation is compared with the
expected position and not with the previous observation, one bad photo does not affect the following ones.
"""
import csv
import dataclasses
from collections.abc import Iterator
from pathlib import Path

import chess
import numpy as np

from chess_tracker.types import BLACK, EMPTY, WHITE, Observation

# A move has to lower the cost by at least this many squares compared with not moving. Every move changes at least
# 2 squares, but some pieces are hard to see (a dark piece on a dark square), so often only the emptied from-square
# is clear. 1 accepts that, while a single unsure flipped square stays below it.
MIN_GAIN = 0.75
# Occupancy margin (log of score / threshold) at which a square counts as sure. Measured on the start photos:
# the middle half of the empty squares lies between about -1.3 and -0.1, of the occupied ones between 0.1 and 1.4.
OCCUPIED_UNIT = 0.5
# An observation is rejected when this many more squares disagree with the tracked position than usual for this game.
# A move changes at most 4 squares; a hand over the board or a failed alignment changes far more
# (wood-large/16-obstructed.jpeg: 34 instead of the usual 4).
OBSTRUCTED_SQUARES = 8


def square_costs(obs: Observation) -> np.ndarray:
    """Return the 3x8x8 cost of each square if it were empty, white or black (index EMPTY, WHITE, BLACK).

    1 = the vision clearly sees something else, 0 = it clearly agrees, 0.5 = it cannot tell.
    """
    if obs.occupied_margin is None or obs.white_margin is None:
        # No margins: count plain disagreements with the observed colours.
        return np.stack([(obs.color != c).astype(np.float32) for c in (EMPTY, WHITE, BLACK)])
    occupied = np.clip(0.5 + obs.occupied_margin / (2 * OCCUPIED_UNIT), 0, 1)
    margin = np.nan_to_num(obs.white_margin)
    # The colour scale differs a lot between the sets, so it is measured on each observation:
    # the typical distance of the occupied squares from the colour threshold.
    seen = obs.occupancy & ~np.isnan(obs.white_margin)
    unit = float(np.median(np.abs(margin[seen]))) if seen.any() else 1.0
    white = np.clip(0.5 + margin / (2 * max(unit, 1e-6)), 0, 1)
    # Without changed pixels there is no colour information: both colours cost the same.
    white = np.where(np.isnan(obs.white_margin), 0.5, white)
    empty_cost = occupied
    white_cost = (1 - occupied) + occupied * (1 - white)
    black_cost = (1 - occupied) + occupied * white
    return np.stack([empty_cost, white_cost, black_cost])


def color_grid(board: chess.Board) -> np.ndarray:
    """Return the 8x8 WHITE/BLACK/EMPTY grid of a python-chess board in board coordinates (a1 = [0][0])."""
    grid = np.zeros((8, 8), np.int8)
    for square, piece in board.piece_map().items():
        grid[chess.square_rank(square), chess.square_file(square)] = WHITE if piece.color == chess.WHITE else BLACK
    return grid


class Tracker:
    """Holds the game from the start position and one result row per observation."""

    def __init__(self) -> None:
        self.board = chess.Board()
        self.rows: list[dict] = []
        # Disagreeing squares of the accepted observations: what is usual for this board, camera and light.
        self.mismatches: list[int] = []

    def update(self, obs: Observation, types: np.ndarray | None = None) -> dict:
        """Match one observation, push the matching move(s) and return the result row.

        types: 8x8 classified piece types from vision.pieces.classify, or None. They only decide between candidates
        that explain the colours equally well, because the classification is much less reliable than the colours.
        """
        moves, reason = self._match(square_costs(obs), types)
        sans = []
        for move in moves:
            sans.append(self.board.san(move))
            self.board.push(move)
        # Squares where the observation and the tracked position disagree.
        mismatch = int((obs.color != color_grid(self.board)).sum())
        if self.mismatches and mismatch > np.median(self.mismatches) + OBSTRUCTED_SQUARES:
            for _ in moves:
                self.board.pop()
            moves, sans = (), []
            reason = f"{mismatch} squares differ from the position, photo obstructed or misaligned"
            mismatch = int((obs.color != color_grid(self.board)).sum())
        if reason:
            result = "INVALID"
        else:
            result = " ".join(sans) if sans else "no move"
            self.mismatches.append(mismatch)
        row = {"photo": obs.source, "move": result, "reason": reason, "mismatch": mismatch, "fen": self.board.fen()}
        self.rows.append(row)
        return row

    def _candidates(self) -> Iterator[tuple[tuple[chess.Move, ...], np.ndarray]]:
        """Yield every legal move and every legal pair of moves with the colour grid after it."""
        for first in list(self.board.legal_moves):
            self.board.push(first)
            yield (first,), color_grid(self.board)
            for second in list(self.board.legal_moves):
                self.board.push(second)
                yield (first, second), color_grid(self.board)
                self.board.pop()
            self.board.pop()

    def _type_hits(self, moves: tuple[chess.Move, ...], types: np.ndarray | None) -> int:
        """Return how many of the moved pieces the classifier sees on their to-square."""
        if types is None:
            return 0
        hits = 0
        for move in moves:
            piece = chess.piece_symbol(move.promotion or self.board.piece_type_at(move.from_square)).upper()
            hits += types[chess.square_rank(move.to_square), chess.square_file(move.to_square)] == piece
            self.board.push(move)
        for _ in moves:
            self.board.pop()
        return hits

    def _match(self, costs: np.ndarray, types: np.ndarray | None) -> tuple[tuple[chess.Move, ...], str]:
        """Return (moves, "") for the best explanation, ((), "") for no move, or ((), reason) if unclear."""
        def cost(grid: np.ndarray) -> float:
            # Pick the cost of each square for the colour the position has there; round so ties stay ties.
            return round(float(np.choose(grid % 3, costs).sum()), 6)
        stay = cost(color_grid(self.board))
        # Best cost per number of moves, and all candidates that reach it.
        best: dict[int, tuple[float, list]] = {1: (np.inf, []), 2: (np.inf, [])}
        for moves, grid in self._candidates():
            mismatch = cost(grid)
            best_mismatch, cands = best[len(moves)]
            if mismatch < best_mismatch:
                best[len(moves)] = (mismatch, [(moves, grid)])
            elif mismatch == best_mismatch:
                cands.append((moves, grid))
        one, two = best[1][0], best[2][0]
        # Two moves only if the second one also explains MIN_GAIN more squares (a photo or keyframe was missed).
        if two <= one - MIN_GAIN and two <= stay - 2 * MIN_GAIN:
            depth = 2
        elif one <= stay - MIN_GAIN:
            depth = 1
        elif stay - min(one, two) <= 0:
            return (), ""
        else:
            return (), f"unclear: the best move explains only {stay - one:.1f} squares"
        cands = best[depth][1]
        # Candidates with the same colour grid differ only in the piece type (promotion to N, B, R or Q).
        hits = [self._type_hits(moves, types) for moves, _ in cands]
        top = [c for c, h in zip(cands, hits) if h == max(hits)]
        grids = {g.tobytes() for _, g in top}
        if len(grids) > 1:
            names = " / ".join(self._san_line(moves) for moves, _ in top[:3])
            return (), f"ambiguous: {names}"
        # Same colours and same type hits: prefer the queen for a promotion, else the first candidate.
        queen = [m for m, _ in top if all(x.promotion in (None, chess.QUEEN) for x in m)]
        return (queen or [top[0][0]])[0], ""

    def _san_line(self, moves: tuple[chess.Move, ...]) -> str:
        """Return moves as SAN text, e.g. "e4 e5"."""
        sans = []
        for move in moves:
            sans.append(self.board.san(move))
            self.board.push(move)
        for _ in moves:
            self.board.pop()
        return " ".join(sans)

    def write_csv(self, path: Path) -> None:
        """Write the result rows (photo, move, reason, mismatch, fen) to a CSV file."""
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["photo", "move", "reason", "mismatch", "fen"])
            writer.writeheader()
            writer.writerows(self.rows)


def mirror_files(obs: Observation) -> Observation:
    """Return the observation with the files mirrored (a <-> h): the board as if set up with king and queen swapped."""
    def flip(grid: np.ndarray | None) -> np.ndarray | None:
        return None if grid is None else np.fliplr(grid).copy()
    return dataclasses.replace(obs, occupancy=flip(obs.occupancy), color=flip(obs.color), score=flip(obs.score),
                               occupied_margin=flip(obs.occupied_margin), white_margin=flip(obs.white_margin))


class MirrorTracker:
    """Follows the game on the board as seen and mirrored (a <-> h), and reports the one that fits better.

    The vision finds the orientation from the piece colours alone (white at the bottom), so it cannot tell whether
    king and queen were set up on the d- or the e-file. On the first video recording the board was set up from the
    "black" side by its printed letters: king and queen swapped, a1 a light square. In the board as seen, the first
    queen move is then not legal; mirrored, the same game is an ordinary game from the start position.
    Both games run side by side; the better one has fewer invalid observations, then fewer disagreeing squares.
    As long as both fit equally well (every symmetric opening), the board as seen is reported.
    """

    def __init__(self) -> None:
        self.as_seen, self.mirror = Tracker(), Tracker()

    @property
    def best(self) -> Tracker:
        """Return the tracker that fits the observations so far better; the board as seen on a tie."""
        def misfit(tracker: Tracker) -> tuple[int, int]:
            rows = tracker.rows
            return sum(row["move"] == "INVALID" for row in rows), sum(row["mismatch"] for row in rows)
        return self.mirror if misfit(self.mirror) < misfit(self.as_seen) else self.as_seen

    @property
    def mirrored(self) -> bool:
        """Return True if the mirrored board fits better: its moves are then named in mirrored coordinates."""
        return self.best is self.mirror

    @property
    def board(self) -> chess.Board:
        return self.best.board

    @property
    def rows(self) -> list[dict]:
        return self.best.rows

    def update(self, obs: Observation, types: np.ndarray | None = None) -> dict:
        """Update both games with the observation and return the result row of the better one."""
        self.as_seen.update(obs, types)
        self.mirror.update(mirror_files(obs), None if types is None else np.fliplr(types).copy())
        return self.rows[-1]

    def write_csv(self, path: Path) -> None:
        """Write the result rows of the better game to a CSV file."""
        self.best.write_csv(path)
