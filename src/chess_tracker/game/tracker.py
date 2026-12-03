"""Follow the game: match every observation to one legal move from the last good position, or flag it INVALID."""
import csv
from pathlib import Path

import chess
import numpy as np

from chess_tracker.types import BLACK, WHITE, Observation, square_name


def color_grid(board: chess.Board) -> np.ndarray:
    """Return the 8x8 WHITE/BLACK/EMPTY grid of a python-chess board in board coordinates (a1 = [0][0])."""
    grid = np.zeros((8, 8), np.int8)
    for square, piece in board.piece_map().items():
        grid[chess.square_rank(square), chess.square_file(square)] = WHITE if piece.color == chess.WHITE else BLACK
    return grid


class Tracker:
    """Holds the game from the start position and one result row per photo."""

    def __init__(self) -> None:
        self.board = chess.Board()
        self.rows: list[dict] = []
        # Colours of the last valid observation. Changes are measured against it, not against the ideal position,
        # so squares the vision gets wrong in every photo (shadows, leaning pieces) cancel out.
        self.last_color: np.ndarray | None = None

    def update(self, obs: Observation, types: np.ndarray | None = None) -> dict:
        """Check one observation against the legal moves, push the matching move and return the result row.

        types: 8x8 classified piece types from vision.pieces.classify, or None to skip the piece-type check.
        """
        if self.last_color is None:
            # The first photo (start position) is the reference for all later changes.
            move, reason = None, ""
        else:
            move, reason = self._match(obs.color, types)
        if reason:
            result = "INVALID"
        else:
            result = "no move" if move is None else self.board.san(move)
            if move is not None:
                self.board.push(move)
            self.last_color = obs.color
        row = {"photo": obs.photo.name, "move": result, "reason": reason, "fen": self.board.fen()}
        self.rows.append(row)
        return row

    def _match(self, color: np.ndarray, types: np.ndarray | None) -> tuple[chess.Move | None, str]:
        """Return (move, "") for a valid move, (None, "") for an unchanged board, or (None, reason) if invalid."""
        changed = color != self.last_color
        if not changed.any():
            return None, ""
        before = color_grid(self.board)
        fits = []
        for move in self.board.legal_moves:
            # Simulating the move covers captures, castling, en passant and promotion without special cases.
            self.board.push(move)
            after = color_grid(self.board)
            self.board.pop()
            # The move must change exactly the observed squares, to exactly the observed colours.
            if np.array_equal(changed, after != before) and np.array_equal(color[changed], after[changed]):
                fits.append(move)
        if not fits:
            names = ", ".join(square_name(r, f) for r, f in zip(*np.nonzero(changed)))
            return None, f"no legal move fits the changed squares {names}"
        if types is None:
            # Only promotions share a colour grid; without piece types assume a queen.
            return next((m for m in fits if m.promotion in (None, chess.QUEEN)), fits[0]), ""
        for move in fits:
            if types[chess.square_rank(move.to_square), chess.square_file(move.to_square)] == self._piece_after(move):
                return move, ""
        move = fits[0]
        seen = types[chess.square_rank(move.to_square), chess.square_file(move.to_square)]
        return None, (f"{self.board.san(move)} fits the colours, but the piece on {chess.square_name(move.to_square)} "
                      f"looks like {seen or 'nothing'}, not {self._piece_after(move)}")

    def _piece_after(self, move: chess.Move) -> str:
        """Return the type letter (P, N, B, R, Q, K) that stands on the to-square after the move."""
        piece_type = move.promotion or self.board.piece_type_at(move.from_square)
        return chess.piece_symbol(piece_type).upper()

    def write_csv(self, path: Path) -> None:
        """Write the result rows (photo, move, reason, fen) to a CSV file."""
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["photo", "move", "reason", "fen"])
            writer.writeheader()
            writer.writerows(self.rows)
