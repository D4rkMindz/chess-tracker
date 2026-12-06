"""Frames of the annotated output video (docs/04_video-plan.md, step 7).

Layout: the camera frame on the left, on the right the warped board of the last keyframe with the recognised pieces
(top) and the position the tracker follows (bottom), a status bar across the full width below.
"""
import chess
import cv2
import numpy as np

# Height in pixels of the output video. The right column is half as wide as it is high.
HEIGHT = 720
LIGHT, DARK = (181, 217, 240), (99, 136, 181)  # square colours in BGR
HIGHLIGHT = (80, 200, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_position(board: chess.Board, size: int, mirrored: bool = False) -> np.ndarray:
    """Return a size x size diagram of the position, a1 bottom-left, with the last move highlighted.

    mirrored: a1 bottom-right, for a game followed on the mirrored board (game.tracker.MirrorTracker), so the
    diagram matches the camera picture.
    """
    img = np.zeros((size, size, 3), np.uint8)
    cell = size / 8
    last = board.move_stack[-1] if board.move_stack else None
    for square in chess.SQUARES:
        file, rank = chess.square_file(square), chess.square_rank(square)
        column = 7 - file if mirrored else file
        x0, y0 = int(column * cell), int((7 - rank) * cell)
        x1, y1 = int((column + 1) * cell), int((8 - rank) * cell)
        color = DARK if (file + rank) % 2 == 0 else LIGHT
        if last is not None and square in (last.from_square, last.to_square):
            color = HIGHLIGHT
        # cv2.rectangle with thickness -1: a filled rectangle.
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        piece = board.piece_at(square)
        if piece is None:
            continue
        center, radius = ((x0 + x1) // 2, (y0 + y1) // 2), int(cell * 0.38)
        fill, ink = ((245, 245, 245), (20, 20, 20)) if piece.color == chess.WHITE else ((30, 30, 30), (235, 235, 235))
        cv2.circle(img, center, radius, fill, -1)
        cv2.circle(img, center, radius, (90, 90, 90), 1)
        letter = piece.symbol().upper()
        scale = cell / 60
        # cv2.getTextSize: width and height of a text, used here to centre the letter in the circle.
        (w, h), _ = cv2.getTextSize(letter, FONT, scale, 2)
        cv2.putText(img, letter, (center[0] - w // 2, center[1] + h // 2), FONT, scale, ink, 2, cv2.LINE_AA)
    return img


def status_bar(width: int, lines: list[str]) -> np.ndarray:
    """Return a dark bar with one text line per entry, shrunk to fit the width."""
    bar = np.full((34 * len(lines) + 12, width, 3), 25, np.uint8)
    for i, line in enumerate(lines):
        # cv2.getTextSize: the width a line would take at scale 0.75; shrink long lines so they stay inside.
        (w, _), _ = cv2.getTextSize(line, FONT, 0.75, 2)
        scale = min(0.75, 0.75 * (width - 24) / max(w, 1))
        cv2.putText(bar, line, (12, 32 + 34 * i), FONT, scale, (240, 240, 240), 2, cv2.LINE_AA)
    return bar


def game_text(board: chess.Board, max_chars: int) -> str:
    """Return the moves so far in standard notation ("1. e4 d6 2. d4"), shortened at the front to max_chars."""
    text = chess.Board().variation_san(board.move_stack) if board.move_stack else "no moves yet"
    return text if len(text) <= max_chars else "... " + text[-(max_chars - 4):]


def compose(frame: np.ndarray, warped: np.ndarray | None, board: chess.Board, lines: list[str],
            mirrored: bool = False) -> np.ndarray:
    """Return one output frame: camera frame, warped board and tracked position, status lines below.

    The status bar spans the full width: below a portrait phone video alone it is too narrow for the move list.
    """
    bar_height = status_bar(1, lines).shape[0]
    side = (HEIGHT - bar_height) // 2
    # Scale the camera frame to the height of the right column (two squares of side x side).
    scale = 2 * side / frame.shape[0]
    left = cv2.resize(frame, (round(frame.shape[1] * scale), 2 * side), interpolation=cv2.INTER_AREA)
    top = cv2.resize(warped, (side, side)) if warped is not None else np.full((side, side, 3), 40, np.uint8)
    right = np.vstack([top, draw_position(board, side, mirrored)])
    pictures = np.hstack([left, right])
    return np.vstack([pictures, status_bar(pictures.shape[1], lines)])
