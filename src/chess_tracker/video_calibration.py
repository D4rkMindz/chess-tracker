"""Calibration for a video (docs/04_video-plan.md, step 4).

Two ways:
- VideoCalibrator: the video starts with the empty board, then the pieces are set up. The first keyframe is taken as
  the empty board. Setting up 32 pieces gives many still periods in between, so every later keyframe is tried as the
  start position until one matches it.
- relight: the video starts with the start position and the board geometry comes from photos 0 and 1. The empty
  board is rebuilt in the light of the video from the empty middle of the start position.
"""
import dataclasses
import warnings

import cv2
import numpy as np

from chess_tracker.types import Calibration
from chess_tracker.video import Frame
from chess_tracker.vision import AlignmentError, calibrate_images, observe_image
from chess_tracker.vision.align import align
from chess_tracker.vision.board import warp_board
from chess_tracker.vision.orientation import to_board, to_image_grid
from chess_tracker.vision.pieces import START_TYPES
from chess_tracker.vision.squares import changed_mask, difference_image, lightness, square_means

# Squares that must match the start position (ranks 1-2 and 7-8 occupied, the rest empty) to accept a keyframe as
# the start. Same bar as tests/test_occupancy.py: the start photos reach 56 to 62, a half set-up board far less.
MIN_START_CORRECT = 54
# relight: rank (0 = rank 1) of the start position that each occupied rank copies its empty squares from. Same file
# and same square colour, from the two middle ranks: pieces on ranks 2 and 7 lean into ranks 3 and 6 in the picture.
EMPTY_SOURCE_RANK = {0: 4, 1: 3, 6: 4, 7: 3}


class VideoCalibrator:
    """Takes keyframes one by one until the empty board and the start position are both found."""

    def __init__(self, set_name: str) -> None:
        self.set_name = set_name
        self.empty: Frame | None = None

    def update(self, keyframe: Frame) -> Calibration | None:
        """Return the calibration once keyframe shows the start position, else None."""
        if self.empty is None:
            self.empty = keyframe
            print(f"{keyframe.source}: taken as the empty board")
            return None
        try:
            with warnings.catch_warnings():
                # A half set-up board has no pieces on some sides; the orientation step then averages empty
                # rows and warns. Those keyframes are rejected below anyway.
                warnings.simplefilter("ignore", RuntimeWarning)
                calib = calibrate_images(self.set_name, self.empty.image, keyframe.image)
                obs = observe_image(keyframe.image, calib, keyframe.source)
        except (AlignmentError, cv2.error, ValueError) as err:
            # Not calibratable yet, e.g. hands or too few features: wait for the next keyframe.
            print(f"{keyframe.source}: not the start position ({err})")
            return None
        correct = start_squares_correct(obs.occupancy)
        if correct < MIN_START_CORRECT:
            print(f"{keyframe.source}: not the start position yet ({correct} of 64 squares match)")
            return None
        print(f"{keyframe.source}: taken as the start position ({correct} of 64 squares match), "
              f"rotation {calib.rotation * 90}°")
        return calib


def start_squares_correct(occupancy: np.ndarray) -> int:
    """Return how many squares of an 8x8 occupancy grid match the start position."""
    return int((occupancy == (START_TYPES != "")).sum())


def relight(calib: Calibration, start: np.ndarray) -> Calibration:
    """Return calib with the empty board and the colour threshold taken from start, a video frame of the start position.

    The occupancy compares every frame with the empty board, so the empty-board photo must have the same light as
    the video. On the first recording (dark room, photos in daylight) every square differed and 48 of 32 pieces were
    found. The start position shows the middle 32 squares empty in the light of the video; the 32 occupied squares
    get a copy of an empty square of the same file and colour. Board outline, grid and orientation stay those of
    the photos; start becomes the image every frame is aligned to.
    """
    H, _, _ = align(calib.empty, start)
    transform = calib.board_transform @ H
    board = warp_board(start, transform, calib.empty_board.shape[0])
    empty = board.copy()
    # Position (row, column) of every board square on the warped image, which is not turned to board coordinates.
    cells = to_image_grid(np.arange(64).reshape(8, 8), calib.rotation)
    cell_of = {int(cells[row, col]): (row, col) for row in range(8) for col in range(8)}
    xs, ys = calib.xs.astype(int), calib.ys.astype(int)
    for rank, source_rank in EMPTY_SOURCE_RANK.items():
        for file in range(8):
            row, col = cell_of[rank * 8 + file]
            src_row, src_col = cell_of[source_rank * 8 + file]
            source = board[ys[src_row]:ys[src_row + 1], xs[src_col]:xs[src_col + 1]]
            # Squares differ by a few pixels in size; cv2.resize fits the copy to the target square.
            empty[ys[row]:ys[row + 1], xs[col]:xs[col + 1]] = cv2.resize(
                source, (xs[col + 1] - xs[col], ys[row + 1] - ys[row]))
    # Colour threshold as in calibrate_images, now in the light of the video.
    changed = changed_mask(difference_image(board, empty))
    pieces = to_board(square_means(lightness(board), calib.xs, calib.ys, mask=changed), calib.rotation)
    color_threshold = float((np.nanmean(pieces[:2]) + np.nanmean(pieces[6:])) / 2)
    return dataclasses.replace(calib, empty=start, board_transform=transform, empty_board=empty,
                               color_threshold=color_threshold)
