"""Calibration from the video itself instead of photos 0 and 1 (docs/04_video-plan.md, step 4).

The video starts with the empty board, then the pieces are set up. The first keyframe is taken as the empty board.
Setting up 32 pieces gives many still periods in between, so every later keyframe is tried as the start position
until one matches it.
"""
import warnings

import cv2
import numpy as np

from chess_tracker.types import Calibration
from chess_tracker.video import Frame
from chess_tracker.vision import AlignmentError, calibrate_images, observe_image
from chess_tracker.vision.pieces import START_TYPES

# Squares that must match the start position (ranks 1-2 and 7-8 occupied, the rest empty) to accept a keyframe as
# the start. Same bar as tests/test_occupancy.py: the start photos reach 56 to 62, a half set-up board far less.
MIN_START_CORRECT = 54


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
