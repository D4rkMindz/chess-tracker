"""One still frame per calm period of a video, e.g. after each move (docs/04_video-plan.md, step 3).

A hand moving a piece changes many pixels between two sampled frames. When the picture stays unchanged for
STABLE_SECONDS, the hand is gone and the board shows the new position: that period gives one keyframe.
"""
from collections import deque
from collections.abc import Iterable, Iterator

import cv2
import numpy as np

from chess_tracker.video import Frame

# Long side in pixels of the small grey image used for the motion check. Small = fast and less camera noise.
MOTION_SIZE = 256
# A pixel counts as moved if its grey value changes by more than this between two sampled frames.
MOTION_PIXEL = 25
# A frame counts as moving if more than this share of its pixels moved. A hand covers far more, while
# camera noise and video compression stay far below.
MOTION_SHARE = 0.005
# Seconds the picture must stay still before a keyframe is taken.
STABLE_SECONDS = 1.0
# Number of the latest still frames whose median forms the keyframe. The median removes noise and flicker.
MEDIAN_FRAMES = 5


def motion_image(img: np.ndarray) -> np.ndarray:
    """Return a small, blurred grey copy of a frame for the motion check."""
    scale = MOTION_SIZE / max(img.shape[:2])
    # cv2.resize with INTER_AREA: averages neighbouring pixels while shrinking.
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # cv2.GaussianBlur: smooths away pixel noise, so only real changes count.
    return cv2.GaussianBlur(small, (5, 5), 0)


def moved_share(before: np.ndarray, after: np.ndarray) -> float:
    """Return the share of pixels that changed by more than MOTION_PIXEL between two motion images."""
    # cv2.absdiff: absolute per-pixel difference, without the uint8 wrap-around of a plain subtraction.
    return float((cv2.absdiff(before, after) > MOTION_PIXEL).mean())


class KeyframeDetector:
    """Takes sampled frames one by one and returns a keyframe when a still period has lasted stable_seconds."""

    def __init__(self, stable_seconds: float = STABLE_SECONDS, motion_share: float = MOTION_SHARE) -> None:
        self.stable_seconds = stable_seconds
        self.motion_share = motion_share
        self.previous: np.ndarray | None = None
        # Start time of the current still period and its latest frames.
        self.still_since = 0.0
        self.recent: deque[Frame] = deque(maxlen=MEDIAN_FRAMES)
        self.taken = False
        # True while the last frame differed from the one before (e.g. a hand is moving), for the overlay.
        self.moving = False

    def update(self, frame: Frame) -> Frame | None:
        """Add one frame; return the keyframe if this frame completes a still period, else None."""
        small = motion_image(frame.image)
        self.moving = self.previous is not None and moved_share(self.previous, small) > self.motion_share
        if self.previous is None or self.moving:
            # Something moves (or the video starts): a new still period can only begin with this frame.
            self.still_since, self.taken = frame.timestamp, False
            self.recent.clear()
        self.previous = small
        self.recent.append(frame)
        if self.taken or frame.timestamp - self.still_since < self.stable_seconds:
            return None
        self.taken = True
        # Median per pixel over the latest still frames; uint8 is the image type OpenCV expects.
        image = np.median(np.stack([f.image for f in self.recent]), axis=0).astype(np.uint8)
        return Frame(index=frame.index, timestamp=frame.timestamp, image=image)


def keyframes(frames: Iterable[Frame], stable_seconds: float = STABLE_SECONDS,
              motion_share: float = MOTION_SHARE) -> Iterator[Frame]:
    """Yield one keyframe per period in which the picture stays still for stable_seconds.

    The keyframe is the median of the last MEDIAN_FRAMES still frames, labelled with the frame at which the
    period became long enough. A period without a move in between (a hand only hovered) also gives a keyframe;
    the tracker then reports "no move".
    """
    detector = KeyframeDetector(stable_seconds, motion_share)
    for frame in frames:
        keyframe = detector.update(frame)
        if keyframe is not None:
            yield keyframe
