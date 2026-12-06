"""Reading frames from a video file or a camera (docs/04_video-plan.md, step 2)."""
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from chess_tracker.io import prepare

# Frames per second that are analysed. The motion check compares consecutive frames, so a slow camera drift (phone
# held by hand) adds up over a longer gap: at 5 fps it crossed keyframes.MOTION_SHARE and still periods were missed,
# at 10 fps it stays below. 10 fps also plays smoothly as the annotated output video.
SAMPLE_FPS = 10.0


class VideoError(RuntimeError):
    """Raised when a video or camera cannot be opened or delivers no frames."""


@dataclass(frozen=True)
class Frame:
    """One sampled video frame."""
    # Position in the source, counting all frames (not only the sampled ones) from 0.
    index: int
    # Seconds since the start of the video or since the camera was opened.
    timestamp: float
    # Frame scaled to work size, ready for vision.observe_image.
    image: np.ndarray

    @property
    def source(self) -> str:
        """Return the label for Observation.source, e.g. "frame 1234 @ 41.1s"."""
        return f"frame {self.index} @ {self.timestamp:.1f}s"


def read_frames(source: str | Path | int, sample_fps: float = SAMPLE_FPS,
                work_size: int | None = None) -> Iterator[Frame]:
    """Yield about sample_fps frames per second of a video file (path) or a camera (index, 0 = default camera).

    A video slower than sample_fps yields all its frames. A camera yields frames until the caller stops iterating.
    """
    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")
    is_camera = isinstance(source, int)
    if not is_camera and not Path(source).is_file():
        raise FileNotFoundError(f"cannot find video: {source}")

    # cv2.VideoCapture: opens a video file (path) or a camera (index) for reading frame by frame.
    capture = cv2.VideoCapture(source if is_camera else str(source))
    try:
        if not capture.isOpened():
            raise VideoError(f"cannot open video: {source}")
        # CAP_PROP_FPS: frames per second according to the file, 0 if unknown.
        video_fps = capture.get(cv2.CAP_PROP_FPS)
        started = time.monotonic()
        next_slot, last_timestamp, index = 0, 0.0, 0
        # grab: moves to the next frame without converting it to an image, so skipped frames stay cheap.
        while capture.grab():
            if is_camera:
                timestamp = time.monotonic() - started
            else:
                # CAP_PROP_POS_MSEC: time of the current frame. Phones record with a varying frame rate, so this is
                # more exact than index / fps. Some files do not store it and report 0 for every frame.
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if index > 0 and timestamp <= 0 and video_fps > 0:
                    timestamp = index / video_fps
            # Time never runs backwards, even if a file stores wrong times.
            timestamp = last_timestamp = max(timestamp, last_timestamp)
            # Time is cut into slots of 1 / sample_fps seconds, the first frame in each slot is used.
            # The small constant guards against rounding, e.g. 0.19999 s instead of 0.2 s.
            slot = int(timestamp * sample_fps + 1e-3)
            if slot >= next_slot:
                next_slot = slot + 1
                # retrieve: converts the grabbed frame to a BGR image.
                ok, image = capture.retrieve()
                if ok:
                    yield Frame(index=index, timestamp=timestamp, image=prepare(image, work_size))
            index += 1
        if index == 0:
            raise VideoError(f"no frames in video: {source}")
    finally:
        # Runs also when the caller stops early, so the file or camera is always closed.
        capture.release()
