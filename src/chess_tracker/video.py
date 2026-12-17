"""Reading frames from a video file or a camera (docs/04_video-plan.md, step 2)."""
import threading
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
# Seconds without a new frame after which a camera counts as stopped (a document camera may need a moment to start).
CAMERA_TIMEOUT = 5.0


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


def read_camera(camera: int, sample_fps: float = SAMPLE_FPS, work_size: int | None = None,
                capture: cv2.VideoCapture | None = None) -> Iterator[Frame]:
    """Yield the newest camera frame about sample_fps times per second, until the caller stops iterating.

    Unlike read_frames, a background thread keeps reading the camera, so a slow caller (e.g. while a keyframe is
    recognised) gets the current picture afterwards instead of old frames from the camera buffer: the live view
    never falls behind. capture: an already opened capture to read from instead of the camera (for tests).
    """
    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")
    if capture is None:
        capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        capture.release()
        raise VideoError(f"cannot open camera {camera} (on macOS, allow the terminal to use the camera in "
                         "System Settings → Privacy & Security → Camera)")
    latest: list = [None, 0, 0.0]  # newest image, its frame number, its time
    lock, stop, new_frame = threading.Lock(), threading.Event(), threading.Event()
    started = time.monotonic()

    def reader() -> None:
        """Read frames as fast as the camera delivers them and keep only the newest."""
        index = 0
        while not stop.is_set():
            ok, image = capture.read()
            if not ok:
                break
            with lock:
                latest[:] = [image, index, time.monotonic() - started]
            new_frame.set()
            index += 1
        # Wakes the caller up if the camera stopped delivering.
        stop.set()
        new_frame.set()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        last_index, next_time = -1, time.monotonic()
        while True:
            # Wait until the next sampling time, then for a frame newer than the last one.
            time.sleep(max(0.0, next_time - time.monotonic()))
            next_time = max(next_time + 1 / sample_fps, time.monotonic())
            while True:
                with lock:
                    image, index, timestamp = latest
                    new_frame.clear()
                if image is not None and index != last_index:
                    break
                if stop.is_set():
                    if last_index < 0:
                        raise VideoError(f"no frames from camera {camera}")
                    # The camera was unplugged or closed: end like the end of a video file.
                    return
                if not new_frame.wait(timeout=CAMERA_TIMEOUT):
                    raise VideoError(f"no frame from camera {camera} for {CAMERA_TIMEOUT:.0f} s")
            last_index = index
            yield Frame(index=index, timestamp=timestamp, image=prepare(image, work_size))
    finally:
        # Runs also when the caller stops early, so the camera is always closed.
        stop.set()
        thread.join(timeout=2)
        capture.release()
