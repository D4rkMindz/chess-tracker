"""Self-check of the live camera reader without a camera: run with `PYTHONPATH=src uv run python tests/test_camera.py`."""
import threading
import time

import numpy as np

from chess_tracker.video import VideoError, read_camera


class FakeCamera:
    """Stands in for cv2.VideoCapture: delivers frames at fps, each filled with its own number (mod 256)."""

    def __init__(self, fps: float = 30, frames: int | None = None, opened: bool = True) -> None:
        self.fps, self.frames, self.opened = fps, frames, opened
        self.count, self.released = 0, threading.Event()

    def isOpened(self) -> bool:  # noqa: N802 (name of the OpenCV method)
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.released.is_set() or (self.frames is not None and self.count >= self.frames):
            return False, None
        time.sleep(1 / self.fps)
        self.count += 1
        return True, np.full((90, 160, 3), (self.count - 1) % 256, np.uint8)

    def release(self) -> None:
        self.released.set()


# A slow caller (0.3 s per frame, e.g. while a keyframe is recognised) still gets the newest frame, not old ones.
camera = FakeCamera()
frames = read_camera(0, sample_fps=10, work_size=160, capture=camera)
seen = []
for frame in frames:
    seen.append(frame)
    time.sleep(0.3)
    if len(seen) == 5:
        break
frames.close()
assert camera.released.is_set(), "camera not closed when the caller stopped"
gaps = [b.index - a.index for a, b in zip(seen, seen[1:])]
# 0.3 s at 30 fps are about 9 frames: the reader skipped the frames the caller had no time for.
assert all(gap >= 6 for gap in gaps), gaps
assert all(b.timestamp > a.timestamp for a, b in zip(seen, seen[1:]))
# The image belongs to its frame number.
assert all(int(f.image[0, 0, 0]) == f.index % 256 for f in seen)

# A fast caller gets about sample_fps frames per second, never the same frame twice.
camera = FakeCamera()
frames = read_camera(0, sample_fps=10, work_size=160, capture=camera)
start, seen = time.monotonic(), []
for frame in frames:
    seen.append(frame.index)
    if time.monotonic() - start > 1.0:
        break
frames.close()
assert 8 <= len(seen) <= 12, len(seen)
assert len(set(seen)) == len(seen), seen

# A camera that stops (unplugged) ends the frames like the end of a video file.
assert len(list(read_camera(0, sample_fps=10, work_size=160, capture=FakeCamera(frames=10)))) >= 1

# A camera that cannot be opened gives a clear error.
try:
    next(read_camera(7, capture=FakeCamera(opened=False)))
    raise AssertionError("expected VideoError")
except VideoError as err:
    assert "camera 7" in str(err)

print("camera self-check passed")
