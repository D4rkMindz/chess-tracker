"""Self-check of the keyframe detection without a video file: run with `PYTHONPATH=src uv run python tests/test_keyframes.py`."""
import numpy as np

from chess_tracker.keyframes import keyframes
from chess_tracker.video import Frame

FPS = 5
rng = np.random.default_rng(0)


def scene(seconds: float, start: float, level: int, hand: str = "none") -> list[Frame]:
    """Return sampled frames of a grey picture with camera noise, optionally with a dark "hand".

    hand: "none", "moving" (the hand moves every frame) or "still" (the hand rests in one place).
    """
    frames = []
    for i in range(int(seconds * FPS)):
        img = np.clip(level + rng.normal(0, 3, (240, 320, 3)), 0, 255).astype(np.uint8)
        if hand != "none":
            x = 20 + (i * 40) % 200 if hand == "moving" else 100
            img[60:180, x:x + 80] = 30
        t = start + i / FPS
        frames.append(Frame(index=round(t * 30), timestamp=t, image=img))
    return frames


# Start position 2 s, hand moves a piece 1 s, new position 2 s, hand hovers 1 s, same position 2 s.
video = (scene(2, 0, 120) + scene(1, 2, 120, "moving") + scene(2, 3, 140) + scene(1, 5, 140, "moving")
         + scene(2, 6, 140))
found = list(keyframes(video))
assert [round(k.timestamp, 1) for k in found] == [1.0, 4.0, 7.0], [k.source for k in found]
# Each keyframe shows its still period without the hand, and the median removes most of the camera noise.
for k, level in zip(found, (120, 140, 140)):
    assert abs(float(k.image.mean()) - level) < 1, (k.source, k.image.mean())
    assert k.image.std() < 3, k.image.std()
print("keyframe self-check passed")

# A hand that keeps moving never gives a keyframe.
assert not list(keyframes(scene(5, 0, 120, "moving")))
# Too short a pause (0.6 s) between two hand movements gives no keyframe either.
assert not list(keyframes(scene(1, 0, 120, "moving") + scene(0.6, 1, 130) + scene(1, 1.6, 130, "moving")))
print("motion self-check passed")
