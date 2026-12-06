"""Regression check of the occupancy step: run with `PYTHONPATH=src uv run python tests/test_occupancy.py`."""
import numpy as np

from chess_tracker.io import set_photos
from chess_tracker.vision import calibrate, observe
from chess_tracker.vision.pieces import START_TYPES
from chess_tracker.vision.squares import occupancy_threshold

# Synthetic scores: 32 empty squares near 2, 32 occupied squares spread widely from 10 to 200.
rng = np.random.default_rng(0)
empty, occupied = rng.uniform(1, 3, 32), rng.uniform(10, 200, 32)
t = occupancy_threshold(np.concatenate([empty, occupied]).reshape(8, 8))
assert empty.max() < t < occupied.min(), t
print("threshold self-check passed")

# Start photo of every set: ranks 1-2 and 7-8 occupied. Measured on 2026-12-03: crystal 62, wood-large 62,
# wood-small 56 of 64 squares correct. 54 leaves slack for small changes but catches a collapse
# (all squares empty = 32 correct).
MIN_CORRECT = 54
for name in ("crystal", "wood-large", "wood-small"):
    photos = set_photos(name)
    obs = observe(photos[1], calibrate(name, photos[0], photos[1]))
    correct = int((obs.occupancy == (START_TYPES != "")).sum())
    assert correct >= MIN_CORRECT, f"{name}: only {correct} of 64 squares correct on the start photo"
    print(f"{name}: {correct} of 64 squares correct on the start photo")
print("start photo check passed")
