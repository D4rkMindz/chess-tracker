"""Step 7 (visual): piece type per occupied square from the shape of its changed pixels, 1-NN on the start photo."""
import cv2
import numpy as np

from chess_tracker.types import Calibration, Observation
from chess_tracker.vision.orientation import to_board
from chess_tracker.vision.squares import changed_mask, difference_image

# Piece types of the start position per rank (rank 1 first), as python-chess letters. "" = empty square.
BACK_RANK = list("RNBQKBNR")
START_TYPES = np.array([BACK_RANK, ["P"] * 8, *[[""] * 8] * 4, ["P"] * 8, BACK_RANK])


def square_features(obs: Observation, calib: Calibration) -> np.ndarray:
    """Return 8x8x8 shape features in board coordinates: share of changed pixels plus 7 log Hu moments per square."""
    mask = changed_mask(difference_image(obs.board, calib.empty_board)).astype(np.uint8)
    features = np.zeros((8, 8, 8), np.float32)
    for row in range(8):
        for col in range(8):
            # Full square, not the INNER centre: the Hu moments need the outline of the piece.
            cell = mask[int(calib.ys[row]):int(calib.ys[row + 1]), int(calib.xs[col]):int(calib.xs[col + 1])]
            # cv2.HuMoments: 7 shape moments that stay the same under rotation, scaling and shifting.
            hu = cv2.HuMoments(cv2.moments(cell, binaryImage=True)).ravel()
            # Hu moments span many orders of magnitude, so compare them on a signed log scale.
            log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
            features[row, col] = [cell.mean(), *log_hu]
    # to_board rotates the first two axes, so the feature axis stays in place.
    return to_board(features, calib.rotation)


def train(start_obs: Observation, calib: Calibration) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the model (features, labels, mean, std) from the 32 pieces of the start photo."""
    features = square_features(start_obs, calib)
    occupied = START_TYPES != ""
    samples = features[occupied]
    mean, std = samples.mean(axis=0), samples.std(axis=0) + 1e-6
    return (samples - mean) / std, START_TYPES[occupied], mean, std


def classify(obs: Observation, calib: Calibration, model: tuple) -> np.ndarray:
    """Return 8x8 piece types (P, N, B, R, Q, K, "" = empty) in board coordinates: nearest start-photo piece."""
    samples, labels, mean, std = model
    features = (square_features(obs, calib) - mean) / std
    # Distance from every square to every training piece: shape (8, 8, 32).
    dist = np.linalg.norm(features[:, :, None, :] - samples[None, None], axis=3)
    return np.where(obs.occupancy, labels[dist.argmin(axis=2)], "")
