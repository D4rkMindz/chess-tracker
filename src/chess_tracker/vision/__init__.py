"""Vision package: from photos or video frames to an Observation (occupancy and piece colour), plus piece types."""
from chess_tracker.vision.align import AlignmentError
from chess_tracker.vision.pieces import classify, train
from chess_tracker.vision.pipeline import calibrate, calibrate_images, observe, observe_image

__all__ = ["AlignmentError", "calibrate", "calibrate_images", "classify", "observe", "observe_image", "train"]
