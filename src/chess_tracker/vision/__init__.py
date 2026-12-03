"""Vision package: from photos to an Observation (occupancy and piece colour) per photo, plus piece types."""
from chess_tracker.vision.align import AlignmentError
from chess_tracker.vision.pieces import classify, train
from chess_tracker.vision.pipeline import calibrate, observe

__all__ = ["AlignmentError", "calibrate", "classify", "observe", "train"]
