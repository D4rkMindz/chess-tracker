import numpy as np

from chess_tracker import Observation
from chess_tracker.types import BLACK, WHITE


def board_text(obs: Observation, types: np.ndarray) -> str:
    """Return the observed board as 8 text lines, rank 8 at the top: upper case = white, lower case = black, . = empty."""

    def symbol(rank: int, file: int) -> str:
        """Return the letter of one square, e.g. "N" for a white knight, "p" for a black pawn."""
        color = int(obs.color[rank, file])
        return types[rank, file] if color == WHITE else types[rank, file].lower() if color == BLACK else "."

    return "\n".join(
        f"{rank + 1} " + " ".join(symbol(rank, file) for file in range(8)) for rank in range(7, -1, -1)
    ) + "\n  a b c d e f g h"
