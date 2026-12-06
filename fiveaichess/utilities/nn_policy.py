import chess
import numpy as np

from pathlib import Path
from chess import Board, Move

from fiveaichess.utilities.encoding import pack, unpack


"""
NNPolicy
--------
Scores moves with the policy network (trained in nn/train_policy.py), Phase 4.
The search uses the scores to order the quiet moves (a neural network replaces the history heuristic, L8).
- Inference in numpy, same reason as NNUtility: torch has too much overhead per call
- Only the outputs of the asked moves are computed: ~30 rows of the last layer instead of all 4096
- The network sees the board from the side to move (mirrored when black is to move), so the moves are mirrored too
Higher score = the network thinks this move is more likely the best quiet move.
"""

# Path relative to this file, so the engine also finds the weights when En Croissant starts it from another folder
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "nn" / "policy_weights.npz"


class NNPolicy:

    def __init__(self, weights_path=DEFAULT_WEIGHTS):
        # Load the npz (keys fc1.weight, fc1.bias, fc2.weight, fc2.bias, head)
        npz = np.load(weights_path)
        self.head = str(npz["head"]) # "full" (4096 outputs) or "fromto" (64 + 64 outputs)
        self.w1 = npz["fc1.weight"].T # (hidden, 768) -> (768, hidden): one row per feature, same as NNUtility
        self.b1 = npz["fc1.bias"] # (hidden,)
        self.w2 = npz["fc2.weight"] # full: (4096, hidden), one row per move; fromto: (128, hidden), 64 from + 64 to rows
        self.b2 = npz["fc2.bias"] # full: (4096,); fromto: (128,)

    def move_indices(self, board: Board, moves: list[Move]):
        # Same index as the label in the shards (build_dataset_lichess.move_index): from * 64 + to,
        # mirrored when black is to move (square_mirror(sq) = sq ^ 56 flips the rank)
        flip = 56 if board.turn == chess.BLACK else 0
        from_squares = np.array([move.from_square ^ flip for move in moves])
        to_squares = np.array([move.to_square ^ flip for move in moves])
        return from_squares, to_squares

    def move_scores(self, board: Board, moves: list[Move]) -> np.ndarray:
        # No moves -> no scores (np.array([]) would be a float array and can't be used as an index)
        if not moves:
            return np.zeros(0)

        # Hidden layer: same as layer 1 of NNUtility, sum of the rows of the ~32 active features
        indices = np.flatnonzero(unpack(pack(board)))
        h = np.maximum(self.w1[indices].sum(axis=0) + self.b1, 0)

        from_squares, to_squares = self.move_indices(board, moves)
        if self.head == "full":
            # Only the rows of the asked moves: (k, hidden) @ (hidden,) -> k logits
            rows = from_squares * 64 + to_squares
            return self.w2[rows] @ h + self.b2[rows]

        # fromto: logit = from_logit + to_logit (from rows 0-63, to rows 64-127)
        logits = self.w2 @ h + self.b2
        return logits[from_squares] + logits[64 + to_squares]
