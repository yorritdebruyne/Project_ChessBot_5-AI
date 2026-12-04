import chess
import numpy as np

from pathlib import Path
from chess import Board

from fiveaichess.utilities.utility import Utility
from fiveaichess.utilities.encoding import pack, unpack


"""
NNUtility
---------
Evaluates a board position with the value network (trained in nn/train_value.py).
- Inference in numpy instead of torch: torch has too much overhead per position,
  and the search evaluates every leaf
- The network scores for the side to move, board_value flips it to white's view
Positive score = advantage for WHITE
Negative score = advantage for BLACK
"""

# Path relative to this file, so the engine also finds the weights when En Croissant starts it from another folder
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "nn" / "value_weights.npz"


class NNUtility(Utility):

    def __init__(self, weights_path=DEFAULT_WEIGHTS):
        # Load the npz (keys fc1.weight, fc1.bias, fc2.weight, fc2.bias, fc3.weight, fc3.bias)
        # Store fc1.weight transposed (768, 128): one row per feature
        npz = np.load(weights_path)
        self.w1 = npz["fc1.weight"].T # (128, 768) -> (768, 128): one row per feature
        self.b1 = npz["fc1.bias"] # (128,): threshold per neuron of layer 1, added after the sum of the active rows
        self.w2 = npz["fc2.weight"] # (32, 128): stays as is, forward does w2 @ h1
        self.b2 = npz["fc2.bias"] # (32,): threshold per neuron of layer 2
        self.w3 = npz["fc3.weight"] # (1, 32): stays as is, forward does w3 @ h2
        self.b3 = npz["fc3.bias"] # (1,): shift of the final logit, the score the hidden neurons add to or subtract from

    def active_features(self, board: Board):
        # Same input as during training: 12 bitboards -> 768 features of 0/1
        features = unpack(pack(board))
        # Only keep the positions of the ones: the ~32 active features (plane * 64 + square)
        return np.flatnonzero(features)

    def forward(self, indices):
        # Layer 1: Only keep the positions of the ones: at most 32 active features (one per piece)
        h1 = np.maximum(self.w1[indices].sum(axis=0) + self.b1, 0)
        # Layer 2: ReLU(w2 @ h1 + b2), same as fc2 + torch.relu during training
        h2 = np.maximum(self.w2 @ h1 + self.b2, 0)
        # Output layer: One logit = the score for the side to move (before the sigmoid)
        return (self.w3 @ h2 + self.b3)[0]


    def board_value(self, board: Board):
        logit = self.forward(self.active_features(board))
        # Label was sigmoid(cp / 400), so logit = cp / 400 -> pawns = 4 * logit (same scale as MaterialUtility)
        # Clip at 30 pawns: the network may never come near the mate score of the search (100000)
        value = float(np.clip(4 * logit, -30, 30))
        # The network scores for the side to move, the search wants white's view
        return value if board.turn == chess.WHITE else -value