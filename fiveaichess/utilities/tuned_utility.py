import json

import chess
import numpy as np

from pathlib import Path
from chess import Board

from fiveaichess.utilities.utility import Utility
from fiveaichess.utilities.eval_features import FEATURES, MAX_PHASE, board_planes, features_from_planes, flip


"""
TunedUtility
------------
Handcrafted evaluation with weights tuned on Lichess positions (Phase 6, nn/tune_eval.py).
- Features from eval_features.py: material, bishop pair, mobility, king safety, pawn structure, rooks, tempo
- Every weight has a middlegame and an endgame value, blended by the game phase from the remaining material:
  eval = phase * middlegame + (1 - phase) * endgame (tapered evaluation)
- Optional piece-square tables (the gd_pst weights): one middlegame and one endgame table per piece type
- The features are from the side to move, board_value flips the score to white's view
Positive score = advantage for WHITE
Negative score = advantage for BLACK
"""

# Path relative to this file, so the engine also finds the weights when En Croissant starts it from another folder
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "nn" / "eval_weights.json"


class TunedUtility(Utility):

    def __init__(self, weights_path=DEFAULT_WEIGHTS):
        with open(weights_path) as f:
            data = json.load(f)
        # The weights only make sense for the features they were tuned on
        if data["features"] != FEATURES:
            raise ValueError(f"{weights_path} was tuned on other features than eval_features.FEATURES")
        self.mg = data["mg"]
        self.eg = data["eg"]
        # Piece-square tables: [phase][plane 0-5][square], None for the version without tables
        self.pst = None
        if data.get("pst_mg") is not None:
            self.pst = (data["pst_mg"], data["pst_eg"])

    def side_to_move_cp(self, board: Board) -> float:
        planes = board_planes(board)
        values, phase = features_from_planes(planes)
        middlegame = sum(w * v for w, v in zip(self.mg, values))
        endgame = sum(w * v for w, v in zip(self.eg, values))

        if self.pst is not None:
            # Own pieces add their table value, opponent pieces subtract theirs (flipped to the opponent's frame)
            for plane in range(6):
                for square in chess.SquareSet(planes[plane]):
                    middlegame += self.pst[0][plane][square]
                    endgame += self.pst[1][plane][square]
                for square in chess.SquareSet(flip(planes[plane + 6])):
                    middlegame -= self.pst[0][plane][square]
                    endgame -= self.pst[1][plane][square]

        # Tapered evaluation: 24 = all pieces on the board (middlegame), 0 = only kings and pawns (endgame)
        return (phase * middlegame + (MAX_PHASE - phase) * endgame) / MAX_PHASE

    def board_value(self, board: Board):
        # Centipawns -> pawns (same scale as MaterialUtility and NNUtility)
        # Clip at 30 pawns: the evaluation may never come near the mate score of the search (100000)
        value = float(np.clip(self.side_to_move_cp(board) / 100, -30, 30))
        # The features are from the side to move, the search wants white's view
        return value if board.turn == chess.WHITE else -value
