import time
import random
import argparse

import chess
import numpy as np
import torch

from fiveaichess.utilities.encoding import pack, unpack
from fiveaichess.utilities.nn_utility import NNUtility, DEFAULT_WEIGHTS
from nn.model import ValueNetwork


"""
AI-assisted (Claude), test tooling, not part of the engine

Checks the numpy value network in the engine (NNUtility) against the torch network from training

1. Same output: NNUtility.forward must give the same logit as ValueNetwork (torch) for the same weights.
   This is the only test that catches a mistake in the encoding or in the forward pass:
   a wrong network still returns numbers that look plausible.
2. Symmetry: board.mirror() (colours swapped, other side to move) must give exactly -board_value.
   Because the encoding is from the side to move, this mainly tests the sign flip in board_value.
3. Speed: evaluations per second of NNUtility.board_value (the cost per leaf in the search).

Positions: the start position + positions from random games (all phases of the game).

Usage: python -m scripts.check_nn_utility --positions 2000
"""


def random_positions(count: int, seed: int = 1):
    # Play random games and keep every position, so openings, middlegames and endgames are all tested
    random.seed(seed)
    positions = [chess.Board()]

    while len(positions) < count:
        board = chess.Board()
        while not board.is_game_over() and len(positions) < count:
            board.push(random.choice(list(board.legal_moves)))
            positions.append(board.copy(stack=False))

    return positions


def load_torch_model(weights_path):
    # Same weights as NNUtility, loaded into the network class from training
    npz = np.load(weights_path)
    hidden1, hidden2 = npz["fc1.weight"].shape[0], npz["fc2.weight"].shape[0]
    model = ValueNetwork(hidden1, hidden2)
    model.load_state_dict({key: torch.from_numpy(npz[key]) for key in npz.files})
    model.eval()
    return model


def main(args):
    utility = NNUtility(args.weights)
    model = load_torch_model(args.weights)
    positions = random_positions(args.positions)

    # 1. numpy vs torch
    features = np.stack([unpack(pack(board)) for board in positions]).astype(np.float32)
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(features)).numpy()
    numpy_logits = np.array([utility.forward(utility.active_features(board)) for board in positions])

    max_difference = np.abs(torch_logits - numpy_logits).max()
    print(f"1. numpy vs torch: max |logit difference| = {max_difference:.2e} over {len(positions)} positions")
    assert max_difference < 1e-4, "NNUtility gives other outputs than the torch network"

    # 2. symmetry: mirrored position must give exactly the opposite value
    asymmetric = sum(1 for board in positions if utility.board_value(board) != -utility.board_value(board.mirror()))
    print(f"2. symmetry: {asymmetric} of {len(positions)} positions not symmetric")
    assert asymmetric == 0, "board_value(board) != -board_value(board.mirror())"

    # Sanity: start position should be close to 0 (slightly positive for white)
    print(f"   start position: {utility.board_value(chess.Board()):+.2f} pawns")

    # 3. speed of board_value (what the search calls at every leaf)
    start = time.perf_counter()
    for board in positions:
        utility.board_value(board)
    elapsed = time.perf_counter() - start
    print(f"3. speed: {len(positions) / elapsed:.0f} evals/s ({1e6 * elapsed / len(positions):.1f} us per position)")

    print("check OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--positions', type=int, default=2000)
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    main(parser.parse_args())
