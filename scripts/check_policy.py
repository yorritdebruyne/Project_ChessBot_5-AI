import time
import argparse

import chess
import numpy as np
import torch

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.encoding import pack, unpack
from fiveaichess.utilities.nn_policy import NNPolicy, DEFAULT_WEIGHTS
from fiveaichess.utilities.nn_utility import NNUtility
from nn.model import PolicyNetwork


"""
AI-assisted (Claude), test tooling, not part of the engine

Checks the numpy policy network in the engine (NNPolicy) and measures how well it orders the moves

1. Same output: NNPolicy.move_scores must give the same logits as PolicyNetwork (torch) for the same weights.
2. Symmetry: board.mirror() (colours swapped) with the mirrored moves must give exactly the same scores.
   This tests the mirroring of the move index when black is to move.
3. Accuracy on the test set, among the LEGAL moves (as the engine uses it; train_policy.py counts over all 4096):
   - top-1 / top-3 among all legal moves
   - top-1 / top-3 among the quiet moves (no capture), the moves the network orders in the search
   compared with the handcrafted order of MinimaxAgent (checks first, then the order of python-chess;
   killers and history are empty at the start of a search) and with a random order.
4. Speed: move_scores calls per second (the cost per ordered node in the search).

The test positions come from the shards as 12 bitboards (side to move = white after mirroring), so the board is
rebuilt here; castling rights are guessed from the king and rook squares, en passant is unknown (rare as a label).

Usage: python -m scripts.check_policy
       python -m scripts.check_policy --weights nn/policy_weights_fromto_h256_wd0.npz
"""

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def board_from_bitboards(bitboards: np.ndarray) -> chess.Board:
    # Plane 0-5 = own pieces (white after mirroring), 6-11 = opponent pieces (black)
    board = chess.Board(None)
    for plane in range(12):
        color = chess.WHITE if plane < 6 else chess.BLACK
        for square in chess.scan_forward(int(bitboards[plane])):
            board.set_piece_at(square, chess.Piece(PIECE_TYPES[plane % 6], color))

    # Castling rights: only possible when king and rook still stand on their start squares
    castling = ""
    for king_square, rook_square, symbol, color in [(chess.E1, chess.H1, "K", chess.WHITE), (chess.E1, chess.A1, "Q", chess.WHITE),
                                                    (chess.E8, chess.H8, "k", chess.BLACK), (chess.E8, chess.A8, "q", chess.BLACK)]:
        if board.piece_at(king_square) == chess.Piece(chess.KING, color) and board.piece_at(rook_square) == chess.Piece(chess.ROOK, color):
            castling += symbol
    board.set_castling_fen(castling or "-")
    board.turn = chess.WHITE
    return board


def load_torch_model(weights_path):
    # Same weights as NNPolicy, loaded into the network class from training
    npz = np.load(weights_path)
    head = str(npz["head"])
    model = PolicyNetwork(npz["fc1.weight"].shape[0], head)
    model.load_state_dict({key: torch.from_numpy(npz[key]) for key in npz.files if key != "head"})
    model.eval()
    return model


def rank_of(label: int, moves: list[chess.Move], order: list[int]) -> int:
    # Place (0 = first) of the label move in the ordered list, -1 when it isn't in the list
    for place, index in enumerate(order):
        move = moves[index]
        if move.from_square * 64 + move.to_square == label:
            return place
    return -1


def main(args):
    policy = NNPolicy(args.weights)
    model = load_torch_model(args.weights)
    # Agent without policy: its order_moves is the handcrafted order we compare with
    handcrafted = MinimaxAgent(NNUtility(), 1.0)

    arrays = np.load(f"{args.shards_dir}/test_00000.npz")
    bitboards, labels = arrays["X"][:args.positions], arrays["move"][:args.positions].astype(int)
    boards = [board_from_bitboards(bb) for bb in bitboards]
    print(f"head: {policy.head}, test positions: {len(boards)}")

    # 1. numpy vs torch (on the legal moves of the first 500 positions)
    features = np.stack([unpack(pack(board)) for board in boards[:500]]).astype(np.float32)
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(features)).numpy()
    max_difference = 0.0
    for board, logits in zip(boards[:500], torch_logits):
        moves = list(board.legal_moves)
        rows = [move.from_square * 64 + move.to_square for move in moves]
        max_difference = max(max_difference, np.abs(policy.move_scores(board, moves) - logits[rows]).max())
    print(f"1. numpy vs torch: max |logit difference| = {max_difference:.2e} over 500 positions")
    assert max_difference < 1e-3, "NNPolicy gives other outputs than the torch network"

    # 2. symmetry: the mirrored position (black to move) with the mirrored moves must give the same scores
    asymmetric = 0
    for board in boards[:500]:
        moves = list(board.legal_moves)
        mirrored_moves = [chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion) for move in moves]
        if not np.array_equal(policy.move_scores(board, moves), policy.move_scores(board.mirror(), mirrored_moves)):
            asymmetric += 1
    print(f"2. symmetry: {asymmetric} of 500 positions not symmetric")
    assert asymmetric == 0, "move_scores(board) != move_scores(board.mirror()) with mirrored moves"

    # 3. accuracy among the legal moves
    top1 = top3 = quiet_top1 = quiet_top3 = hand_top1 = hand_top3 = 0
    random_top1 = random_top3 = 0.0
    for board, label in zip(boards, labels):
        moves = list(board.legal_moves)
        scores = policy.move_scores(board, moves)
        order = list(np.argsort(-scores, kind="stable"))
        place = rank_of(label, moves, order)
        top1 += place == 0
        top3 += 0 <= place < 3

        # Quiet moves only (the part the network orders in the search)
        quiet = [index for index in order if not board.is_capture(moves[index])]
        place = rank_of(label, moves, quiet)
        quiet_top1 += place == 0
        quiet_top3 += 0 <= place < 3
        random_top1 += 1 / len(quiet)
        random_top3 += min(3, len(quiet)) / len(quiet)

        # Handcrafted order of the agent, quiet part (captures always come first in both orders)
        hand_moves = [move for move in handcrafted.order_moves(board) if not board.is_capture(move)]
        place = rank_of(label, hand_moves, list(range(len(hand_moves))))
        hand_top1 += place == 0
        hand_top3 += 0 <= place < 3

    count = len(boards)
    print(f"3. accuracy among the legal moves ({count} test positions):")
    print(f"   policy, all legal moves:    top-1 {100 * top1 / count:.2f}%   top-3 {100 * top3 / count:.2f}%")
    print(f"   policy, quiet moves:        top-1 {100 * quiet_top1 / count:.2f}%   top-3 {100 * quiet_top3 / count:.2f}%")
    print(f"   handcrafted, quiet moves:   top-1 {100 * hand_top1 / count:.2f}%   top-3 {100 * hand_top3 / count:.2f}%")
    print(f"   random, quiet moves:        top-1 {100 * random_top1 / count:.2f}%   top-3 {100 * random_top3 / count:.2f}%")

    # 4. speed of move_scores on the quiet moves (what order_moves asks)
    calls = [(board, [move for move in board.legal_moves if not board.is_capture(move)]) for board in boards[:2000]]
    start = time.perf_counter()
    for board, moves in calls:
        policy.move_scores(board, moves)
    elapsed = time.perf_counter() - start
    print(f"4. speed: {len(calls) / elapsed:.0f} calls/s ({1e6 * elapsed / len(calls):.1f} us per call, "
          f"{np.mean([len(moves) for _, moves in calls]):.1f} moves per call)")

    print("check OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--positions', type=int, default=30000, help='number of test positions (the test shard has 29 415)')
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    parser.add_argument('--shards-dir', default='data/shards')
    main(parser.parse_args())
