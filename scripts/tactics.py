import os
import time
import argparse
import contextlib
import io

import chess

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.combined_utility import CombinedUtility
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.utilities.nn_policy import NNPolicy


"""
AI-assisted (Claude), test tooling, not part of the engine

Run a tactical test suite (EPD file) and count how many positions the agent solves

Every line of the EPD file contains a position and the best move(s) (bm),
or a move that must be avoided (am).
Default suite: Win At Chess (WAC), 300 tactical positions.

Usage: python -m scripts.tactics --time 5 --limit 50 --utility nn
       python -m scripts.tactics --time 1 --depth 20 --limit 50 --utility nn --policy nn/policy_weights.npz
"""

DEFAULT_EPD = os.path.join(os.path.dirname(__file__), '../data/wac.epd')


# Utilities that can be measured with --utility (same search, only the evaluation changes)
UTILITIES = {
    'combined': CombinedUtility,
    'nn': NNUtility,
}


def run_tactics(epd_path: str, time_limit: float, depth: int, limit: int, utility_name: str, policy_path: str | None = None):
    solved = 0
    tested = 0
    failed_ids = []
    start_total = time.time()

    with open(epd_path) as epd_file:
        lines = [line.strip() for line in epd_file if line.strip()]

    # Load the utility once (the network weights don't have to be read for every position)
    utility = UTILITIES[utility_name]()
    policy = NNPolicy(policy_path) if policy_path else None

    for line in lines[:limit]:
        board, ops = chess.Board.from_epd(line)
        position_id = ops.get('id', f"position {tested + 1}")

        agent = MinimaxAgent(utility, time_limit, depth=depth, policy=policy)

        # Hide the "info ..." lines of the agent
        with contextlib.redirect_stdout(io.StringIO()):
            move = agent.calculate_move(board, {'movetime': int(time_limit * 1000)})

        # Correct if the move is one of the best moves, or not the move to avoid
        if 'bm' in ops:
            correct = move in ops['bm']
            expected = ' '.join(board.san(m) for m in ops['bm'])
        else:
            correct = move not in ops.get('am', [])
            expected = 'not ' + ' '.join(board.san(m) for m in ops.get('am', []))

        tested += 1
        if correct:
            solved += 1
        else:
            failed_ids.append(position_id)

        print(f"{position_id:>10}  {'OK  ' if correct else 'FAIL'}  played {board.san(move):>7}  expected {expected}")

    print('-' * 50)
    print(f"{utility_name}{' + policy' if policy_path else ''}: solved {solved}/{tested} ({100 * solved / max(tested, 1):.0f}%) in {time.time() - start_total:.0f} s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epd', default=DEFAULT_EPD)
    parser.add_argument('--time', type=float, default=5.0, help='seconds per position')
    parser.add_argument('--depth', type=int, default=3, help='maximum depth (until iterative deepening exists)')
    parser.add_argument('--limit', type=int, default=50, help='number of positions to test')
    parser.add_argument('--utility', choices=UTILITIES, default='combined')
    parser.add_argument('--policy', default=None, help='policy weights file (default: handcrafted move order)')
    args = parser.parse_args()

    run_tactics(args.epd, args.time, args.depth, args.limit, args.utility, args.policy)
