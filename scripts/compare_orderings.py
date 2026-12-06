import os
import time
import argparse
import contextlib
import io

import chess

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.nn_policy import NNPolicy, DEFAULT_WEIGHTS
from fiveaichess.utilities.nn_utility import NNUtility
from scripts.bench import BENCH_POSITIONS


"""
AI-assisted (Claude), test tooling, not part of the engine

Compares ways to use the policy network in the move order, by the number of nodes to a fixed depth (Phase 4)

Node counts are deterministic (same on every computer, unlike time), so they show the effect of the move order alone.
Every variant keeps captures (MVV-LVA) and promotions first; they differ in how the quiet moves are ordered:
- handcrafted:         checks first, then (killer, history)                       = MinimaxAgent(policy=None)
- replace:             checks merged with the quiet moves, then (killer, policy)  (first version, 05/12)
- replace_keepchecks:  checks first, then (killer, policy)                        (the policy replaces only history)
- tiebreak:            checks first (sorted by policy), then (killer, history, policy): the policy only decides
                       between moves that killers and history rate the same (history is 0 for most moves)
                                                                                  = MinimaxAgent(policy=...) since 06/12
- root:                tiebreak at the root only, handcrafted everywhere else
The policy is used at nodes with remaining depth >= 2 and at the root, like MinimaxAgent.

Check before measuring: handcrafted and tiebreak must give exactly the node counts of the real MinimaxAgent
(without/with policy) on the first positions; if order_moves in the engine changes, this script stops.

Positions: data/ordering_positions.txt (115 positions from our own games, default) or the 10 bench positions.

Usage: python -m scripts.compare_orderings --depth 4
       python -m scripts.compare_orderings --depth 5 --limit 40 --variants handcrafted,tiebreak
       python -m scripts.compare_orderings --depth 4 --positions bench
"""

DEFAULT_POSITIONS = os.path.join(os.path.dirname(__file__), '../data/ordering_positions.txt')

VARIANTS = ['handcrafted', 'replace', 'replace_keepchecks', 'tiebreak', 'root']


class OrderingAgent(MinimaxAgent):

    def __init__(self, utility, policy, variant: str):
        super().__init__(utility, 1e9)
        # Own attribute instead of self.policy, so MinimaxAgent's own policy code stays off
        self.variant_policy = policy
        self.variant = variant

    def order_moves(self, board, ply=0, depth=None):
        variant = self.variant
        if variant == 'root':
            variant = 'tiebreak' if depth is None else 'handcrafted'

        captures = []
        promotions = []
        checks = []
        others = []

        for move in board.legal_moves:
            if board.is_capture(move):
                captures.append(move)
            elif move.promotion:
                promotions.append(move)
            else:
                board.push(move)
                if board.is_check():
                    checks.append(move)
                else:
                    others.append(move)
                board.pop()

        captures.sort(key=lambda move: self.capture_score(board, move), reverse=True)
        promotions.sort(key=lambda move: self.piece_values[move.promotion], reverse=True)

        killers = self.killer_moves.get(ply, [])

        def killer_rank(move):
            return len(killers) - killers.index(move) if move in killers else 0

        def history(move):
            return self.history_scores.get((board.turn, move.from_square, move.to_square), 0)

        # Same rule as MinimaxAgent: policy only at the root and at nodes with remaining depth >= 2 (and only with quiet moves)
        use_policy = variant != 'handcrafted' and (depth is None or depth >= self.policy_min_depth) and len(checks + others) > 0
        if not use_policy:
            others.sort(key=lambda move: (killer_rank(move), history(move)), reverse=True)
            return captures + promotions + checks + others

        scores = dict(zip(checks + others, self.variant_policy.move_scores(board, checks + others)))

        if variant == 'replace':
            quiet = checks + others
            quiet.sort(key=lambda move: (killer_rank(move), scores[move]), reverse=True)
            return captures + promotions + quiet

        if variant == 'replace_keepchecks':
            others.sort(key=lambda move: (killer_rank(move), scores[move]), reverse=True)
            return captures + promotions + checks + others

        if variant == 'tiebreak':
            checks.sort(key=lambda move: scores[move], reverse=True)
            others.sort(key=lambda move: (killer_rank(move), history(move), scores[move]), reverse=True)
            return captures + promotions + checks + others

        raise ValueError(f"unknown variant: {variant}")


def search_nodes(agent, fen: str, depth: int) -> int:
    # Hide the "info ..." lines of the agent
    with contextlib.redirect_stdout(io.StringIO()):
        agent.calculate_move(chess.Board(fen), {'depth': depth})
    return agent.nodes


def load_positions(name: str):
    if name == 'bench':
        return list(BENCH_POSITIONS)
    with open(name) as positions_file:
        return [line.strip() for line in positions_file if line.strip() and not line.startswith('#')]


def main(args):
    utility = NNUtility()
    policy = NNPolicy(args.weights)
    positions = load_positions(args.positions)[:args.limit]
    variants = args.variants.split(',')

    # Check: the re-implemented orders must match the engine exactly (3 positions, depth 3)
    for fen in positions[:3]:
        assert search_nodes(OrderingAgent(utility, policy, 'handcrafted'), fen, 3) == search_nodes(MinimaxAgent(utility, 1e9), fen, 3), \
            "handcrafted variant differs from MinimaxAgent(policy=None): order_moves in the engine changed"
        assert search_nodes(OrderingAgent(utility, policy, 'tiebreak'), fen, 3) == search_nodes(MinimaxAgent(utility, 1e9, policy=policy), fen, 3), \
            "tiebreak variant differs from MinimaxAgent(policy=...): order_moves in the engine changed"
    print(f"check OK: variants match MinimaxAgent; depth {args.depth}, {len(positions)} positions")
    print()

    baseline = None
    for variant in variants:
        start = time.perf_counter()
        nodes = [search_nodes(OrderingAgent(utility, policy, variant), fen, args.depth) for fen in positions]
        elapsed = time.perf_counter() - start

        if baseline is None:
            baseline = nodes
        fewer = sum(1 for own, base in zip(nodes, baseline) if own < base)
        more = sum(1 for own, base in zip(nodes, baseline) if own > base)
        change = 100 * (sum(nodes) / sum(baseline) - 1)
        print(f"{variant:20s} {sum(nodes):10d} nodes  {change:+6.1f}%  fewer nodes in {fewer:3d}, more in {more:3d} positions  ({elapsed:.0f} s)")

    print(f"(compared with the first variant: {variants[0]})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--positions', default=DEFAULT_POSITIONS, help="FEN file, or 'bench' for the 10 bench positions")
    parser.add_argument('--limit', type=int, default=None, help='only the first N positions')
    parser.add_argument('--variants', default=','.join(VARIANTS), help='comma-separated, the first one is the baseline')
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    main(parser.parse_args())
