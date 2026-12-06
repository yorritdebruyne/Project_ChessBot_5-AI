import time
import argparse
import contextlib
import io
from collections import defaultdict

import chess

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.nn_policy import NNPolicy, DEFAULT_WEIGHTS
from fiveaichess.utilities.nn_utility import NNUtility
from scripts.bench import BENCH_POSITIONS


"""
AI-assisted (Claude), test tooling, not part of the engine

Measures WHY the policy network does (or doesn't) change the number of nodes in the search (Phase 4)

Runs the bench positions with a subclass of MinimaxAgent that only observes (the search itself is not changed:
same moves, same node counts as bench.py) and counts:
1. Nodes per remaining depth (alpha-beta nodes) + quiescence nodes: at which nodes the policy is used at all (depth >= 2)
2. Cut-offs per remaining depth and the % on the first move tried
3. The kind of move that causes the cut-off: capture, promotion, killer, check, other quiet move
4. At nodes with depth >= 2 where a quiet move caused the cut-off: where both orders put that move among the quiet moves,
   the handcrafted order with the killers and history of THIS search vs the policy order (both computed at the same node)
5. Time spent inside the policy network vs the whole search

Usage: python -m scripts.analyze_ordering --depth 4
       python -m scripts.analyze_ordering --depth 4 --policy nn/policy_weights.npz   (the search uses the policy)
"""

KINDS = ['capture', 'promotion', 'killer', 'check', 'quiet']


class ObservedAgent(MinimaxAgent):

    def __init__(self, utility, policy_for_search, policy_for_comparison):
        super().__init__(utility, 1e9, policy=policy_for_search)
        # The network used to compute the policy order next to the handcrafted order (also when the search doesn't use it)
        self.comparison_policy = policy_for_comparison
        self.alphabeta_nodes = defaultdict(int) # remaining depth -> number of alpha-beta nodes
        self.quiescence_nodes = 0
        self.cutoffs_by_depth = defaultdict(lambda: [0, 0]) # remaining depth -> [cut-offs, on the first move]
        self.cutoff_kinds = defaultdict(lambda: defaultdict(int)) # 'depth>=2' / 'depth<2' -> kind -> count
        self.quiet_ranks = [] # (place in handcrafted quiet order, place in policy quiet order), 0 = first
        self.orders = {} # ply -> (handcrafted quiet order, policy quiet order) of the node being searched at that ply
        self.pending = None

    def alphabeta(self, board, depth, alpha, beta, maximizing_player, ply=0):
        self.alphabeta_nodes[depth] += 1
        return super().alphabeta(board, depth, alpha, beta, maximizing_player, ply)

    def quiescence(self, board, alpha, beta, ply=0):
        self.quiescence_nodes += 1
        return super().quiescence(board, alpha, beta, ply)

    def order_moves(self, board, ply=0, depth=None):
        ordered = super().order_moves(board, ply, depth)

        # At the nodes where the policy would be used: also compute both orders of the quiet moves, to compare them
        if depth is not None and depth >= self.policy_min_depth:
            search_policy = self.policy
            self.policy = None
            handcrafted = super().order_moves(board, ply, depth)
            self.policy = search_policy

            quiet = [move for move in handcrafted if not board.is_capture(move) and not move.promotion]
            # move_scores needs at least one move (order_moves in the engine also only calls it then)
            scores = dict(zip(quiet, self.comparison_policy.move_scores(board, quiet))) if quiet else {}
            by_policy = sorted(quiet, key=lambda move: scores[move], reverse=True)
            self.orders[ply] = (quiet, by_policy)
        else:
            self.orders.pop(ply, None)

        return ordered

    def _record_quiet_cutoff(self, board, move, depth, ply):
        # Called just before _count_cutoff, with the move that caused the cut-off (killers not yet updated)
        if board.is_capture(move):
            kind = 'capture'
        elif move.promotion:
            kind = 'promotion'
        elif move in self.killer_moves.get(ply, []):
            kind = 'killer'
        elif board.gives_check(move):
            kind = 'check'
        else:
            kind = 'quiet'
        self.pending = (depth, kind, move, ply)
        super()._record_quiet_cutoff(board, move, depth, ply)

    def _count_cutoff(self, index):
        super()._count_cutoff(index)
        depth, kind, move, ply = self.pending
        self.cutoffs_by_depth[depth][0] += 1
        self.cutoffs_by_depth[depth][1] += index == 0
        self.cutoff_kinds['depth>=2' if depth >= self.policy_min_depth else 'depth<2'][kind] += 1

        if ply in self.orders and kind not in ('capture', 'promotion'):
            handcrafted, by_policy = self.orders[ply]
            self.quiet_ranks.append((handcrafted.index(move), by_policy.index(move)))


def percent(part, total):
    return f"{100 * part / max(total, 1):5.1f}%"


def main(args):
    utility = NNUtility()
    # Two network objects: one for the comparison order (always computed), one for the search (only timed one)
    comparison_policy = NNPolicy(DEFAULT_WEIGHTS)
    policy = NNPolicy(args.policy or DEFAULT_WEIGHTS)
    use_policy = args.policy is not None

    # Time inside the network: wrap move_scores of this policy object with a timer
    policy_time = [0.0, 0]
    original_scores = policy.move_scores

    def timed_scores(board, moves):
        start = time.perf_counter()
        scores = original_scores(board, moves)
        policy_time[0] += time.perf_counter() - start
        policy_time[1] += 1
        return scores

    totals = ObservedAgent(utility, None, comparison_policy) # only used to add up the counters
    per_position = []
    search_time = 0.0

    for number, fen in enumerate(BENCH_POSITIONS, 1):
        board = chess.Board(fen)
        agent = ObservedAgent(utility, None, comparison_policy)
        if use_policy:
            agent.policy = policy
            policy.move_scores = timed_scores
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            agent.calculate_move(board, {'depth': args.depth})
        elapsed = time.perf_counter() - start
        policy.move_scores = original_scores
        search_time += elapsed

        # The comparison work (second order + network) is inside elapsed, so time is only reported for the policy calls
        for depth, count in agent.alphabeta_nodes.items():
            totals.alphabeta_nodes[depth] += count
        totals.quiescence_nodes += agent.quiescence_nodes
        for depth, (cuts, first) in agent.cutoffs_by_depth.items():
            totals.cutoffs_by_depth[depth][0] += cuts
            totals.cutoffs_by_depth[depth][1] += first
        for group, kinds in agent.cutoff_kinds.items():
            for kind, count in kinds.items():
                totals.cutoff_kinds[group][kind] += count
        totals.quiet_ranks += agent.quiet_ranks
        per_position.append((number, agent.nodes, agent.cutoff_kinds['depth>=2'], len(agent.quiet_ranks)))

    nodes = sum(totals.alphabeta_nodes.values()) + totals.quiescence_nodes
    print(f"search order: {'POLICY ' + args.policy if use_policy else 'HANDCRAFTED'}, depth {args.depth}, {len(BENCH_POSITIONS)} positions, {nodes} nodes")
    print()

    # 1. where are the nodes
    print("1. nodes per remaining depth (policy is used at depth >= 2 and at the root)")
    for depth in sorted(totals.alphabeta_nodes, reverse=True):
        print(f"   depth {depth}:     {totals.alphabeta_nodes[depth]:8d}  {percent(totals.alphabeta_nodes[depth], nodes)}")
    print(f"   quiescence:  {totals.quiescence_nodes:8d}  {percent(totals.quiescence_nodes, nodes)}")
    print("   (a depth-0 node is counted twice by the agent: once as alpha-beta node, once as quiescence node)")
    print()

    # 2. cut-offs per depth
    print("2. cut-offs per remaining depth")
    for depth in sorted(totals.cutoffs_by_depth, reverse=True):
        cuts, first = totals.cutoffs_by_depth[depth]
        print(f"   depth {depth}: {cuts:6d} cut-offs, on the first move {percent(first, cuts)}")
    print()

    # 3. which kind of move causes the cut-off
    print("3. kind of move that causes the cut-off")
    for group in ('depth>=2', 'depth<2'):
        kinds = totals.cutoff_kinds[group]
        total = sum(kinds.values())
        print(f"   {group:9s} ({total:6d}): " + "  ".join(f"{kind} {percent(kinds[kind], total)}" for kind in KINDS))
    print()

    # 4. quiet cut-off moves at depth >= 2: place in both orders
    ranks = totals.quiet_ranks
    if ranks:
        hand_first = sum(1 for hand, pol in ranks if hand == 0)
        policy_first = sum(1 for hand, pol in ranks if pol == 0)
        hand_top3 = sum(1 for hand, pol in ranks if hand < 3)
        policy_top3 = sum(1 for hand, pol in ranks if pol < 3)
        print(f"4. quiet/killer/check cut-off moves at depth >= 2 ({len(ranks)}): place among the quiet moves at that node")
        print(f"   handcrafted (killers + history of this search): first {percent(hand_first, len(ranks))}  top-3 {percent(hand_top3, len(ranks))}  mean place {sum(h for h, p in ranks) / len(ranks):.2f}")
        print(f"   policy network:                                 first {percent(policy_first, len(ranks))}  top-3 {percent(policy_top3, len(ranks))}  mean place {sum(p for h, p in ranks) / len(ranks):.2f}")
        print()

    # 5. time in the network
    if use_policy:
        print(f"5. policy calls: {policy_time[1]}, {policy_time[0]:.2f} s = {1e6 * policy_time[0] / max(policy_time[1], 1):.1f} us per call "
              f"({percent(policy_time[0], search_time)} of the search time, which here includes the comparison work)")
        print()

    print("per position: nodes, kinds of cut-offs at depth >= 2, quiet cut-offs at depth >= 2")
    for number, position_nodes, kinds, quiet_count in per_position:
        print(f"   {number:2d}  {position_nodes:7d}  " + " ".join(f"{kind[:4]} {kinds[kind]}" for kind in KINDS) + f"  | {quiet_count}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--policy', default=None, help='policy weights file used BY THE SEARCH (default: handcrafted order; the comparison always uses nn/policy_weights.npz)')
    main(parser.parse_args())
