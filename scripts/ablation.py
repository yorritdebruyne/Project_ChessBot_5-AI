"""
Temporary test tooling, not part of the engine (do not commit)

Compares the search techniques one by one (cumulative): baseline, +LMR, +null-move, +policy LMR (E3), +PVS.
Tests: depth (nodes at fixed depth), time (depth reached), wac (tactics), sym (symmetry), match (games).

Usage: python -m scripts.ablation                      (depth + time + wac + sym, about 15-25 min)
       python -m scripts.ablation --tests match --games 40
"""
import argparse
import contextlib
import io
import math
import os
import time
from datetime import datetime

import chess

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.utilities.nn_policy import NNPolicy, DEFAULT_WEIGHTS
from scripts.bench import BENCH_POSITIONS
from scripts.match import AgentPlayer, play_game, OPENINGS, RESULTS_DIR, elo_difference

OFF = dict(use_lmr=False, use_null_move=False, use_policy_lmr=False, use_pvs=False)
CONFIGS = [
    ("baseline", {}),
    ("+lmr", {"use_lmr": True}),
    ("+null", {"use_lmr": True, "use_null_move": True}),
    ("+policy_lmr", {"use_lmr": True, "use_null_move": True, "use_policy_lmr": True}),
    ("+pvs", {"use_lmr": True, "use_null_move": True, "use_policy_lmr": True, "use_pvs": True}),
]
COUNTERS = ("lmr_reductions", "lmr_researches", "null_cutoffs", "policy_lmr_hits",
            "pvs_researches", "tt_hits", "cutoffs", "first_move_cutoffs")
WAC_PATH = os.path.join(os.path.dirname(__file__), '../data/wac.epd')

OUT = []


def emit(text=""):
    print(text, flush=True)
    OUT.append(text)


def table(headers, rows):
    emit("| " + " | ".join(headers) + " |")
    emit("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        emit("| " + " | ".join(str(cell) for cell in row) + " |")
    emit()


def make_agent(extra, utility, policy, depth=None, time_limit=1e9):
    agent = MinimaxAgent(utility, time_limit, depth=depth, policy=policy)
    agent.root_random_margin = 0.0  # reproducible
    for key, value in {**OFF, **extra}.items():
        setattr(agent, key, value)
    return agent


def search(agent, board, constraints=None):
    with contextlib.redirect_stdout(io.StringIO()):  # hide the "info ..." lines
        return agent.calculate_move(board, constraints or {})


def test_depth(args, utility, policy):
    emit(f"## Nodes at fixed depth {args.depth} ({len(BENCH_POSITIONS)} bench positions)")
    rows, base_nodes = [], None
    for name, extra in CONFIGS:
        totals = dict.fromkeys(COUNTERS, 0)
        nodes, secs = 0, 0.0
        for fen in BENCH_POSITIONS:
            agent = make_agent(extra, utility, policy, depth=args.depth)
            started = time.perf_counter()
            search(agent, chess.Board(fen))
            secs += time.perf_counter() - started
            nodes += agent.nodes
            for counter in COUNTERS:
                totals[counter] += getattr(agent, counter)
        base_nodes = base_nodes or nodes
        first = 100 * totals["first_move_cutoffs"] / max(totals["cutoffs"], 1)
        rows.append([name, nodes, f"{100 * nodes / base_nodes:.0f}%", f"{secs:.1f}", f"{nodes / secs:.0f}",
                     totals["lmr_reductions"], totals["lmr_researches"], totals["null_cutoffs"],
                     totals["policy_lmr_hits"], totals["pvs_researches"], f"{first:.0f}%"])
    table(["config", "nodes", "% of baseline", "time (s)", "nodes/s", "LMR kept", "LMR re-search",
           "null cut-offs", "policy hits", "PVS re-search", "cut-off on 1st move"], rows)


def test_time(args, utility, policy):
    emit(f"## Depth reached in {args.movetime:g} s per position")
    rows = []
    for name, extra in CONFIGS:
        depths, nodes, secs = [], 0, 0.0
        for fen in BENCH_POSITIONS:
            agent = make_agent(extra, utility, policy, time_limit=args.movetime)
            started = time.perf_counter()
            search(agent, chess.Board(fen), {'movetime': int(args.movetime * 1000)})
            secs += time.perf_counter() - started
            nodes += agent.nodes
            depths.append(agent.iteration_results[-1][0] if agent.iteration_results else 0)
        rows.append([name, f"{sum(depths) / len(depths):.2f}", min(depths), max(depths), f"{nodes / secs:.0f}"])
    table(["config", "average depth", "min", "max", "nodes/s"], rows)


def test_wac(args, utility, policy):
    with open(WAC_PATH) as epd_file:
        lines = [line.strip() for line in epd_file if line.strip()][:args.wac_limit]
    emit(f"## WAC tactics, {len(lines)} positions, {args.wac_time:g} s per position")
    rows = []
    for name, extra in CONFIGS:
        solved = 0
        for line in lines:
            board, ops = chess.Board.from_epd(line)
            agent = make_agent(extra, utility, policy, time_limit=args.wac_time)
            move = search(agent, board, {'movetime': int(args.wac_time * 1000)})
            if 'bm' in ops:
                solved += move in ops['bm']
            else:
                solved += move not in ops.get('am', [])
        rows.append([name, f"{solved}/{len(lines)}", f"{100 * solved / len(lines):.0f}%"])
    table(["config", "solved", "%"], rows)


def test_symmetry(args, utility, policy):
    emit("## Symmetry check (depth 3): score of a position vs. the mirrored position (should be equal and opposite)")
    rows = []
    for name, extra in CONFIGS:
        worst, bad = 0.0, 0
        for fen in BENCH_POSITIONS:
            board = chess.Board(fen)
            scores = []
            for position in (board, board.mirror()):
                agent = make_agent(extra, utility, policy, depth=3)
                search(agent, position)
                scores.append(agent.iteration_results[-1][2])
            diff = abs(scores[0] + scores[1])
            worst = max(worst, diff)
            bad += diff > 0.05
        rows.append([name, f"{worst:.3f}", bad])
    table(["config", "largest difference (pawns)", "positions > 0.05"], rows)
    emit("Forward pruning can give tiny differences through move-order ties; large ones point to a MAX/MIN sign error.")
    emit()


def test_match(args, utility, policy):
    emit(f"## Matches: every config against the previous one, {args.games} games, {args.agent_time:g} s per move")
    pairs = list(zip(CONFIGS[1:], CONFIGS[:-1]))
    if args.match_vs_baseline:
        pairs += [(CONFIGS[-1], CONFIGS[0])]
    rows = []
    for (new_name, new_extra), (old_name, old_extra) in pairs:
        player_a = AgentPlayer(new_name, make_agent(new_extra, utility, policy, time_limit=args.agent_time))
        player_b = AgentPlayer(old_name, make_agent(old_extra, utility, policy, time_limit=args.agent_time))
        wins = draws = losses = white_wins = black_wins = 0
        for i in range(args.games):
            opening = OPENINGS[(args.first_opening + i // 2) % len(OPENINGS)]
            a_is_white = i % 2 == 0
            white, black = (player_a, player_b) if a_is_white else (player_b, player_a)
            result = play_game(white, black, opening, 300).headers['Result']
            if result == '1/2-1/2':
                draws += 1
            elif (result == '1-0') == a_is_white:
                wins += 1
            else:
                losses += 1
            white_wins += result == '1-0'
            black_wins += result == '0-1'
            print(f"{new_name} vs {old_name}: game {i + 1}/{args.games} {result} (+{wins} ={draws} -{losses})", flush=True)
        score = (wins + 0.5 * draws) / args.games
        rows.append([f"{new_name} vs {old_name}", f"+{wins} ={draws} -{losses}", f"{100 * score:.1f}%",
                     f"{elo_difference(score):+.0f}", f"{white_wins}/{black_wins}"])
    table(["match", "result", "score", "Elo", "white wins / black wins"], rows)


TESTS = {'depth': test_depth, 'time': test_time, 'wac': test_wac, 'sym': test_symmetry, 'match': test_match}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tests', default='depth,time,wac,sym', help='comma list of: depth,time,wac,sym,match')
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--movetime', type=float, default=2.0, help='seconds per bench position (test time)')
    parser.add_argument('--wac-time', type=float, default=1.0)
    parser.add_argument('--wac-limit', type=int, default=50)
    parser.add_argument('--games', type=int, default=40)
    parser.add_argument('--agent-time', type=float, default=1.0)
    parser.add_argument('--first-opening', type=int, default=0)
    parser.add_argument('--match-vs-baseline', action='store_true', help='also play +pvs against the baseline')
    args = parser.parse_args()

    utility = NNUtility()
    policy = NNPolicy(DEFAULT_WEIGHTS)
    # Warm-up: load the networks and fill caches so the first config is not penalised
    warm_agent = make_agent({}, utility, policy, depth=3)
    search(warm_agent, chess.Board(BENCH_POSITIONS[1]))
    emit(f"# Ablation search techniques ({datetime.now():%Y-%m-%d %H:%M})")
    emit()
    for test_name in args.tests.split(','):
        TESTS[test_name.strip()](args, utility, policy)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"ablation_{datetime.now():%Y%m%d_%H%M}.md")
    with open(path, 'w') as result_file:
        result_file.write("\n".join(OUT))
    print(f"Saved in {path}")