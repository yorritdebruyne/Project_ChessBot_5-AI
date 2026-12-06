import os
import io
import glob
import json
import time
import zlib
import random
import argparse
import contextlib

import chess
import chess.engine
import chess.pgn

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.utilities.nn_policy import NNPolicy


"""
AI-assisted (Claude), test tooling, not part of the engine

Builds the cached iterative-deepening table for the think controller (Phase 5, "fast training trick")

For every position our engine searches once with iterative deepening up to a time cap (well above the normal
budget) and we store per finished depth: best move, score, nodes and seconds. Stockfish then scores every distinct
best move of the table once, so the loss of playing the move of depth d is known for every d. A training episode
for the controller is then a walk through this table ("stop at depth d or go deeper") instead of a real search,
so thousands of episodes per second instead of one per second.

Positions: from our own games (results/*.pgn), only positions where our engine (MinimaxAgent) is to move, so the
controller learns on the kind of positions it will really meet (the Lichess shards only hold quiet positions,
and the controller needs the critical ones too). The first plies are skipped (our 20 match openings repeat),
duplicate positions are removed, positions with one legal move are skipped (nothing to decide).
Split by game into train / val / test (70/15/15, L4: positions of the same game are similar, so splitting
per position would leak).

The engine is the one of chess_engine.py: NNUtility (v3) + NNPolicy, no controller, no depth cap, movetime = cap.
Times depend on the computer and on its load: run on an idle laptop, one job at a time.

Output: one JSON line per position (data/think_table.jsonl, stays local via .gitignore). The script appends and
skips positions that are already in the file, so a stopped run can simply be started again.
  fen, game, split, ply
  depths:     [[depth, move, score, nodes, seconds], ...]   score in pawns from the side to move's view
  total_time: seconds of the whole search (the unfinished last depth = total_time - sum of the depth times)
  sf:         {"best_move", "best", "moves": {move: score}}  Stockfish centipawns from the side to move's view
              (mate = +-10000, like the shards), every move scored with the same limit (root_moves=[move])

Usage: python -m scripts.build_think_table --limit 20 --out data/think_table_test.jsonl   (test: time per position)
       python -m scripts.build_think_table --limit 6000 --cap 4                          (overnight run)
Stockfish is found via the environment variable UCI_ENGINE_PATH.
"""

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '../results')
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), '../data/think_table.jsonl')

MATE_CP = 10000 # same convention as the shards


def game_split(game_id: str) -> str:
    # Deterministic split by game (the same game always lands in the same set)
    bucket = zlib.crc32(game_id.encode()) % 100
    if bucket < 70:
        return 'train'
    if bucket < 85:
        return 'val'
    return 'test'


def collect_positions(pgn_pattern: str, skip_plies: int) -> list[dict]:
    positions = []
    seen = set()
    for path in sorted(glob.glob(pgn_pattern)):
        with open(path) as pgn_file:
            game_index = 0
            while True:
                game = chess.pgn.read_game(pgn_file)
                if game is None:
                    break
                game_id = f"{os.path.basename(path)}#{game_index}"
                game_index += 1
                ours = {chess.WHITE: game.headers.get('White', '').startswith('MinimaxAgent'),
                        chess.BLACK: game.headers.get('Black', '').startswith('MinimaxAgent')}

                board = game.board()
                for move in game.mainline_moves():
                    if board.ply() >= skip_plies and ours[board.turn] and not board.is_game_over():
                        key = board.epd() # position without move counters, for the duplicates
                        if key not in seen and board.legal_moves.count() > 1:
                            seen.add(key)
                            positions.append({'fen': board.fen(), 'game': game_id,
                                              'split': game_split(game_id), 'ply': board.ply()})
                    board.push(move)
    return positions


def pov_cp(score: chess.engine.PovScore, color: chess.Color) -> int:
    return score.pov(color).score(mate_score=MATE_CP)


def search_table(agent: MinimaxAgent, board: chess.Board, cap: float) -> tuple[list, float]:
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()): # hide the "info ..." lines
        agent.calculate_move(board.copy(), {'movetime': int(cap * 1000)})
    total_time = time.perf_counter() - started

    # Scores of the agent are white-positive (MAX/MIN), stored from the side to move's view like Stockfish's
    sign = 1 if board.turn == chess.WHITE else -1
    depths = [[depth, move.uci(), round(sign * score, 4), nodes, round(seconds, 4)]
              for depth, move, score, nodes, seconds in agent.iteration_results]
    return depths, total_time


def stockfish_scores(engine, board: chess.Board, moves: list[str], limit: chess.engine.Limit) -> dict:
    root = engine.analyse(board, limit)
    scores = {}
    for uci in moves:
        info = engine.analyse(board, limit, root_moves=[chess.Move.from_uci(uci)])
        scores[uci] = pov_cp(info['score'], board.turn)
    best_move = root['pv'][0].uci() if root.get('pv') else None
    return {'best_move': best_move, 'best': pov_cp(root['score'], board.turn), 'moves': scores}


def build(args):
    uci_engine_path = os.getenv('UCI_ENGINE_PATH')
    if not uci_engine_path:
        raise EnvironmentError('Environment variable UCI_ENGINE_PATH not defined')

    positions = collect_positions(args.pgn, args.skip_plies)
    counts = {s: sum(p['split'] == s for p in positions) for s in ('train', 'val', 'test')}
    print(f"{len(positions)} positions in {args.pgn} (train {counts['train']} / val {counts['val']} / test {counts['test']})")

    # Random order (fixed seed), so a partial run still covers all games
    random.Random(args.seed).shuffle(positions)
    positions = positions[:args.limit] if args.limit else positions

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as out_file:
            done = {json.loads(line)['fen'] for line in out_file if line.strip()}
    todo = [p for p in positions if p['fen'] not in done]
    print(f"{len(done)} already in {args.out}, {len(todo)} to do, cap {args.cap:g} s, Stockfish depth {args.sf_depth}", flush=True)

    agent = MinimaxAgent(NNUtility(), 1e9, policy=NNPolicy()) # = chess_engine.py, without depth cap
    engine = chess.engine.SimpleEngine.popen_uci(uci_engine_path)
    engine.configure({'Threads': 1, 'Hash': 64})
    limit = chess.engine.Limit(depth=args.sf_depth)

    run_started = time.perf_counter()
    reached = {}
    try:
        for i, position in enumerate(todo):
            board = chess.Board(position['fen'])
            depths, total_time = search_table(agent, board, args.cap)

            sf_started = time.perf_counter()
            distinct_moves = list(dict.fromkeys(d[1] for d in depths))
            position['depths'] = depths
            position['total_time'] = round(total_time, 4)
            position['sf'] = stockfish_scores(engine, board, distinct_moves, limit)
            sf_time = time.perf_counter() - sf_started

            with open(args.out, 'a') as out_file:
                out_file.write(json.dumps(position) + '\n')

            max_depth = depths[-1][0] if depths else 0
            reached[max_depth] = reached.get(max_depth, 0) + 1
            if (i + 1) % args.print_every == 0 or i + 1 == len(todo):
                elapsed = time.perf_counter() - run_started
                per_position = elapsed / (i + 1)
                print(f"{i + 1}/{len(todo)}  last: depth {max_depth}, {len(distinct_moves)} moves, "
                      f"search {total_time:.2f} s, Stockfish {sf_time:.2f} s  |  {per_position:.2f} s/position, "
                      f"~{per_position * (len(todo) - i - 1) / 3600:.1f} h left", flush=True)
    finally:
        engine.quit()

    print('-' * 50)
    print(f"Done: {len(todo)} positions in {(time.perf_counter() - run_started) / 60:.1f} min -> {args.out}")
    print("Deepest finished depth within the cap: " + ', '.join(f"d{d}: {n}" for d, n in sorted(reached.items())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pgn', default=os.path.join(RESULTS_DIR, 'match_*.pgn'), help='games to take positions from')
    parser.add_argument('--out', default=DEFAULT_OUT)
    parser.add_argument('--limit', type=int, default=None, help='maximum number of positions (default: all)')
    parser.add_argument('--cap', type=float, default=4.0, help='seconds of iterative deepening per position')
    parser.add_argument('--sf-depth', type=int, default=14, help='Stockfish depth for every score')
    parser.add_argument('--skip-plies', type=int, default=8, help='skip the first plies of every game (openings repeat)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--print-every', type=int, default=10)
    build(parser.parse_args())
