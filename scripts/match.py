import os
import math
import argparse
import contextlib
import io
import time
from datetime import datetime

import chess
import chess.engine
import chess.pgn

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.combined_utility import CombinedUtility
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.utilities.tuned_utility import TunedUtility
from fiveaichess.utilities.nn_policy import NNPolicy
from fiveaichess.agents.think_controller import RuleController, load_think_controller


"""
AI-assisted (Claude), test tooling, not part of the engine

Play a match between two players and estimate the Elo difference

A player is one of our agents or a UCI engine (e.g. Stockfish).
Every opening is played twice, once with each color, so the match is fair.
All games are saved in a PGN file in the results folder.

Usage: python -m scripts.match --games 20 --sf-skill 0 --utility nn
       python -m scripts.match --games 20 --utility nn --vs-utility combined   (NN vs handcrafted, same search)
       python -m scripts.match --games 20 --utility nn --weights nn/value_weights_h256-64_wd0_sigmoid.npz --vs-utility nn
                                                                              (new network vs v1, same search)
       python scripts/match.py --games 20 --sf-elo 1400
       python -m scripts.match --games 20 --depth 20 --agent-time 1 --utility nn --policy nn/policy_weights.npz --vs-utility nn
                                                                              (with vs without policy network, same evaluation)
       python -m scripts.match --auto-elo                                    (adaptive Elo estimate)
       python -m scripts.match --games 20 --clock 30+0.5 --utility nn --policy nn/policy_weights.npz --vs-utility nn --vs-policy nn/policy_weights.npz
                                                                              (game clock: base 30 s + 0.5 s per move, Phase 5)
       python -m scripts.match --games 40 --depth 20 --agent-time 1 --vs-agent-time 2 --utility nn --policy nn/policy_weights.npz --vs-utility nn --vs-policy nn/policy_weights.npz
                                                                              (fixed 1 s vs fixed 2 s: what a doubling of time is worth)
       python -m scripts.match --games 40 --clock 30+0.5 --utility nn --policy nn/policy_weights.npz --controller fqi --vs-utility nn --vs-policy nn/policy_weights.npz
                                                                              (think controller vs fixed time on the same clock, Phase 5)
       python -m scripts.match --games 40 --depth 20 --agent-time 1 --utility tuned --weights nn/eval_weights_gd.json --vs-utility combined
                                                                              (tuned vs hand-picked handcrafted evaluation, Phase 6)
With --clock both players get a clock (wtime/btime/winc/binc like a GUI), the agents have no depth cap and decide
their own time per move; running out of time loses the game. The summary shows the average time per move per player.
Stockfish is found via the environment variable UCI_ENGINE_PATH.
"""

# Short openings (UCI moves) to get different games
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6",
    "e2e4 c7c5 g1f3 d7d6",
    "e2e4 e7e6 d2d4 d7d5",
    "e2e4 c7c6 d2d4 d7d5",
    "d2d4 d7d5 c2c4 e7e6",
    "d2d4 g8f6 c2c4 g7g6",
    "c2c4 e7e5 b1c3 g8f6",
    "g1f3 d7d5 g2g3 g8f6",
    "e2e4 d7d5 e4d5 d8d5",
    "d2d4 g8f6 c2c4 e7e6",
    # 10 more (05/12): a longer match can start at opening 10 with --first-opening 10,
    # so two deterministic agents don't replay the same games
    "e2e4 e7e5 f1c4 g8f6",
    "e2e4 g7g6 d2d4 f8g7",
    "e2e4 d7d6 d2d4 g8f6",
    "d2d4 d7d5 g1f3 g8f6",
    "d2d4 f7f5 g2g3 g8f6",
    "c2c4 c7c5 b1c3 b8c6",
    "e2e4 c7c5 b1c3 b8c6",
    "d2d4 g8f6 g1f3 e7e6",
    "e2e4 e7e5 g1f3 g8f6",
    "c2c4 g8f6 g2g3 e7e6",
]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '../results')


"""
Player that uses one of our agents
"""
class AgentPlayer:

    def __init__(self, name: str, agent):
        self.name = name
        self.agent = agent

    def play(self, board: chess.Board, constraints: dict | None = None) -> chess.Move:
        # Hide the "info ..." lines and give the agent a copy, so it can't change the real board
        # constraints: the clock (wtime/btime/winc/binc in ms) with --clock, otherwise none (fixed time per move)
        with contextlib.redirect_stdout(io.StringIO()):
            return self.agent.calculate_move(board.copy(), constraints or {})

    def quit(self):
        pass


"""
Player that uses a UCI engine (e.g. Stockfish)
"""
class UCIPlayer:

    def __init__(self, name: str, path: str, options: dict, time_limit: float):
        self.name = name
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        if options:
            self.engine.configure(options)
        self.limit = chess.engine.Limit(time=time_limit)

    def play(self, board: chess.Board, constraints: dict | None = None) -> chess.Move:
        limit = self.limit
        if constraints:
            # Game clock (--clock): Stockfish divides its own time, like in a GUI
            limit = chess.engine.Limit(white_clock=constraints['wtime'] / 1000, black_clock=constraints['btime'] / 1000,
                                       white_inc=constraints['winc'] / 1000, black_inc=constraints['binc'] / 1000)
        return self.engine.play(board, limit).move

    def set_elo(self, elo: int):
        self.engine.configure({'UCI_LimitStrength': True, 'UCI_Elo': elo})
        self.name = f"Stockfish Elo {elo}"

    def quit(self):
        self.engine.quit()


# Utilities that can be measured with --utility (same search, only the evaluation changes)
UTILITIES = {
    'combined': CombinedUtility,
    'nn': NNUtility,
    'tuned': TunedUtility,
}


def create_utility(name: str, weights):
    # 'nn' with a weights file: another network (model selection); without: nn/value_weights.npz (v1)
    if name == 'nn' and weights:
        return NNUtility(weights)
    # 'tuned' with a weights file: another tuning method (Phase 6); without: nn/eval_weights.json
    if name == 'tuned' and weights:
        return TunedUtility(weights)
    return UTILITIES[name]()


# Think controllers (Phase 5): none = fixed time per move, rule = RuleController, fqi = trained weights of the engine
CONTROLLERS = ('none', 'rule', 'fqi')


def create_controller(name: str):
    # The controller decides after every depth "play now or deeper", None = always deeper until the deadline
    if name == 'rule':
        return RuleController()
    if name == 'fqi':
        return load_think_controller()
    return None


def player_name(name: str, weights, depth: int, policy=None, controller: str = 'none', agent_time: float | None = None) -> str:
    # The weights file name goes into the PGN, so we know later which network (or tuned evaluation) played
    if name in ('nn', 'tuned') and weights:
        name += ' ' + os.path.splitext(os.path.basename(weights))[0]
    # Same for the policy network (Phase 4)
    if policy:
        name += ' + ' + os.path.splitext(os.path.basename(policy))[0]
    # Same for the think controller (Phase 5)
    if controller != 'none':
        name += ' + ' + controller
    depth_label = f"d{depth}" if depth is not None else "iterative" # no depth cap (--auto-elo): time decides
    # The time per move goes into the name when the two sides get a different time (otherwise the names are equal)
    time_label = f" {agent_time:g}s" if agent_time is not None else ""
    return f"MinimaxAgent {name} {depth_label}{time_label}"


# Switches of Maarten's search parts (attributes of MinimaxAgent), for the Phase 8 ablation table
SEARCH_SWITCHES = ['tt', 'passed-bonus', 'pawn-push', 'random', 'lmr', 'null-move', 'policy-lmr', 'pvs']


def apply_switches(agent: MinimaxAgent, disabled: list[str]) -> MinimaxAgent:
    # Turn off the named search parts on one agent, the rest stays as in the engine
    if 'tt' in disabled:
        agent.use_tt = False
    if 'passed-bonus' in disabled:
        agent.use_passed_bonus = False
    if 'pawn-push' in disabled:
        agent.use_pawn_push_extension = False
    # Opening variation off = always the best root move (deterministic)
    if 'random' in disabled:
        agent.root_random_margin = 0.0
    # Selective search (17/12): late move reductions, null-move pruning, policy-guided reductions (E3), principal variation search
    if 'lmr' in disabled:
        agent.use_lmr = False
    if 'null-move' in disabled:
        agent.use_null_move = False
    if 'policy-lmr' in disabled:
        agent.use_policy_lmr = False
    if 'pvs' in disabled:
        agent.use_pvs = False
    return agent


def create_players(args):
    # With a clock the clock decides the time per move (no extra cap), otherwise --agent-time seconds per move
    agent_time = 1e9 if args.clock else args.agent_time
    vs_agent_time = 1e9 if args.clock else args.vs_agent_time
    # Show the time per move in the names only when the two sides think a different time
    show_time = not args.clock and args.vs_utility and args.vs_agent_time != args.agent_time
    name_a = player_name(args.utility, args.weights, args.depth, args.policy, args.controller,
                         agent_time if show_time else None)
    # Switched-off search parts go into the name, so the PGN shows which ablation played
    if args.disable:
        name_a += ' without ' + ' '.join(args.disable)
    player_a = AgentPlayer(name_a,
                           apply_switches(MinimaxAgent(create_utility(args.utility, args.weights), agent_time, depth=args.depth,
                                                       policy=NNPolicy(args.policy) if args.policy else None,
                                                       controller=create_controller(args.controller), max_factor=args.max_factor),
                                          args.disable))

    # Our agent against our agent with another utility (or another network, or with/without policy)
    if args.vs_utility:
        player_b = AgentPlayer(player_name(args.vs_utility, args.vs_weights, args.depth, args.vs_policy, args.vs_controller,
                                           vs_agent_time if show_time else None),
                               MinimaxAgent(create_utility(args.vs_utility, args.vs_weights), vs_agent_time, depth=args.depth,
                                            policy=NNPolicy(args.vs_policy) if args.vs_policy else None,
                                            controller=create_controller(args.vs_controller), max_factor=args.vs_max_factor))
        return player_a, player_b

    uci_engine_path = os.getenv('UCI_ENGINE_PATH')
    if not uci_engine_path:
        raise EnvironmentError('Environment variable UCI_ENGINE_PATH not defined')

    if args.sf_elo:
        options = {'UCI_LimitStrength': True, 'UCI_Elo': args.sf_elo}
        name = f"Stockfish Elo {args.sf_elo}"
    else:
        options = {'Skill Level': args.sf_skill}
        name = f"Stockfish skill {args.sf_skill}"
    player_b = UCIPlayer(name, uci_engine_path, options, args.sf_time)

    return player_a, player_b


def play_game(white, black, opening: str, max_plies: int, clock: tuple[float, float] | None = None,
              time_used: dict | None = None) -> chess.pgn.Game:
    board = chess.Board()
    for move in opening.split():
        board.push_uci(move)

    # Game clock (--clock): (base, increment) in seconds; remaining time per color
    remaining = {chess.WHITE: clock[0], chess.BLACK: clock[0]} if clock else None
    move_times = [] # seconds per played move (after the opening), stored in the PGN as %emt

    result = None
    while not board.is_game_over(claim_draw=True):
        # Adjudicate as draw when the game takes too long
        if board.ply() >= max_plies:
            result = '1/2-1/2'
            break

        player = white if board.turn == chess.WHITE else black
        constraints = None
        if clock:
            constraints = {'wtime': int(remaining[chess.WHITE] * 1000), 'btime': int(remaining[chess.BLACK] * 1000),
                           'winc': int(clock[1] * 1000), 'binc': int(clock[1] * 1000)}
        move_started = time.perf_counter()
        move = player.play(board, constraints)
        move_time = time.perf_counter() - move_started
        move_times.append(move_time)
        if time_used is not None:
            spent, moves = time_used.get(player, (0.0, 0))
            time_used[player] = (spent + move_time, moves + 1)

        # Out of time loses the game (with --clock)
        if clock:
            remaining[board.turn] -= move_time
            if remaining[board.turn] <= 0:
                print(f"{player.name} lost on time")
                result = '0-1' if board.turn == chess.WHITE else '1-0'
                break
            remaining[board.turn] += clock[1]

        # An illegal move loses the game
        if move is None or move not in board.legal_moves:
            print(f"Illegal move {move} by {player.name}")
            result = '0-1' if board.turn == chess.WHITE else '1-0'
            break

        board.push(move)

    if result is None:
        result = board.result(claim_draw=True)

    game = chess.pgn.Game.from_board(board)
    game.headers['White'] = white.name
    game.headers['Black'] = black.name
    game.headers['Result'] = result
    if clock:
        game.headers['TimeControl'] = f"{clock[0]:g}+{clock[1]:g}"
    # Time per move in the PGN (%emt), so we can see later where an agent thought longer (Phase 5)
    nodes = list(game.mainline())[len(opening.split()):]
    for node, move_time in zip(nodes, move_times):
        node.set_emt(move_time)
    return game


# Elo difference from a score between 0 and 1
def elo_difference(score: float) -> float:
    if score <= 0:
        return -math.inf
    if score >= 1:
        return math.inf
    return -400 * math.log10(1 / score - 1)


def play_match(args):
    player_a, player_b = create_players(args)
    wins = draws = losses = 0
    time_used = {} # player -> (seconds, moves), to check the average time per move

    os.makedirs(RESULTS_DIR, exist_ok=True)
    pgn_path = os.path.join(RESULTS_DIR, f"match_{datetime.now():%Y%m%d_%H%M}.pgn")

    try:
        for i in range(args.games):
            opening = OPENINGS[(args.first_opening + i // 2) % len(OPENINGS)]
            # Switch colors every game
            a_is_white = i % 2 == 0
            white, black = (player_a, player_b) if a_is_white else (player_b, player_a)

            game = play_game(white, black, opening, args.max_plies, args.clock, time_used)
            result = game.headers['Result']

            # Count the result from player A's point of view
            if result == '1/2-1/2':
                draws += 1
            elif (result == '1-0') == a_is_white:
                wins += 1
            else:
                losses += 1

            with open(pgn_path, 'a') as pgn_file:
                print(game, file=pgn_file, end='\n\n')

            print(f"Game {i + 1}/{args.games}: {white.name} - {black.name} {result}   "
                  f"(score {player_a.name}: +{wins} ={draws} -{losses})")
    finally:
        player_a.quit()
        player_b.quit()

    games = wins + draws + losses
    score = (wins + 0.5 * draws) / max(games, 1)
    print('-' * 50)
    print(f"{player_a.name} vs {player_b.name}: +{wins} ={draws} -{losses}  score {100 * score:.0f}%")
    print(f"Elo difference: {elo_difference(score):+.0f}  (only reliable with many games)")
    if args.clock:
        print(f"Clock {args.clock[0]:g}+{args.clock[1]:g} s")
    for label, player in (('A', player_a), ('B', player_b)):
        spent, moves = time_used.get(player, (0.0, 0))
        print(f"Average time per move {label} {player.name}: {spent / max(moves, 1):.3f} s ({moves} moves)")
    print(f"Games saved in {pgn_path}")


def play_calibration_batch(
    player_a: AgentPlayer,
    player_b: UCIPlayer,
    rating: int,
    game_count: int,
    first_game: int,
    total_games: int,
    max_plies: int,
    pgn_path: str,
) -> tuple[int, int, int]:
    player_b.set_elo(rating)
    wins = draws = losses = 0

    for game_number in range(first_game, first_game + game_count):
        opening = OPENINGS[(game_number // 2) % len(OPENINGS)]
        a_is_white = game_number % 2 == 0
        white, black = (player_a, player_b) if a_is_white else (player_b, player_a)
        game = play_game(white, black, opening, max_plies)
        result = game.headers['Result']

        if result == '1/2-1/2':
            draws += 1
        elif (result == '1-0') == a_is_white:
            wins += 1
        else:
            losses += 1

        game.headers['Event'] = 'Automatic Elo calibration'
        game.headers['Round'] = str(game_number + 1)
        with open(pgn_path, 'a') as pgn_file:
            print(game, file=pgn_file, end='\n\n')
        print(
            f"Game {game_number + 1}/{total_games}: "
            f"{white.name} - {black.name} {result}",
            flush=True,
        )

    return wins, draws, losses


def auto_calibrate_elo(args):
    search_mode = (
        f"depth {args.depth}"
        if args.depth is not None
        else f"time-limited iterative deepening ({args.agent_time:g}s/move)"
    )
    print(
        f"Starting automatic Elo calibration: up to {args.games} games "
        f"with {args.utility} utility, {search_mode}.",
        flush=True,
    )
    # Same agent as in a normal match, so --weights and --policy also work here (Phase 8: Elo of the final engine)
    player_a = AgentPlayer(
        player_name(args.utility, args.weights, args.depth, args.policy),
        MinimaxAgent(create_utility(args.utility, args.weights), args.agent_time, depth=args.depth,
                     policy=NNPolicy(args.policy) if args.policy else None),
    )
    player_b = None

    try:
        uci_engine_path = os.getenv('UCI_ENGINE_PATH')
        if not uci_engine_path:
            raise EnvironmentError('Environment variable UCI_ENGINE_PATH not defined')

        player_b = UCIPlayer("Stockfish", uci_engine_path, {}, args.sf_time)
        options = player_b.engine.options
        if 'UCI_LimitStrength' not in options or 'UCI_Elo' not in options:
            raise RuntimeError('Automatic calibration requires Stockfish UCI_Elo support')

        elo_option = options['UCI_Elo']
        if elo_option.min is None or elo_option.max is None:
            raise RuntimeError('Stockfish UCI_Elo option must provide minimum and maximum ratings')

        min_elo = int(elo_option.min)
        max_elo = int(elo_option.max)
        if min_elo >= max_elo:
            raise RuntimeError('Stockfish UCI_Elo option has an invalid rating range')

        target_elo = args.sf_elo if args.sf_elo is not None else 1500
        target_elo = min(max(target_elo, min_elo), max_elo)
        print(
            f"Stockfish Elo range: {min_elo}-{max_elo}; "
            f"starting at {target_elo}.",
            flush=True,
        )
        lower_elo = min_elo
        upper_elo = max_elo
        total_games = 0
        batch_number = 0
        batch_size = 20
        warmup_limit = args.games // 2
        pgn_path = os.path.join(
            RESULTS_DIR,
            f"auto_elo_{datetime.now():%Y%m%d_%H%M%S}.pgn",
        )
        os.makedirs(RESULTS_DIR, exist_ok=True)

        while total_games + batch_size <= warmup_limit:
            batch_number += 1
            wins, draws, losses = play_calibration_batch(
                player_a,
                player_b,
                target_elo,
                batch_size,
                total_games,
                args.games,
                args.max_plies,
                pgn_path,
            )
            total_games += batch_size
            score = (wins + 0.5 * draws) / batch_size
            print(
                f"Calibration batch {batch_number}: Stockfish {target_elo}, "
                f"+{wins} ={draws} -{losses}, score {100 * score:.0f}%"
            )

            if abs(score - 0.5) <= 0.05:
                break

            if score > 0.5:
                lower_elo = target_elo
            else:
                upper_elo = target_elo

            if upper_elo - lower_elo <= 100:
                target_elo = round((lower_elo + upper_elo) / 2)
                break
            if target_elo in (min_elo, max_elo):
                break

            target_elo = round((lower_elo + upper_elo) / 2)

        final_games = args.games - total_games
        wins, draws, losses = play_calibration_batch(
            player_a,
            player_b,
            target_elo,
            final_games,
            total_games,
            args.games,
            args.max_plies,
            pgn_path,
        )
        final_score = (wins + 0.5 * draws) / final_games
        smoothed_score = (wins + 0.5 * draws + 0.5) / (final_games + 1)
        rating_difference = elo_difference(smoothed_score)
        estimated_elo = target_elo + rating_difference
        score_error = math.sqrt(smoothed_score * (1 - smoothed_score) / final_games)
        elo_error = (
            1.96 * 400 * score_error
            / (math.log(10) * smoothed_score * (1 - smoothed_score))
        )

        print('-' * 50)
        print(
            f"Final batch vs Stockfish Elo {target_elo}: "
            f"+{wins} ={draws} -{losses}, score {100 * final_score:.1f}% "
            f"({final_games} games)"
        )
        print(
            f"Estimated rating: {estimated_elo:.0f} +/- {elo_error:.0f} Elo "
            f"(approx. 95% interval)"
        )
        if estimated_elo < min_elo or estimated_elo > max_elo:
            print(
                f"Note: estimate is outside Stockfish's configurable range "
                f"({min_elo}-{max_elo}); treat it as an approximate bound."
            )
        print(f"Total calibration games: {total_games + final_games}")
        print(f"Games saved in {pgn_path}")
    finally:
        player_a.quit()
        if player_b is not None:
            player_b.quit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=None,
                        help='games to play (default: 20; with --auto-elo: maximum, default 300)')
    parser.add_argument(
        '--depth',
        type=int,
        default=None,
        help='maximum search depth (default: 3 for regular matches; no cap with --auto-elo)',
    )
    parser.add_argument('--agent-time', type=float, default=5.0, help='seconds per move for our agent')
    parser.add_argument('--vs-agent-time', type=float, default=None, help='seconds per move for the --vs-utility agent (default: same as --agent-time)')
    parser.add_argument('--sf-skill', type=int, default=0, help='Stockfish Skill Level (0-20)')
    parser.add_argument('--sf-elo', type=int, default=None,
                        help='fixed Stockfish UCI_Elo; starting point with --auto-elo')
    parser.add_argument('--sf-time', type=float, default=0.1, help='seconds per move for Stockfish')
    parser.add_argument('--max-plies', type=int, default=300)
    parser.add_argument('--first-opening', type=int, default=0, help='index of the first opening (10 = the 10 openings a 20-game match does not use)')
    parser.add_argument('--utility', choices=UTILITIES, default=None,
                        help='utility (default: combined; with --auto-elo: nn)')
    parser.add_argument('--vs-utility', choices=UTILITIES, default=None, help='play against our agent with this utility instead of Stockfish')
    parser.add_argument('--weights', default=None, help='weights file for --utility nn (default nn/value_weights.npz, the active network) or --utility tuned (default nn/eval_weights.json)')
    parser.add_argument('--vs-weights', default=None, help='weights file for --vs-utility nn (default nn/value_weights.npz, the active network) or --vs-utility tuned (default nn/eval_weights.json)')
    parser.add_argument('--policy', default=None, help='policy weights file for our agent (default: handcrafted move order)')
    parser.add_argument('--vs-policy', default=None, help='policy weights file for the --vs-utility agent (default: handcrafted move order)')
    parser.add_argument('--clock', default=None,
                        help='game clock "base+increment" in seconds, e.g. 30+0.5 (default: fixed time per move)')
    parser.add_argument('--controller', choices=CONTROLLERS, default='none',
                        help='think controller of our agent: none = fixed time, rule, fqi = trained (Phase 5)')
    parser.add_argument('--vs-controller', choices=CONTROLLERS, default='none', help='same for the --vs-utility agent')
    parser.add_argument('--max-factor', type=float, default=None,
                        help='our agent may think up to this factor x its normal budget (default: 3 with a controller, 1 without)')
    parser.add_argument('--vs-max-factor', type=float, default=None, help='same for the --vs-utility agent')
    parser.add_argument('--disable', nargs='+', choices=SEARCH_SWITCHES, default=[],
                        help='switch off search parts of our agent for the ablation (tt, passed-bonus, pawn-push, random, lmr, null-move, policy-lmr, pvs)')
    parser.add_argument('--auto-elo', action='store_true',
                        help='adapt Stockfish Elo to estimate our rating (default: NN, 300 games)')
    args = parser.parse_args()

    if args.games is None:
        args.games = 300 if args.auto_elo else 20
    if args.vs_agent_time is None:
        args.vs_agent_time = args.agent_time
    # A controller can only think longer with a maximum above the budget: 3 = what the controller was trained with
    if args.max_factor is None:
        args.max_factor = 3.0 if args.controller != 'none' else 1.0
    if args.vs_max_factor is None:
        args.vs_max_factor = 3.0 if args.vs_controller != 'none' else 1.0
    if args.clock:
        try:
            base, increment = args.clock.split('+')
            args.clock = (float(base), float(increment))
        except ValueError:
            parser.error('--clock must look like 30+0.5')
        if args.auto_elo:
            parser.error('--clock cannot be combined with --auto-elo')
    if args.depth is None and not args.auto_elo and not args.clock:
        args.depth = 3
    if args.utility is None:
        args.utility = 'nn' if args.auto_elo else 'combined'
    if args.games <= 0:
        parser.error('--games must be positive')
    if args.depth is not None and args.depth < 1:
        parser.error('--depth must be positive')
    if args.auto_elo and (args.games < 40 or args.games % 2 != 0):
        parser.error('--auto-elo needs an even budget of at least 40 games')
    if args.auto_elo and args.games > 300:
        parser.error('--auto-elo is capped at 300 games')
    if args.auto_elo and args.vs_utility:
        parser.error('--auto-elo cannot be combined with --vs-utility')

    if args.auto_elo:
        auto_calibrate_elo(args)
    else:
        play_match(args)
