import os
import json
import math
import time
import zlib
import random
import argparse
import statistics

import chess

from fiveaichess.agents.think_controller import FEATURES, get_features, RuleController, ApproximateQController


"""
AI-assisted (Claude), test tooling, not part of the engine

Offline training and evaluation of the think controller (Phase 5), on the cached table of build_think_table.py

Every row of data/think_table.jsonl holds one iterative-deepening search of our engine (best move, score, nodes and
seconds per finished depth, up to a time cap of 4 s) and Stockfish's score of every distinct best move. So for every
stopping depth we know the time it costs and the loss of the move it plays. A controller is then simulated by a walk
through the table instead of a real search: thousands of episodes per second instead of one per second.

Simulation = calculate_move with a controller (minimax_agent.py):
  - after every finished depth the controller gets (board, iteration_results, elapsed, budget, maximum)
  - iteration_results is rebuilt from the row exactly as calculate_move makes it (white-positive score, Move objects)
  - elapsed = sum of the depth times so far (the small overhead between depths is not in the table)
  - a depth that doesn't finish before the maximum is aborted: we play the last finished depth after the maximum
  - fixed time per move = no controller with maximum = budget (the engine before Phase 5)

Loss of a move = expected-score loss vs Stockfish depth 14: sigmoid(best / 400) - sigmoid(move / 400), same scale as
our value labels (losing 3 pawns when you're +10 doesn't matter). ACPL (capped at 1000 per move) is reported because
it's the usual number. "best" is the best of Stockfish's root score and its scores of our moves (sometimes the score
of one move with root_moves=[move] is higher than the root search, e.g. a mate it found only there).

Methods, all at the same budget (default 1 s) and maximum (default 3 x budget):
  - fixed:  fixed time per move, also as a curve over several budgets (the trade-off without a controller)
  - oracle: knows every loss, stops at the depth with the lowest loss (ceiling, no controller can know this)
  - rule:   RuleController (5b), stable_factor tuned by bisection so the average time per move = budget
  - q:      ApproximateQController (5c), trained with Q-learning episodes through the table (Lab 3 update,
            epsilon-greedy), lambda (price of time) tuned by bisection so the average time per move = budget
  - fqi:    the same linear Q-function fitted in batch with least squares (fitted Q-iteration, see train_fqi),
            because the step-by-step updates are noisy on this data
Fair comparison: every method uses the same average time, only the spreading over the positions differs.

Reward (L6, L9): deeper = -lambda * seconds of the next depth / budget, stop = -loss of the played move,
an aborted depth = -lambda * (maximum - elapsed) / budget - loss of the last finished depth.

Evaluation: k-fold cross-validation by game (L4): rule, q and fqi are tuned and trained on k - 1 folds and tested on the
held-out fold, so every position is tested once by a controller that never saw its game. The differences between
methods are small vs the noise per position, so we report the paired difference with fixed time and its standard error.

Output: results printed (copy them to results.md), results/think_training.json (all numbers),
        results/think_training.png (loss vs average time per method), nn/think_weights_q.json and
        nn/think_weights_fqi.json (trained on all positions, for the engine: ApproximateQController(weights=...))

Usage: python -m scripts.train_think
       python -m scripts.train_think --budget 1 --max-factor 3 --folds 5
       python -m scripts.train_think --quick   (small test: 2 folds, few epochs, no curves)
Pure Python on one core, a few minutes on the full table. Run when no other job uses the CPU (not timing-sensitive,
the times come from the table, but it slows a running job down).
"""

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '../results')
NN_DIR = os.path.join(os.path.dirname(__file__), '../nn')

MAX_TABLE_DEPTH = 30 # One K+Q vs K row has 12 711 depths (every move is an immediate draw), we keep the first 30
CP_CAP = 1000 # ACPL: one blunder counts as 10 pawns at most (otherwise a missed mate of 10 000 dominates the mean)


def expected_score(cp: float) -> float:
    # Win chance from centipawns, same sigmoid as our value labels (cp / 400), mate = +-10 000 -> ~0 or ~1
    return 1.0 / (1.0 + math.exp(-cp / 400.0))


def game_fold(game: str, folds: int) -> int:
    # Deterministic fold by game (all positions of a game in the same fold, so no game is in training and test)
    return zlib.crc32(game.encode()) % folds


def load_factors(speeds: list[float], window: int = 51) -> tuple[list[float], float]:
    """
    How fast the laptop was when each row was made, relative to its normal speed (1.0 = normal, 0.5 = half speed).

    speeds: nodes per second of every row, in file order (= the order in which they were made)
    The positions were shuffled before the run, so a slow stretch of rows means the laptop was busy (other programs),
    not harder positions. Rolling median over `window` rows (robust against single slow positions), normal speed =
    75th percentile of those medians (most of the run is on an idle laptop, a busy hour doesn't move it).
    Returns: (factor per row, normal speed in nodes/s)
    """
    half = window // 2
    rolling = [statistics.median(speeds[max(0, i - half):i + half + 1]) for i in range(len(speeds))]
    normal = statistics.quantiles(rolling, n=4)[2]
    return [speed / normal for speed in rolling], normal


def load_table(path: str, min_speed: float = 0.85, verbose: bool = True) -> list[dict]:
    """
    Reads the table and rebuilds per row what calculate_move would give the controller.

    min_speed: rows made while the laptop ran slower than min_speed x its normal speed are left out (their times are
               too long, the controller learns from those times). The moves and Stockfish scores of those rows are
               fine (a finished depth gives the same move at any speed), only the clock is wrong. 0 = keep all rows.

    Returns: list of dicts with
        fen, game, split, board
        results: iteration_results like calculate_move makes them: (depth, Move, white-positive score, nodes, seconds)
        elapsed: seconds since the start of the move when each depth finished (cumulative)
        loss:    expected-score loss of the best move of each depth
        cp_loss: centipawn loss of the best move of each depth (capped at CP_CAP)
    """
    with open(path) as table_file:
        raw_rows = [json.loads(line) for line in table_file if line.strip()]

    # Laptop load when each row was made: nodes / seconds of its finished depths
    speeds = [sum(d[3] for d in row['depths'][:MAX_TABLE_DEPTH]) / max(sum(d[4] for d in row['depths'][:MAX_TABLE_DEPTH]), 1e-9)
              for row in raw_rows]
    factors, normal = load_factors(speeds)

    rows = []
    for row, factor in zip(raw_rows, factors):
        # Made on a busy laptop -> the times are too long, leave it out
        if factor < min_speed:
            continue
        board = chess.Board(row['fen'])

        # The table stores scores from the side to move's view, calculate_move gives them white-positive
        sign = 1 if board.turn == chess.WHITE else -1
        depths = row['depths'][:MAX_TABLE_DEPTH]
        results = [(depth, chess.Move.from_uci(move), sign * score, nodes, seconds)
                   for depth, move, score, nodes, seconds in depths]

        # Cumulative time = what elapsed would be after each depth
        elapsed = []
        total = 0.0
        for depth_result in results:
            total += depth_result[4]
            elapsed.append(total)

        # Best = the highest Stockfish score we have for this position (root search or one of our moves)
        sf_moves = row['sf']['moves']
        best = max([row['sf']['best']] + list(sf_moves.values()))
        loss = [max(expected_score(best) - expected_score(sf_moves[move]), 0.0) for _, move, _, _, _ in depths]
        cp_loss = [min(max(best - sf_moves[move], 0), CP_CAP) for _, move, _, _, _ in depths]

        rows.append({'fen': row['fen'], 'game': row['game'], 'split': row['split'], 'board': board,
                     'results': results, 'elapsed': elapsed, 'loss': loss, 'cp_loss': cp_loss,
                     'total_time': row['total_time'], 'speed': factor})

    if verbose:
        busy = len(raw_rows) - len(rows)
        print(f"{len(raw_rows)} rows in {path}, {busy} left out (made while the laptop ran below {min_speed:g} x its "
              f"normal speed of {normal:,.0f} nodes/s)", flush=True)
    return rows


def play(row: dict, controller, budget: float, maximum: float) -> tuple[int, float]:
    """
    Simulates calculate_move on one row: which depth gets played and how long it took.

    controller: a ThinkController (its should_continue is called after every finished depth) or None (fixed time)
    Returns: (index in row['results'] of the played depth, seconds used)
    """
    results = row['results']
    elapsed = row['elapsed']
    played = 0
    for i in range(len(results)):
        # This depth didn't finish before the maximum -> aborted, the last finished depth is played at the maximum
        if elapsed[i] > maximum:
            return played, maximum
        played = i
        # The controller decides after every finished depth (None = always deeper until the deadline)
        if controller is not None and not controller.should_continue(row['board'], results[:i + 1], elapsed[i], budget, maximum):
            return played, elapsed[i]

    # End of the table: the next depth didn't finish before the time cap (>= maximum) -> aborted at the maximum
    return played, maximum


def evaluate(rows: list[dict], choices: list[tuple[int, float]]) -> dict:
    # Mean loss, ACPL, time and depth of the played moves (one choice per row, same order)
    n = len(rows)
    return {'positions': n,
            'loss': sum(row['loss'][i] for row, (i, _) in zip(rows, choices)) / n,
            'acpl': sum(row['cp_loss'][i] for row, (i, _) in zip(rows, choices)) / n,
            'time': sum(seconds for _, seconds in choices) / n,
            'depth': sum(row['results'][i][0] for row, (i, _) in zip(rows, choices)) / n}


def paired_difference(rows: list[dict], choices: list[tuple[int, float]], reference: list[tuple[int, float]]) -> dict:
    # Per position loss(method) - loss(reference), mean and standard error (same positions, so the noise mostly cancels)
    differences = [row['loss'][i] - row['loss'][j] for row, (i, _), (j, _) in zip(rows, choices, reference)]
    n = len(differences)
    mean = sum(differences) / n
    variance = sum((d - mean) ** 2 for d in differences) / (n - 1)
    return {'mean': mean, 'se': math.sqrt(variance / n),
            'better': sum(d < 0 for d in differences) / n, 'worse': sum(d > 0 for d in differences) / n}


def oracle_choice(row: dict, maximum: float) -> tuple[int, float]:
    # Knows every loss: the depth with the lowest loss that finishes before the maximum (ties: the fastest one)
    candidates = [i for i in range(len(row['results'])) if row['elapsed'][i] <= maximum] or [0]
    best = min(candidates, key=lambda i: (row['loss'][i], row['elapsed'][i]))
    return best, row['elapsed'][best]


def bisect_knob(average_time, target: float, low: float, high: float, steps: int, increasing: bool, log_scale: bool = False) -> float:
    """
    Finds the knob value where average_time(knob) = target (the fair-comparison rule: same average time).

    average_time: function knob -> average seconds per move
    increasing:   True if more knob = more time (stable_factor), False if more knob = less time (lambda)
    log_scale:    bisect on log10(knob), for knobs that span several orders of magnitude (lambda)
    Returns: the knob value after `steps` halvings
    """
    # Bisection on the log scale for lambda (1e-4 and 1e-1 are both plausible)
    if log_scale:
        low, high = math.log10(low), math.log10(high)
    for _ in range(steps):
        middle = (low + high) / 2
        knob = 10 ** middle if log_scale else middle
        too_much_time = average_time(knob) > target
        # Move the side of the interval that is on the wrong side of the target
        if too_much_time == increasing:
            high = middle
        else:
            low = middle
    middle = (low + high) / 2
    return 10 ** middle if log_scale else middle


# ---------------------------------------------------------------- Q-learning (5c)

def cache_features(rows: list[dict], budget: float, maximum: float) -> list[list[dict]]:
    # Features (get_features) of every finished depth that ends before the maximum, computed once (training visits them many times)
    cache = []
    for row in rows:
        row_features = []
        for i in range(len(row['results'])):
            if row['elapsed'][i] > maximum:
                break
            row_features.append(get_features(row['board'], row['results'][:i + 1], row['elapsed'][i], budget, maximum))
        cache.append(row_features)
    return cache


def greedy_play(row: dict, row_features: list[dict], controller: ApproximateQController, maximum: float) -> tuple[int, float]:
    # Same as play(row, controller, ...) but with the cached features (faster, checked equal in check_cache)
    played = 0
    for i in range(len(row['results'])):
        if i >= len(row_features): # This depth didn't finish before the maximum -> aborted
            return played, maximum
        played = i
        if row['results'][i][0] >= controller.min_depth:
            features = row_features[i]
            if not controller.getQValue(features, 'deeper') > controller.getQValue(features, 'stop'):
                return played, row['elapsed'][i]
    return played, maximum


def check_cache(rows: list[dict], cache: list[list[dict]], controller: ApproximateQController, budget: float, maximum: float):
    # The fast path must play exactly like the engine path (should_continue), otherwise the training learns something else
    for row, row_features in zip(rows, cache):
        assert greedy_play(row, row_features, controller, maximum) == play(row, controller, budget, maximum), row['fen']


def train_episode(row: dict, row_features: list[dict], controller: ApproximateQController, budget: float,
                  maximum: float, price: float, alpha: float, epsilon: float, rng: random.Random):
    """
    One episode through the table with epsilon-greedy exploration, one Q-learning update per step (Lab 3).

    The first decision is after controller.min_depth (before that the engine always goes deeper, nothing to learn).
    price = lambda, the cost of one budget of time in expected score.
    """
    i = controller.min_depth - 1
    # Even min_depth doesn't finish before the maximum: no decision in this position
    if i >= len(row_features):
        return

    while True:
        features = row_features[i]

        # Epsilon-greedy (Lab 3): sometimes a random action, otherwise the best one by the current Q-values
        if rng.random() < epsilon:
            action = rng.choice(ApproximateQController.ACTIONS)
        elif controller.getQValue(features, 'deeper') > controller.getQValue(features, 'stop'):
            action = 'deeper'
        else:
            action = 'stop'

        # Stop: the episode ends with the loss of the move of this depth
        if action == 'stop':
            controller.update(features, 'stop', None, -row['loss'][i], alpha)
            return

        # Deeper and the next depth finishes before the maximum: pay its time, continue from the next state
        if i + 1 < len(row_features):
            reward = -price * row['results'][i + 1][4] / budget
            controller.update(features, 'deeper', row_features[i + 1], reward, alpha)
            i += 1
            continue

        # Deeper but the next depth is aborted at the maximum: pay the time until the maximum and the loss of this depth
        reward = -price * (maximum - row['elapsed'][i]) / budget - row['loss'][i]
        controller.update(features, 'deeper', None, reward, alpha)
        return


def train_q(rows: list[dict], cache: list[list[dict]], budget: float, maximum: float, price: float,
            epochs: int, alpha: float, epsilon: float, seed: int) -> ApproximateQController:
    # Q-learning from all weights 0, every epoch all positions once in a new random order (fixed seed, reproducible)
    controller = ApproximateQController()
    rng = random.Random(seed)
    order = list(range(len(rows)))
    for epoch in range(epochs):
        rng.shuffle(order)
        # Less exploration and smaller steps in later epochs, so the weights settle (GLIE-like schedule)
        epoch_alpha = alpha / (1 + epoch)
        epoch_epsilon = epsilon / (1 + epoch)
        for index in order:
            train_episode(rows[index], cache[index], controller, budget, maximum, price, epoch_alpha, epoch_epsilon, rng)
    return controller


def train_fqi(rows: list[dict], cache: list[list[dict]], budget: float, maximum: float, price: float,
              iterations: int = 20, ridge: float = 1e-3) -> ApproximateQController:
    """
    Fitted Q-iteration: the same linear Q-function as ApproximateQController, fitted in batch with least squares.

    Why next to the Lab 3 update: the table knows the outcome of BOTH actions in every state (deterministic), so no
    exploration is needed and all states can be fitted at once. The losses are noisy per position (std ~0.05) while
    the difference between stop and deeper is small (~0.002), so the step-by-step updates keep jumping around and the
    average time is not smooth in lambda. Least squares averages over all states at once (no learning rate).

        Q(s, stop)   target = -loss of the move of this depth                          (fixed, fitted once)
        Q(s, deeper) target = -lambda * time of the next depth / budget + max_a Q(s', a)
                              or, when the next depth is aborted, -lambda * (maximum - elapsed) / budget - loss
        repeat the deeper fit `iterations` times (an episode has at most ~10 decisions, 20 is plenty)
    ridge: small penalty so the solve also works when a feature is always 0 in the data (e.g. in_check in a small set)
    """
    import numpy as np

    # One row per decision state: features, the stop target and what deeper leads to
    features = []
    stop_targets = []
    deeper_rewards = []
    next_states = [] # Index of s' in features, -1 when deeper ends the episode (aborted)
    for row, row_features in zip(rows, cache):
        for i in range(ApproximateQController().min_depth - 1, len(row_features)):
            features.append([row_features[i][name] for name in FEATURES])
            stop_targets.append(-row['loss'][i])
            if i + 1 < len(row_features):
                deeper_rewards.append(-price * row['results'][i + 1][4] / budget)
                next_states.append(len(features)) # The next state s' is the next row we append (same position, one depth deeper)
            else:
                deeper_rewards.append(-price * (maximum - row['elapsed'][i]) / budget - row['loss'][i])
                next_states.append(-1)

    features = np.array(features)
    stop_targets = np.array(stop_targets)
    deeper_rewards = np.array(deeper_rewards)
    next_states = np.array(next_states)
    has_next = next_states >= 0

    # Normal equations (X^T X + ridge I) w = X^T y, the same matrix for both actions
    gram = features.T @ features + ridge * np.eye(len(FEATURES))
    stop_weights = np.linalg.solve(gram, features.T @ stop_targets)
    deeper_weights = np.zeros(len(FEATURES))
    for _ in range(iterations):
        # Value of the next state = the best action there, with the current weights
        next_values = np.maximum(features @ stop_weights, features @ deeper_weights)
        targets = deeper_rewards + np.where(has_next, next_values[np.where(has_next, next_states, 0)], 0.0)
        deeper_weights = np.linalg.solve(gram, features.T @ targets)

    # Same format as the Lab 3 controller, so the engine plays it with ApproximateQController(weights=...)
    weights = {'stop': {name: float(w) for name, w in zip(FEATURES, stop_weights)},
               'deeper': {name: float(w) for name, w in zip(FEATURES, deeper_weights)}}
    return ApproximateQController(weights=weights)


def tune_and_train(train, rows, cache, budget, maximum, args) -> tuple[ApproximateQController, float]:
    # Lambda so that the greedy controller uses on average the budget on these (training) positions, then train with it
    # Argument train: function price -> trained controller (Lab 3 Q-learning or fitted Q-iteration)
    def average_time(price):
        controller = train(price)
        return sum(greedy_play(row, row_features, controller, maximum)[1] for row, row_features in zip(rows, cache)) / len(rows)

    price = bisect_knob(average_time, budget, args.lambda_low, args.lambda_high, args.bisect_steps, increasing=False, log_scale=True)
    return train(price), price


def q_trainers(rows, cache, budget, maximum, args, seed) -> dict:
    # The two ways to learn the same linear Q-function, as functions price -> controller
    return {'q': lambda price: train_q(rows, cache, budget, maximum, price, args.epochs, args.alpha, args.epsilon, seed),
            'fqi': lambda price: train_fqi(rows, cache, budget, maximum, price)}


def tune_rule(rows, budget, maximum, steps) -> float:
    # The stable_factor so that RuleController uses on average the budget on these positions (0 = stop stable searches at once)
    def average_time(stable_factor):
        controller = RuleController(stable_factor=stable_factor)
        return sum(play(row, controller, budget, maximum)[1] for row in rows) / len(rows)

    return bisect_knob(average_time, budget, 0.0, maximum / budget, steps, increasing=True)


# ---------------------------------------------------------------- main

def print_method(name: str, result: dict, difference: dict | None = None):
    line = (f"{name:<22} loss {result['loss']:.4f}  ACPL {result['acpl']:6.1f}  time {result['time']:.3f} s  "
            f"depth {result['depth']:.2f}")
    if difference is not None:
        line += (f"  | vs fixed {difference['mean']:+.4f} +- {difference['se']:.4f} (SE), "
                 f"better {difference['better']:.1%} / worse {difference['worse']:.1%}")
    print(line, flush=True)


def main(args):
    started = time.perf_counter()
    budget = args.budget
    maximum = args.max_factor * budget

    rows = load_table(args.table, args.min_speed)
    cap = min(row['total_time'] for row in rows)
    # Above the cap the table doesn't know whether a depth would have finished
    if maximum > cap or max(args.fixed_budgets) > cap:
        raise ValueError(f"maximum {maximum:g} s or a fixed budget is above the time cap of the table ({cap:.2f} s)")
    folds = [game_fold(row['game'], args.folds) for row in rows]
    print(f"{len(rows)} positions from {len(set(row['game'] for row in rows))} games in {args.table}, "
          f"budget {budget:g} s, maximum {maximum:g} s, {args.folds} folds by game", flush=True)
    summary = {'positions': len(rows), 'budget': budget, 'maximum': maximum, 'folds': args.folds}

    # Fixed time: the reference at the budget and the curve over other budgets
    fixed = [play(row, None, budget, budget) for row in rows]
    summary['fixed'] = evaluate(rows, fixed)
    summary['fixed_curve'] = {}
    for fixed_budget in args.fixed_budgets:
        summary['fixed_curve'][fixed_budget] = evaluate(rows, [play(row, None, fixed_budget, fixed_budget) for row in rows])

    # Oracle: ceiling, may think up to the maximum
    oracle = [oracle_choice(row, maximum) for row in rows]
    summary['oracle'] = evaluate(rows, oracle)
    summary['oracle']['vs_fixed'] = paired_difference(rows, oracle, fixed)

    # Cross-validation: rule, q and fqi tuned / trained on k - 1 folds, tested on the held-out fold
    rule = [None] * len(rows)
    learned = {'q': [None] * len(rows), 'fqi': [None] * len(rows)}
    summary['per_fold'] = []
    for fold in range(args.folds):
        train_index = [i for i in range(len(rows)) if folds[i] != fold]
        test_index = [i for i in range(len(rows)) if folds[i] == fold]
        train_rows = [rows[i] for i in train_index]
        test_rows = [rows[i] for i in test_index]

        stable_factor = tune_rule(train_rows, budget, maximum, args.bisect_steps)
        rule_controller = RuleController(stable_factor=stable_factor)
        for i in test_index:
            rule[i] = play(rows[i], rule_controller, budget, maximum)

        train_cache = cache_features(train_rows, budget, maximum)
        test_cache = cache_features(test_rows, budget, maximum)
        fold_result = {'fold': fold, 'positions': len(test_index), 'stable_factor': stable_factor}
        for method, train in q_trainers(train_rows, train_cache, budget, maximum, args, args.seed + fold).items():
            controller, price = tune_and_train(train, train_rows, train_cache, budget, maximum, args)
            # Check once per fold that the fast path plays like the engine path (should_continue)
            check_cache(test_rows[:200], test_cache[:200], controller, budget, maximum)
            for i, row_features in zip(test_index, test_cache):
                learned[method][i] = greedy_play(rows[i], row_features, controller, maximum)
            fold_result[method] = {'lambda': price, 'weights': controller.getWeights()}

        summary['per_fold'].append(fold_result)
        print(f"fold {fold}: {len(test_index)} test positions, rule stable_factor {stable_factor:.3f}, "
              f"q lambda {fold_result['q']['lambda']:.5f}, fqi lambda {fold_result['fqi']['lambda']:.5f}  "
              f"({(time.perf_counter() - started) / 60:.1f} min)", flush=True)

    summary['rule'] = evaluate(rows, rule)
    summary['rule']['vs_fixed'] = paired_difference(rows, rule, fixed)
    for method, choices in learned.items():
        summary[method] = evaluate(rows, choices)
        summary[method]['vs_fixed'] = paired_difference(rows, choices, fixed)
        summary[method]['vs_rule'] = paired_difference(rows, choices, rule)

    # Trade-off curves for the figure: q and fqi at several lambdas (cross-validated), rule at several stable_factors
    summary['q_curve'] = []
    summary['fqi_curve'] = []
    summary['rule_curve'] = []
    if not args.quick:
        # Features per fold computed once, all lambdas reuse them
        fold_data = []
        for fold in range(args.folds):
            train_rows = [rows[i] for i in range(len(rows)) if folds[i] != fold]
            test_index = [i for i in range(len(rows)) if folds[i] == fold]
            fold_data.append((train_rows, cache_features(train_rows, budget, maximum), test_index,
                              cache_features([rows[i] for i in test_index], budget, maximum)))
        for price in args.lambda_curve:
            choices = {'q': [None] * len(rows), 'fqi': [None] * len(rows)}
            for fold, (train_rows, train_cache, test_index, test_cache) in enumerate(fold_data):
                for method, train in q_trainers(train_rows, train_cache, budget, maximum, args, args.seed + fold).items():
                    controller = train(price)
                    for i, row_features in zip(test_index, test_cache):
                        choices[method][i] = greedy_play(rows[i], row_features, controller, maximum)
            for method in ('q', 'fqi'):
                summary[f'{method}_curve'].append({'lambda': price, **evaluate(rows, choices[method])})
        # The rule has no training, only its knob: the curve can use all positions directly
        for stable_factor in args.stable_curve:
            controller = RuleController(stable_factor=stable_factor)
            summary['rule_curve'].append({'stable_factor': stable_factor,
                                          **evaluate(rows, [play(row, controller, budget, maximum) for row in rows])})

    # Final controllers for the engine: trained on all positions (lambda tuned on all of them)
    all_cache = cache_features(rows, budget, maximum)
    summary['final'] = {}
    for method, train in q_trainers(rows, all_cache, budget, maximum, args, args.seed).items():
        controller, price = tune_and_train(train, rows, all_cache, budget, maximum, args)
        summary['final'][method] = {'lambda': price, 'weights': controller.getWeights(),
                                    **evaluate(rows, [greedy_play(row, row_features, controller, maximum)
                                                      for row, row_features in zip(rows, all_cache)])}

    # ---------------------------------------------------------------- report
    print('-' * 100)
    print(f"All {len(rows)} positions, rule, q and fqi cross-validated by game ({args.folds} folds), "
          f"budget {budget:g} s, maximum {maximum:g} s")
    for fixed_budget, result in summary['fixed_curve'].items():
        print_method(f"fixed {fixed_budget:g} s", result)
    print_method(f"oracle (max {maximum:g} s)", summary['oracle'], summary['oracle']['vs_fixed'])
    print_method('rule (5b)', summary['rule'], summary['rule']['vs_fixed'])
    print_method('q (5c, Lab 3 update)', summary['q'], summary['q']['vs_fixed'])
    print_method('fqi (5c, batch)', summary['fqi'], summary['fqi']['vs_fixed'])
    for method in ('q', 'fqi'):
        difference = summary[method]['vs_rule']
        print(f"{method} vs rule: {difference['mean']:+.4f} +- {difference['se']:.4f} (SE)")
    for method in ('q', 'fqi'):
        for point in summary[f'{method}_curve']:
            print_method(f"{method} lambda {point['lambda']:g}", point)
    for point in summary['rule_curve']:
        print_method(f"rule factor {point['stable_factor']:g}", point)

    # Learned weights of the final controllers: the difference deeper - stop is what decides (> 0 pushes to deeper)
    for method, final in summary['final'].items():
        print(f"Final {method} (all positions): lambda {final['lambda']:.5f}, average time {final['time']:.3f} s "
              f"(in-sample loss {final['loss']:.4f})")
        print(f"{'feature':<20}{'stop':>10}{'deeper':>10}{'deeper - stop':>15}")
        for name in FEATURES:
            stop_weight = final['weights']['stop'][name]
            deeper_weight = final['weights']['deeper'][name]
            print(f"{name:<20}{stop_weight:>10.4f}{deeper_weight:>10.4f}{deeper_weight - stop_weight:>15.4f}")

    # ---------------------------------------------------------------- files
    tag = '_quick' if args.quick else ''
    with open(os.path.join(RESULTS_DIR, f'think_training{tag}.json'), 'w') as summary_file:
        json.dump(summary, summary_file, indent=1)
    if not args.quick:
        # One weights file per method, the engine loads one of them into ApproximateQController(weights=...)
        for method, final in summary['final'].items():
            with open(os.path.join(NN_DIR, f'think_weights_{method}.json'), 'w') as weights_file:
                json.dump({'method': method, 'budget': budget, 'max_factor': args.max_factor, 'lambda': final['lambda'],
                           'min_depth': 3, 'features': FEATURES, 'weights': final['weights'],
                           'table_positions': len(rows)}, weights_file, indent=1)
        plot(summary, os.path.join(RESULTS_DIR, 'think_training.png'))
    print(f"Done in {(time.perf_counter() - started) / 60:.1f} min")


def plot(summary: dict, path: str):
    # Main figure of Phase 5: loss vs average time per method (lower left = better)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    fixed_points = sorted((r['time'], r['loss']) for r in summary['fixed_curve'].values())
    axis.plot([t for t, _ in fixed_points], [l for _, l in fixed_points], 'o-', color='0.4', label='fixed time per move')
    if summary['rule_curve']:
        points = sorted((r['time'], r['loss']) for r in summary['rule_curve'])
        axis.plot([t for t, _ in points], [l for _, l in points], 's--', color='tab:orange', alpha=0.6, label='rule (stable_factor varied)')
    if summary['q_curve']:
        points = sorted((r['time'], r['loss']) for r in summary['q_curve'])
        axis.plot([t for t, _ in points], [l for _, l in points], '^--', color='tab:blue', alpha=0.6, label='Q-learning, Lab 3 update (lambda varied)')
    if summary['fqi_curve']:
        points = sorted((r['time'], r['loss']) for r in summary['fqi_curve'])
        axis.plot([t for t, _ in points], [l for _, l in points], 'v--', color='tab:purple', alpha=0.6, label='fitted Q-iteration (lambda varied)')
    axis.plot(summary['rule']['time'], summary['rule']['loss'], 's', color='tab:orange', markersize=10, label='rule, tuned to the budget')
    axis.plot(summary['q']['time'], summary['q']['loss'], '^', color='tab:blue', markersize=10, label='Q-learning, tuned to the budget')
    axis.plot(summary['fqi']['time'], summary['fqi']['loss'], 'v', color='tab:purple', markersize=10, label='fitted Q-iteration, tuned to the budget')
    # The oracle is far below everything else (0.01 vs 0.02): as a note, otherwise the differences we care about are squashed
    oracle = summary['oracle']
    axis.text(0.02, 0.03, f"oracle (knows the losses, ceiling): loss {oracle['loss']:.4f} at {oracle['time']:.2f} s",
              transform=axis.transAxes, fontsize=8, color='tab:green')
    axis.set_xscale('log')
    ticks = sorted(float(budget) for budget in summary['fixed_curve']) # Keys are strings after a JSON round trip
    axis.set_xticks(ticks)
    axis.set_xticklabels([f'{tick:g}' for tick in ticks])
    axis.minorticks_off()
    axis.set_xlabel('average time per move (s)')
    axis.set_ylabel('expected-score loss vs Stockfish (lower = better)')
    axis.set_title(f"Think controller, {summary['positions']} positions (cross-validated by game)")
    axis.grid(True, which='both', alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--table', default=os.path.join(DATA_DIR, 'think_table.jsonl'))
    parser.add_argument('--min-speed', type=float, default=0.85, help='leave out rows made on a busy laptop (0 = keep all)')
    parser.add_argument('--budget', type=float, default=1.0, help='normal time per move in seconds')
    parser.add_argument('--max-factor', type=float, default=3.0, help='maximum = max_factor x budget')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=60, help='Q-learning: passes over the training positions')
    parser.add_argument('--alpha', type=float, default=0.01, help='Q-learning: learning rate of the first epoch (0.05 jumps around)')
    parser.add_argument('--epsilon', type=float, default=0.3, help='Q-learning: exploration of the first epoch')
    parser.add_argument('--lambda-low', type=float, default=1e-5)
    parser.add_argument('--lambda-high', type=float, default=1.0)
    parser.add_argument('--bisect-steps', type=int, default=10)
    parser.add_argument('--fixed-budgets', type=float, nargs='+', default=[0.25, 0.5, 1.0, 2.0, 4.0])
    parser.add_argument('--lambda-curve', type=float, nargs='+', default=[0.0, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.01])
    parser.add_argument('--stable-curve', type=float, nargs='+', default=[0.0, 0.3, 0.6, 1.0, 1.5, 2.0])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--quick', action='store_true', help='small test: 2 folds, 10 epochs, 6 bisection steps, no curves')
    arguments = parser.parse_args()
    if arguments.quick:
        arguments.folds, arguments.epochs, arguments.bisect_steps = 2, 10, 6
    main(arguments)
