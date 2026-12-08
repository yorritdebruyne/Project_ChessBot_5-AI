import os
import json
import time
import argparse

import numpy as np
import torch

from fiveaichess.agents.think_controller import FEATURES, get_features, ThinkController, ApproximateQController
from scripts.train_think import (DATA_DIR, RESULTS_DIR, load_table, play, evaluate, paired_difference, game_fold,
                                 bisect_knob, cache_features, greedy_play, train_fqi, print_method)


"""
AI-assisted (Claude), test tooling, not part of the engine

Phase 5 optional: a small Q-network instead of the linear Q-function, trained with fitted Q-iteration on the same
cached table (data/think_table.jsonl) and compared with the linear fitted Q-iteration of train_think.py.

Why: the linear Q(s, a) = sum_k w_k * f_k(s) can only add up the features. A network (13 features -> hidden -> 2
outputs, one per action) can also learn combinations, e.g. "a score drop only matters when the next depth still
fits". This links Lab 2 (networks) with Lab 3 (Q-learning). The table already holds the outcome of both actions in
every state, so no new searches or Stockfish runs are needed.

Same setup as train_think.py so the numbers are comparable:
  - same rows (busy-laptop rows left out, max 30 depths), same budget (1 s) and maximum (3 s)
  - same 5 folds by game, lambda tuned by bisection on the training folds so the average time per move = budget
  - same targets as train_fqi:
        Q(s, stop)   target = -loss of the move of this depth
        Q(s, deeper) target = -lambda * time of the next depth / budget + max_a Q(s', a)
                              or, when the next depth is aborted, -lambda * (maximum - elapsed) / budget - loss
  - paired difference per position vs fixed time and vs the linear fitted Q-iteration (trained here again per fold)

Fitted Q-iteration with a network ("neural fitted Q-iteration"): every iteration computes the deeper targets with
the current network, then trains the network a fixed number of full-batch Adam steps on both outputs (warm start,
the network keeps its weights between iterations). Targets are multiplied by TARGET_SCALE so the losses are ~1
instead of ~0.0004 (same minimum, easier numbers for Adam and the printout).

Output: results printed (copy them to results.md), results/think_net.json (all numbers)
        The engine keeps the linear controller (nn/think_weights_fqi.json), this is a comparison for the report.

Usage: python -m scripts.train_think_net
       python -m scripts.train_think_net --hidden 16 64   (several network sizes in one run)
       python -m scripts.train_think_net --quick           (small test: 2 folds, few steps)
A few minutes on the laptop (CPU). Run when no match is running (a match measures time, this run slows it down).
"""

TARGET_SCALE = 100.0 # Losses are ~0.02, x100 -> ~2


class QNetwork(torch.nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        # Same inputs as the linear controller (FEATURES, bias included), one output per action: 0 = stop, 1 = deeper
        # Small on purpose: ~20 000 positions and only a few useful signals (Phase 5 table analysis)
        self.fc1 = torch.nn.Linear(len(FEATURES), hidden)
        self.fc2 = torch.nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x # Shape (batch, 2): Q(s, stop) and Q(s, deeper), in TARGET_SCALE units


class NetQController(ThinkController):
    """
    Plays the Q-network like ApproximateQController plays its weights: deeper only when Q(deeper) > Q(stop).

    Used here to check that the fast vectorised replay plays exactly like should_continue in the engine.
    """

    def __init__(self, network: QNetwork, min_depth: int = 3):
        self.network = network
        self.min_depth = min_depth

    def should_continue(self, board, iteration_results, elapsed, budget, maximum) -> bool:
        # Before min_depth always deeper (same as the other controllers)
        if iteration_results[-1][0] < self.min_depth:
            return True
        features = get_features(board, iteration_results, elapsed, budget, maximum)
        with torch.no_grad():
            q = self.network(torch.tensor([[features[name] for name in FEATURES]], dtype=torch.float32))[0]
        return bool(q[1] > q[0])


def build_states(rows: list[dict], cache: list[list[dict]], budget: float, maximum: float, min_depth: int = 3) -> dict:
    """
    One entry per decision state (a finished depth >= min_depth that ends before the maximum), as numpy arrays.

    The parts that don't depend on lambda are stored separately, so one build serves every lambda of the bisection:
        deeper reward = -lambda * deeper_time - deeper_loss
    Returns: dict with
        features:    (states, 13) feature values in FEATURES order
        stop_loss:   loss of the move of this depth (stop target = -stop_loss)
        deeper_time: time of the next depth / budget, or (maximum - elapsed) / budget when it is aborted
        deeper_loss: 0, or the loss of this depth when the next depth is aborted (the episode ends there)
        next_state:  index of s' (same position, one depth deeper), -1 when deeper ends the episode
        first:       per row the index of its first state (-1 if even min_depth doesn't finish before the maximum)
        count:       per row the number of states
        elapsed:     per state the seconds used when that depth finished (what stopping there costs)
    """
    features, stop_loss, deeper_time, deeper_loss, next_state, elapsed = [], [], [], [], [], []
    first, count = [], []
    for row, row_features in zip(rows, cache):
        start = len(features)
        for i in range(min_depth - 1, len(row_features)):
            features.append([row_features[i][name] for name in FEATURES])
            stop_loss.append(row['loss'][i])
            elapsed.append(row['elapsed'][i])
            # Next depth finishes before the maximum: pay its time, continue from the next state
            if i + 1 < len(row_features):
                deeper_time.append(row['results'][i + 1][4] / budget)
                deeper_loss.append(0.0)
                next_state.append(len(features)) # The next state is the next entry we append
            # Next depth would be aborted: pay the time until the maximum and play this depth
            else:
                deeper_time.append((maximum - row['elapsed'][i]) / budget)
                deeper_loss.append(row['loss'][i])
                next_state.append(-1)
        first.append(start if len(features) > start else -1)
        count.append(len(features) - start)

    return {'features': np.array(features, dtype=np.float32), 'stop_loss': np.array(stop_loss),
            'deeper_time': np.array(deeper_time), 'deeper_loss': np.array(deeper_loss),
            'next_state': np.array(next_state), 'elapsed': np.array(elapsed),
            'first': np.array(first), 'count': np.array(count)}


def greedy_choices(rows: list[dict], states: dict, q_stop: np.ndarray, q_deeper: np.ndarray, maximum: float,
                   min_depth: int = 3) -> list[tuple[int, float]]:
    """
    Replays every row with given Q-values per state: the same walk as greedy_play in train_think.py, vectorised input.

    State k of a row belongs to results index (min_depth - 1) + k (depth 1 is index 0).
    Returns: per row (index in row['results'] of the played depth, seconds used)
    """
    choices = []
    for row, start, n in zip(rows, states['first'], states['count']):
        # Not even min_depth finishes before the maximum: the last finished depth is played at the maximum
        if start < 0:
            finished = sum(1 for seconds in row['elapsed'] if seconds <= maximum)
            choices.append((max(finished - 1, 0), maximum))
            continue
        choice = None
        for k in range(n):
            # Stop as soon as deeper isn't better (ties stop, same as should_continue)
            if not q_deeper[start + k] > q_stop[start + k]:
                index = min_depth - 1 + k
                choice = (index, row['elapsed'][index])
                break
        # Always deeper: the depth after the last state didn't finish before the maximum, the last state is played then
        if choice is None:
            choice = (min_depth - 1 + n - 1, maximum)
        choices.append(choice)
    return choices


def network_q(network: QNetwork, features: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    # Q(s, stop) and Q(s, deeper) of all states at once, back in numpy for the replay
    with torch.no_grad():
        q = network(features).numpy()
    return q[:, 0], q[:, 1]


def train_fqi_net(states: dict, price: float, args, seed: int) -> QNetwork:
    """
    Neural fitted Q-iteration with a fixed number of iterations and Adam steps per iteration.

    price = lambda (cost of one budget of time in expected score), the same knob as in train_think.py
    """
    # Same start for every lambda of the bisection, so the average time changes smoothly with lambda
    torch.manual_seed(seed)
    network = QNetwork(args.hidden_size)
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    features = torch.from_numpy(states['features'])
    stop_targets = torch.tensor(-states['stop_loss'] * TARGET_SCALE, dtype=torch.float32)
    deeper_rewards = torch.tensor((-price * states['deeper_time'] - states['deeper_loss']) * TARGET_SCALE, dtype=torch.float32)
    next_state = torch.from_numpy(states['next_state'])
    has_next = next_state >= 0
    next_index = torch.where(has_next, next_state, torch.zeros_like(next_state))

    for _ in range(args.iterations):
        # Targets with the current network: deeper = reward + value of the best action in the next state
        with torch.no_grad():
            next_values = network(features).max(dim=1).values
            deeper_targets = deeper_rewards + torch.where(has_next, next_values[next_index], torch.zeros_like(deeper_rewards))
            targets = torch.stack([stop_targets, deeper_targets], dim=1)

        # Regression on both outputs (the table knows both targets in every state, no masking needed)
        for _ in range(args.steps):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(network(features), targets)
            loss.backward()
            optimizer.step()

    network.final_loss = loss.item() # Training MSE of the last step, in TARGET_SCALE units squared
    return network


def linear_q(controller: ApproximateQController, states: dict) -> tuple[np.ndarray, np.ndarray]:
    # Q-values of the linear controller for all states at once (same dot product as getQValue)
    weights = controller.getWeights()
    stop = np.array([weights['stop'][name] for name in FEATURES])
    deeper = np.array([weights['deeper'][name] for name in FEATURES])
    features = states['features'].astype(np.float64)
    return features @ stop, features @ deeper


def tune_network(rows, states, budget, maximum, args, seed) -> tuple[QNetwork, float]:
    # Lambda so that the greedy network uses on average the budget on these (training) positions, then train with it
    features = torch.from_numpy(states['features'])

    def average_time(price):
        network = train_fqi_net(states, price, args, seed)
        choices = greedy_choices(rows, states, *network_q(network, features), maximum)
        return sum(seconds for _, seconds in choices) / len(rows)

    price = bisect_knob(average_time, budget, args.lambda_low, args.lambda_high, args.bisect_steps, increasing=False, log_scale=True)
    return train_fqi_net(states, price, args, seed), price


def tune_linear(rows, cache, states, budget, maximum, args) -> tuple[ApproximateQController, float]:
    # The linear fitted Q-iteration of train_think.py, tuned the same way (needed per fold for the paired comparison)
    def average_time(price):
        choices = greedy_choices(rows, states, *linear_q(train_fqi(rows, cache, budget, maximum, price), states), maximum)
        return sum(seconds for _, seconds in choices) / len(rows)

    price = bisect_knob(average_time, budget, args.lambda_low, args.lambda_high, args.bisect_steps, increasing=False, log_scale=True)
    return train_fqi(rows, cache, budget, maximum, price), price


def check_replay(rows, cache, states, budget, maximum, linear, network):
    # The vectorised replay must play exactly like the engine path (should_continue), for both controllers
    n = min(len(rows), 300)
    sub_rows, sub_cache = rows[:n], cache[:n]
    sub_states = build_states(sub_rows, sub_cache, budget, maximum)
    fast_linear = greedy_choices(sub_rows, sub_states, *linear_q(linear, sub_states), maximum)
    fast_network = greedy_choices(sub_rows, sub_states, *network_q(network, torch.from_numpy(sub_states['features'])), maximum)
    net_controller = NetQController(network)
    for row, row_features, fast_l, fast_n in zip(sub_rows, sub_cache, fast_linear, fast_network):
        assert fast_l == greedy_play(row, row_features, linear, maximum) == play(row, linear, budget, maximum), row['fen']
        assert fast_n == play(row, net_controller, budget, maximum), row['fen']


def agreement(states: dict, first_q: tuple, second_q: tuple) -> float:
    # Share of decision states where both controllers pick the same action (how different the network really is)
    first_deeper = first_q[1] > first_q[0]
    second_deeper = second_q[1] > second_q[0]
    return float(np.mean(first_deeper == second_deeper))


def run(rows, folds, fixed, budget, maximum, args) -> dict:
    # Cross-validation for one network size: network and linear fqi tuned / trained on k - 1 folds, tested on the held-out fold
    started = time.perf_counter()
    network_choices = [None] * len(rows)
    linear_choices = [None] * len(rows)
    per_fold = []
    for fold in range(args.folds):
        train_index = [i for i in range(len(rows)) if folds[i] != fold]
        test_index = [i for i in range(len(rows)) if folds[i] == fold]
        train_rows = [rows[i] for i in train_index]
        test_rows = [rows[i] for i in test_index]
        train_cache = cache_features(train_rows, budget, maximum)
        test_cache = cache_features(test_rows, budget, maximum)
        train_states = build_states(train_rows, train_cache, budget, maximum)
        test_states = build_states(test_rows, test_cache, budget, maximum)

        linear, linear_price = tune_linear(train_rows, train_cache, train_states, budget, maximum, args)
        network, network_price = tune_network(train_rows, train_states, budget, maximum, args, args.seed + fold)
        # Once per fold: the fast replay plays like the engine path
        check_replay(test_rows, test_cache, test_states, budget, maximum, linear, network)

        linear_test_q = linear_q(linear, test_states)
        network_test_q = network_q(network, torch.from_numpy(test_states['features']))
        for i, choice in zip(test_index, greedy_choices(test_rows, test_states, *linear_test_q, maximum)):
            linear_choices[i] = choice
        for i, choice in zip(test_index, greedy_choices(test_rows, test_states, *network_test_q, maximum)):
            network_choices[i] = choice

        # In-sample results on the training folds: a big gap with the test folds = overfitting
        train_network = evaluate(train_rows, greedy_choices(train_rows, train_states, *network_q(network, torch.from_numpy(train_states['features'])), maximum))
        train_linear = evaluate(train_rows, greedy_choices(train_rows, train_states, *linear_q(linear, train_states), maximum))
        per_fold.append({'fold': fold, 'positions': len(test_index), 'states': len(test_states['stop_loss']),
                         'linear_lambda': linear_price, 'network_lambda': network_price,
                         'network_train_mse': network.final_loss,
                         'train_loss_linear': train_linear['loss'], 'train_loss_network': train_network['loss'],
                         'agreement_test': agreement(test_states, linear_test_q, network_test_q)})
        print(f"hidden {args.hidden_size}, fold {fold}: {len(test_index)} test positions, lambda linear {linear_price:.5f} / "
              f"network {network_price:.5f}, agreement {per_fold[-1]['agreement_test']:.1%}  "
              f"({(time.perf_counter() - started) / 60:.1f} min)", flush=True)

    result = {'hidden': args.hidden_size, 'per_fold': per_fold,
              'linear': evaluate(rows, linear_choices), 'network': evaluate(rows, network_choices)}
    result['linear']['vs_fixed'] = paired_difference(rows, linear_choices, fixed)
    result['network']['vs_fixed'] = paired_difference(rows, network_choices, fixed)
    result['network']['vs_linear'] = paired_difference(rows, network_choices, linear_choices)
    result['train_loss_linear'] = sum(f['train_loss_linear'] for f in per_fold) / len(per_fold)
    result['train_loss_network'] = sum(f['train_loss_network'] for f in per_fold) / len(per_fold)
    result['agreement'] = sum(f['agreement_test'] * f['states'] for f in per_fold) / sum(f['states'] for f in per_fold)
    return result


def main(args):
    started = time.perf_counter()
    budget = args.budget
    maximum = args.max_factor * budget
    torch.set_num_threads(args.threads)

    rows = load_table(args.table, args.min_speed)
    folds = [game_fold(row['game'], args.folds) for row in rows]
    print(f"{len(rows)} positions, budget {budget:g} s, maximum {maximum:g} s, {args.folds} folds by game, "
          f"{args.iterations} iterations x {args.steps} Adam steps (lr {args.lr:g}, weight_decay {args.weight_decay:g})", flush=True)

    # Fixed time per move: the reference of every paired difference (same as train_think.py)
    fixed = [play(row, None, budget, budget) for row in rows]
    summary = {'positions': len(rows), 'budget': budget, 'maximum': maximum, 'folds': args.folds,
               'iterations': args.iterations, 'steps': args.steps, 'lr': args.lr, 'weight_decay': args.weight_decay,
               'fixed': evaluate(rows, fixed), 'runs': []}

    for hidden in args.hidden:
        args.hidden_size = hidden
        summary['runs'].append(run(rows, folds, fixed, budget, maximum, args))

    # ---------------------------------------------------------------- report
    print('-' * 100)
    print(f"All {len(rows)} positions, cross-validated by game ({args.folds} folds), budget {budget:g} s, maximum {maximum:g} s")
    print_method('fixed 1 s' if budget == 1 else f"fixed {budget:g} s", summary['fixed'])
    for result in summary['runs']:
        print_method('linear fqi', result['linear'], result['linear']['vs_fixed'])
        print_method(f"network fqi h{result['hidden']}", result['network'], result['network']['vs_fixed'])
        difference = result['network']['vs_linear']
        print(f"network h{result['hidden']} vs linear: {difference['mean']:+.4f} +- {difference['se']:.4f} (SE), "
              f"same action in {result['agreement']:.1%} of the test states, training folds (in-sample) loss "
              f"linear {result['train_loss_linear']:.4f} / network {result['train_loss_network']:.4f}")

    tag = '_quick' if args.quick else ''
    with open(os.path.join(RESULTS_DIR, f'think_net{tag}.json'), 'w') as summary_file:
        json.dump(summary, summary_file, indent=1)
    print(f"Done in {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--table', default=os.path.join(DATA_DIR, 'think_table.jsonl'))
    parser.add_argument('--min-speed', type=float, default=0.85, help='leave out rows made on a busy laptop (0 = keep all)')
    parser.add_argument('--budget', type=float, default=1.0, help='normal time per move in seconds')
    parser.add_argument('--max-factor', type=float, default=3.0, help='maximum = max_factor x budget')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--hidden', type=int, nargs='+', default=[32], help='hidden layer size(s), one cross-validation per size')
    parser.add_argument('--iterations', type=int, default=20, help='fitted Q-iteration rounds (same as train_fqi in train_think.py)')
    parser.add_argument('--steps', type=int, default=100, help='full-batch Adam steps per iteration')
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--lambda-low', type=float, default=1e-5)
    parser.add_argument('--lambda-high', type=float, default=1.0)
    parser.add_argument('--bisect-steps', type=int, default=10)
    parser.add_argument('--threads', type=int, default=4, help='torch CPU threads')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--quick', action='store_true', help='small test: 2 folds, 3 iterations x 50 steps, 6 bisection steps')
    arguments = parser.parse_args()
    if arguments.quick:
        arguments.folds, arguments.iterations, arguments.steps, arguments.bisect_steps = 2, 3, 50, 6
    main(arguments)
