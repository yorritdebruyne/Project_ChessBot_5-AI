import math
import json

from pathlib import Path

import chess

from chess import Board, Move


"""
ThinkController
---------------
Decides after every finished depth of iterative deepening: play now, or search one ply deeper (Phase 5).

How the engine uses it:
    agent = MinimaxAgent(utility, 15.0, policy=NNPolicy(), controller=load_think_controller(), max_factor=3.0)
    (load_think_controller reads the trained weights from nn/think_weights_fqi.json, RuleController() also works)
    After every finished depth, MinimaxAgent.calculate_move calls
        controller.should_continue(board, iteration_results, elapsed, budget, maximum)
    True = search one ply deeper, False = stop and play the best move of the last finished depth.
    controller=None = always deeper until the deadline (= fixed time per move, the engine before Phase 5).

The inputs every function here gets (all made by calculate_move):
    board:             the position we are searching (the side to move is the one who plays the move)
    iteration_results: list with one tuple per FINISHED depth, oldest first:
                           (depth, best_move, score, nodes, seconds)
                           depth:     1, 2, 3, ...
                           best_move: chess.Move, best move found at this depth
                           score:     float in pawns, WHITE-positive (MAX = white), mate = +-(100 000 - ply)
                           nodes:     nodes searched in this depth
                           seconds:   time this depth took (not cumulative)
                       example after 3 depths, white to move:
                           [(1, Move.from_uci('e2e4'), 0.31, 25, 0.004),
                            (2, Move.from_uci('d2d4'), 0.18, 210, 0.030),
                            (3, Move.from_uci('d2d4'), 0.22, 2900, 0.190)]
    elapsed:           seconds since the start of this move (all depths together, including overhead)
    budget:            normal time for this move in seconds (e.g. 1.0)
    maximum:           hard deadline in seconds (e.g. 3.0 = 3 x budget), a depth still running then is aborted

MDP (L6): state = features after depth d, actions = stop / deeper, the episode ends when we play.
Reward: deeper = -lambda * (time of the next depth) / budget, stop = -loss of the played move (vs Stockfish),
L9: a better move vs the cost of time.

Same features in the engine and in the offline training (scripts/train_think.py rebuilds iteration_results
from data/think_table.jsonl and calls get_features), so the controller sees the same numbers in both.
"""

MATE_SCORE = 100_000 # Same as MinimaxAgent.MATE_SCORE

# Weights of the controller the engine plays with (fitted Q-iteration, trained by scripts/train_think.py)
# Path from this file, so it also works when En Croissant starts the engine from another folder (like NNUtility)
DEFAULT_THINK_WEIGHTS = Path(__file__).resolve().parents[2] / "nn" / "think_weights_fqi.json"

# Feature names, fixed order (weights file and reports use these names), all scaled to roughly 0..1
# Last = the depth that just finished, before = the depth before it, scores from the side to move in pawns
FEATURES = [
    'bias',               # Always 1.0
    'best_move_changed',  # Becomes 1.0 if the best move of last != before (0.0 with only 1 depth)
    'stable_depths',      # Depths in a row at the end with the same best move (>= 1), / 5, max 1.0
    'score_change',       # Absolute score change |last - before|, max 3 pawns, / 3 (0.0 with only 1 depth)
    'score_drop',         # Only when it got worse for us: max(0, before - last), max 3 pawns, / 3
    'closeness_to_zero',  # Computed as 1 - |2p - 1| with p = 1 / (1 + exp(-score / 4)): 1.0 = balanced, 0.0 = won/lost or mate
    'elapsed',            # Used time: elapsed / budget, max 5, / 5
    'next_depth_time',    # Predicted time of the next depth / budget, max 5, / 5
    'next_fits',          # Becomes 1.0 if elapsed + predicted next depth <= maximum (otherwise it would be aborted)
    'depth',              # Last depth / 10, max 1.0
    'legal_moves',        # Log of the number of legal moves / log(50), max 1.0 (1 legal move -> 0.0)
    'in_check',           # Becomes 1.0 if the side to move is in check
    'phase',              # Game phase from game_phase(board): 1.0 = all pieces on the board, 0.0 = only kings and pawns
]


def side_to_move_score(board: Board, score: float) -> float:
    """
    Converts a white-positive score (as stored in iteration_results) to the view of the side to move.

    Returns: float in pawns, positive = good for the side to move.
    Example: score +0.5 (white better) -> +0.5 when white is to move, -0.5 when black is to move.
    """
    return score if board.turn == chess.WHITE else -score


def predicted_next_time(iteration_results) -> float:
    """
    Predicts how many seconds the NEXT depth will take (the one we would start if we go deeper).

    Idea: every depth takes a few times longer than the one before (effective branching factor, L8),
    so next ~ last x (last / before).
        growth = seconds of the last depth / seconds of the depth before
        return seconds of the last depth * growth

    Guards (otherwise the prediction is nonsense):
        - only 1 finished depth (no "before"), or the depth before took < 0.001 s (division by ~0):
          use growth = 6 (about what we saw in the table)
        - clip growth between 2 and 15 (timing noise on tiny depths can give 0.5 or 100)

    Returns: float, predicted seconds of the next depth.
    Example: last two depths 0.19 s and 1.10 s -> growth 5.8 -> returns ~6.4 s.
    """
    seconds_last = iteration_results[-1][4] # The 5th value of the tuple = seconds of that depth

    # Guard: no depth before, or the depth before was too fast to measure -> typical growth
    if len(iteration_results) < 2 or iteration_results[-2][4] < 0.001:
        growth = 6.0
    else:
        seconds_before = iteration_results[-2][4]
        growth = seconds_last / seconds_before
        # Guard: timing noise on small depths can give silly ratios
        growth = min(max(growth, 2.0), 15.0)

    return seconds_last * growth


def game_phase(board: Board) -> float:
    """
    Game phase from the material on the board (both colours), like in Phase 6 of the plan:
        knight/bishop = 1, rook = 2, queen = 4, start position = 4*1 + 4*1 + 4*2 + 2*4 = 24
        phase = min(total, 24) / 24

    Returns: float between 0 and 1: 1 = all pieces still there (opening), 0 = only kings and pawns.
    Example: start position -> 1.0, queens and one rook pair traded -> (24 - 8 - 4) / 24 = 0.5.
    """
    # Phase weight per piece type (fixed convention of tapered evaluation, not learned), pawns and kings count 0
    phase_weights = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
    max_phase = 24 # Start position: 4 knights + 4 bishops + 4 rooks * 2 + 2 queens * 4

    total = 0
    for color in (chess.WHITE, chess.BLACK):
        for piece_type, weight in phase_weights.items():
            total += weight * len(board.pieces(piece_type, color))

    # Promotions can give more than 24 (e.g. a third queen): clip, so the feature stays between 0 and 1
    return min(total, max_phase) / max_phase


def get_features(board: Board, iteration_results, elapsed: float, budget: float, maximum: float) -> dict[str, float]:
    """
    The state of the MDP: how settled the search is for this move after the last finished depth
    (like SimpleExtractor.getFeatures in Lab 3).

    Returns: dict feature name -> float, with exactly the names of FEATURES (how each one is computed: the
    comments there). All values roughly 0..1, so no feature dominates the weight updates by its scale alone.

    Mate scores (|score| >= MATE_SCORE - 1000): closeness_to_zero = 0.0 (decided, check this before math.exp
    because it overflows on huge scores). The clips keep score_change and score_drop at max 1.0.
    """
    features = {name: 0.0 for name in FEATURES}
    features['bias'] = 1.0

    # The depth that just finished (tuple: depth, best move, score, nodes, seconds)
    last_depth, last_move, last_score, last_nodes, last_seconds = iteration_results[-1]
    score = side_to_move_score(board, last_score)

    # Compare with the depth before -> only possible from depth 2 on (after depth 1 these stay 0.0)
    if len(iteration_results) >= 2:
        before_depth, before_move, before_score, before_nodes, before_seconds = iteration_results[-2]
        score_before = side_to_move_score(board, before_score)

        # Best move changed -> the search hasn't settled yet
        if last_move != before_move:
            features['best_move_changed'] = 1.0

        # Score change in pawns, clipped at 3 (mate scores are huge), / 3 -> 0..1
        score_change = abs(score - score_before)
        features['score_change'] = min(score_change, 3.0) / 3.0

        # Score drop: only when it got worse for us (danger found), else 0
        score_drop = max(score_before - score, 0.0)
        features['score_drop'] = min(score_drop, 3.0) / 3.0

    # Stable depths: count back from the last depth until the best move is different
    # E.g. moves e4, d4, d4, d4 -> 3 (newest first, so the old e4 doesn't count)
    stable = 0
    for depth_result in reversed(iteration_results): # Newest depth first
        depth_move = depth_result[1]
        if depth_move != last_move:
            break # Streak broken
        stable += 1
    features['stable_depths'] = min(stable, 5) / 5.0

    # Closeness to 0: win chance p like our value labels (sigmoid(score / 4)), 1.0 when p = 0.5 (balanced)
    # Mate -> stays 0.0 (decided, exp would also overflow on a mate score of 100 000)
    if abs(score) < MATE_SCORE - 1000:
        p = 1.0 / (1.0 + math.exp(-score / 4.0))
        features['closeness_to_zero'] = 1.0 - abs(2.0 * p - 1.0)

    # Time, all in units of the budget, clipped at 5 x budget, / 5 -> 0..1
    next_time = predicted_next_time(iteration_results)
    features['elapsed'] = min(elapsed / budget, 5.0) / 5.0
    features['next_depth_time'] = min(next_time / budget, 5.0) / 5.0

    # Next depth fits before the maximum? Otherwise it would be aborted (time wasted)
    if elapsed + next_time <= maximum:
        features['next_fits'] = 1.0

    # Position
    features['depth'] = min(last_depth, 10) / 10.0
    legal_moves = board.legal_moves.count() # Always >= 1, the agent doesn't search positions without legal moves
    features['legal_moves'] = min(math.log(legal_moves) / math.log(50), 1.0) # Log because 5 -> 30 moves matters more than 30 -> 55
    if board.is_check():
        features['in_check'] = 1.0
    features['phase'] = game_phase(board)

    return features


# Budget per move (seconds) the controller weights were trained with (scripts/build_think_table.py, train_think.py)
# Above it the learned stop decision is outside its training data, see ApproximateQController.should_continue
TRAINED_BUDGET = 1.0


class ThinkController:
    """
    Base class: the agent only needs should_continue.
    should_continue(...) -> bool: True = search one ply deeper, False = stop and play now.
    """

    def should_continue(self, board: Board, iteration_results, elapsed: float, budget: float, maximum: float) -> bool:
        raise NotImplementedError


class RuleController(ThinkController):
    """
    Phase 5b: rule-based baseline without learning (to show the learned agent beats common sense).

    min_depth:     depths that are always searched (depth 1-3 take ~0.2 s together, nothing to decide there)
    stable_factor: the one knob, chosen later so the average time per move equals the budget (fair comparison)
    """

    def __init__(self, min_depth: int = 3, stable_factor: float = 0.3):
        self.min_depth = min_depth
        self.stable_factor = stable_factor

    def should_continue(self, board, iteration_results, elapsed, budget, maximum) -> bool:
        """
        Returns: True = one ply deeper, False = stop and play the best move of the last depth.

        Rules, checked in this order (the first one that applies decides):
            1. last depth < min_depth                                      -> True  (always finish min_depth)
            2. elapsed + predicted next depth > maximum                    -> False (it would be aborted: wasted time)
            3. unstable: best move changed, or score dropped > 0.3 pawns   -> True  (search hasn't settled / danger)
            4. stable: same best move >= 2 depths and |score change| < 0.1 -> False once elapsed >= stable_factor * budget,
                                                                              else True
            5. otherwise                                                    -> True while elapsed + predicted next depth
                                                                              <= budget, else False
        Use get_features or the helpers above for "changed", "dropped", "predicted next depth".
        """
        # 1. Always finish min_depth (depth 1-3 are fast, nothing to decide)
        last_depth = iteration_results[-1][0]
        if last_depth < self.min_depth:
            return True

        # 2. Next depth doesn't fit before the maximum -> stop (it would be aborted, time wasted)
        next_time = predicted_next_time(iteration_results)
        if elapsed + next_time > maximum:
            return False

        # Features back in pawns / depths (get_features scaled them to 0..1)
        features = get_features(board, iteration_results, elapsed, budget, maximum)
        best_move_changed = features['best_move_changed'] == 1.0
        score_drop = features['score_drop'] * 3.0
        score_change = features['score_change'] * 3.0
        stable_depths = features['stable_depths'] * 5.0

        # 3. Unstable -> deeper (the search hasn't settled, or it just found a danger)
        if best_move_changed or score_drop > 0.3:
            return True

        # 4. Stable -> stop early, once stable_factor x budget is used
        if stable_depths >= 2 and score_change < 0.1:
            return elapsed < self.stable_factor * budget

        # 5. Otherwise -> normal: deeper as long as the next depth fits in the budget
        return elapsed + next_time <= budget


class ApproximateQController(ThinkController):
    """
    Phase 5c: approximate Q-learning (L7, Lab 3 ApproximateQAgent): Q(s, a) = sum_k w[a][k] * f_k(s)
    One weight vector per action, so 2 x len(FEATURES) weights.
    Training happens offline on the table (scripts/train_think.py calls update). In the engine only
    should_continue is used with the learned weights (epsilon = alpha = 0, like testing in Lab 3).

    weights:   dict action -> dict feature name -> float, e.g. {'stop': {'bias': 0.1, ...}, 'deeper': {...}},
               None = all weights 0.0 (start of training)
    min_depth: depths that are always searched, same as RuleController
    """

    ACTIONS = ('stop', 'deeper')

    def __init__(self, weights: dict | None = None, min_depth: int = 3):
        self.weights = weights or {action: {name: 0.0 for name in FEATURES} for action in self.ACTIONS}
        self.min_depth = min_depth

    def getWeights(self):
        """Returns: the weights dict (action -> feature name -> float), e.g. to save them or to show them in the report."""
        return self.weights

    def getQValue(self, features: dict[str, float], action: str) -> float:
        """
        Q(s, a) = sum over the feature names k of weights[action][k] * features[k]  (Lab 3 getQValue)

        features: the dict of get_features (the state s)
        action:   'stop' or 'deeper'
        Returns:  float, the expected total reward from here (negative: losses and time are costs).
        """
        # Dot product of the weights of this action and the features
        weights = self.weights[action]
        q_value = 0.0
        for name, value in features.items():
            q_value += weights[name] * value
        return q_value

    def update(self, features: dict[str, float], action: str, next_features: dict[str, float] | None,
               reward: float, alpha: float, discount: float = 1.0):
        """
        One Q-learning step (Lab 3 update), changes self.weights[action] in place, returns nothing.

        features:      state s (get_features after depth d)
        action:        the action taken in s, 'stop' or 'deeper'
        next_features: state s' after the next depth, or None when the episode ended
                       (we stopped, or the next depth would have been aborted at the maximum)
        reward:        the reward of this step (deeper: -lambda * time of the next depth / budget,
                       stop: -loss of the played move)
        alpha:         learning rate
        discount:      gamma, 1.0 (short episodes, no reason to discount)

            target     = reward + discount * max(Q(s', 'stop'), Q(s', 'deeper'))   (just reward when s' is None)
            difference = target - Q(s, action)
            for every feature k: weights[action][k] += alpha * difference * features[k]
        """
        # Target: the reward of this step + the best Q-value of the next state (nothing when the episode ended)
        target = reward
        if next_features is not None:
            best_next = max(self.getQValue(next_features, 'stop'), self.getQValue(next_features, 'deeper'))
            target += discount * best_next

        # How wrong our estimate was, then every weight of this action a step in that direction (Lab 3)
        difference = target - self.getQValue(features, action)
        weights = self.weights[action]
        for name, value in features.items():
            weights[name] += alpha * difference * value

    def should_continue(self, board, iteration_results, elapsed, budget, maximum) -> bool:
        """
        Returns: True = one ply deeper, False = stop.
            1. last depth < min_depth -> True
            2. features = get_features(board, iteration_results, elapsed, budget, maximum)
            3. True if getQValue(features, 'deeper') > getQValue(features, 'stop'), else False (greedy, no exploration)
        """
        # Always finish min_depth, same as RuleController
        last_depth = iteration_results[-1][0]
        if last_depth < self.min_depth:
            return True

        # Long budgets: never stop while more than TRAINED_BUDGET seconds of the budget are left
        # Why: the weights were trained with a 1 s budget only, with 15 s per move they still stopped after depth 3-4
        # (0.3 s and 1.7 s used, blunders 13. Nb5 and 14...Ng4 vs Stockfish 19 in En Croissant, 11/12)
        # With a 1 s budget budget - TRAINED_BUDGET <= 0, so nothing changes where the controller was trained and measured
        if elapsed < budget - TRAINED_BUDGET and elapsed + predicted_next_time(iteration_results) <= maximum:
            return True

        # Greedy: the action with the highest Q-value (no exploration when playing)
        features = get_features(board, iteration_results, elapsed, budget, maximum)
        return self.getQValue(features, 'deeper') > self.getQValue(features, 'stop')


def load_think_controller(path: str | Path = DEFAULT_THINK_WEIGHTS) -> ApproximateQController:
    """
    Reads a weights file of scripts/train_think.py and returns the controller that plays with it.

    path:    JSON file with 'features', 'min_depth' and 'weights' (action -> feature name -> float)
             default nn/think_weights_fqi.json
    Returns: ApproximateQController with those weights, ready for MinimaxAgent(..., controller=...)

    Use it with max_factor=3.0 in MinimaxAgent: the weights were trained with maximum = 3 x budget
    (the file stores it as 'max_factor'), the features next_fits and elapsed depend on it.
    """
    with open(path) as weights_file:
        saved = json.load(weights_file)

    # The weights belong to the features in this order: if FEATURES changed after training they mean something else
    if saved['features'] != FEATURES:
        raise ValueError(f"{path} was trained with other features, run scripts/train_think.py again")

    return ApproximateQController(weights=saved['weights'], min_depth=saved['min_depth'])
