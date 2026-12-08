import os
import json
import time
import argparse

import chess
import numpy as np

from fiveaichess.utilities.eval_features import FEATURES, batch_features, batch_pst


"""
AI-assisted (Claude), training code for Phase 6: tuning the handcrafted evaluation on the Lichess shards.

The evaluation (fiveaichess/utilities/eval_features.py + tuned_utility.py) is linear in its weights:
    eval_cp = phase * (w_mg . features) + (1 - phase) * (w_eg . features)      phase = 1 middlegame, 0 endgame
So with the same label and loss as the value network:
    prediction = sigmoid(eval_cp / 400), label = sigmoid(cp / 400), loss = binary cross-entropy
tuning the weights is logistic regression (L4, "Texel tuning" in chess programming).
The test loss can be compared directly with the value network (v3 0.5943 on shards_10/test).

Methods (all start from the same weights: piece values 100/320/330/500/900, every other weight 0):
  gd      gradient descent (L4): full-batch Adam on all weights at once
  hc      hill climbing (L3): per weight +step / -step, keep it when the training loss drops,
          halve the step when a whole pass over the weights finds nothing (16 -> 8 -> 4 -> 2 -> 1 cp)
  sa      simulated annealing (L3): random weight, random +-step, a worse step is accepted with
          probability exp(-increase / T), T drops geometrically, same number of loss evaluations as hc
  gd_pst  gradient descent with full piece-square tables (6 x 64 x middlegame/endgame = 768 extra weights),
          minibatch Adam (the table features don't fit in memory as one float matrix)

Decisions on the training loss, the weights with the best validation loss are kept, the test loss is reported once.
Reference numbers on the same test set: hand-picked CombinedUtility (only its scale fitted, on val),
the value network (nn/value_weights.npz) and the floor (entropy of the labels, the loss of a perfect prediction).

Output: nn/eval_weights_<method>.json (weights + losses), results/eval_tuning.json (loss curves + summary),
        results/eval_tuning.png (validation loss per method against loss evaluations and seconds)

Usage: python -m nn.tune_eval                         (all methods on data/shards, ~30 min on CPU)
       python -m nn.tune_eval --methods gd hc         (only some methods)
       python -m nn.tune_eval --max-train 200000      (small test)
"""

# Same scale as the value network label (CP_SCALE in nn/dataset.py), not imported so this script doesn't need torch
CP_SCALE = 400
PIECE_VALUES = {"pawn": 100, "knight": 320, "bishop": 330, "rook": 500, "queen": 900}
HC_STEPS = (16, 8, 4, 2, 1)


def load_split(shards_dir: str, split: str, max_positions: int | None = None):
    # Same shards as the value network: X = 12 bitboards from the side to move, cp = Stockfish from the side to move
    paths = sorted(p for p in os.listdir(shards_dir) if p.startswith(split + "_") and p.endswith(".npz"))
    if not paths:
        raise FileNotFoundError(f"no {split} shards in {shards_dir}")
    bitboards = np.concatenate([np.load(os.path.join(shards_dir, p))["X"] for p in paths])
    cp = np.concatenate([np.load(os.path.join(shards_dir, p))["cp"] for p in paths])
    if max_positions:
        bitboards, cp = bitboards[:max_positions], cp[:max_positions]
    return bitboards, cp


def make_labels(cp: np.ndarray) -> np.ndarray:
    # Same label as the value network (nn/dataset.py, "sigmoid"): mates become 0 or 1
    return (1 / (1 + np.exp(-cp.astype(np.float64) / CP_SCALE))).astype(np.float32)


def design_matrix(features: np.ndarray, phase: np.ndarray) -> np.ndarray:
    # Middlegame and endgame copy of every feature, scaled by the phase: eval = X @ [w_mg, w_eg]
    # Fortran order: hill climbing reads one column at a time, so the columns must be contiguous
    return np.asfortranarray(np.hstack([features * phase[:, None], features * (1 - phase)[:, None]]))


def bce(evals: np.ndarray, labels: np.ndarray) -> float:
    # Binary cross-entropy with logits z = eval / 400: log(1 + e^z) - y * z (stable with logaddexp)
    z = evals / CP_SCALE
    return float(np.mean(np.logaddexp(0, z) - labels * z))


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Stable sigmoid (no overflow in exp for large |z|, mates give z = +-25)
    return 0.5 * (1 + np.tanh(0.5 * z))


def initial_weights() -> np.ndarray:
    # Hand-picked start for every method: classic piece values in both phases, the rest 0
    w = np.zeros(2 * len(FEATURES))
    for name, value in PIECE_VALUES.items():
        w[FEATURES.index(name)] = value
        w[len(FEATURES) + FEATURES.index(name)] = value
    return w


class Curve:
    """
    Loss curve of one method: after every `every` loss evaluations the validation loss of the current weights.

    One loss evaluation = one pass over the training set (one forward for hc/sa, a gradient step counts as 2).
    """

    def __init__(self, x_val, y_val):
        self.x_val, self.y_val = x_val, y_val
        self.start = time.perf_counter()
        self.points = []
        self.best_val, self.best_w = float("inf"), None

    def add(self, evaluations: int, w: np.ndarray, train_loss: float):
        val_loss = bce(self.x_val @ w.astype(np.float32), self.y_val)
        self.points.append((evaluations, time.perf_counter() - self.start, train_loss, val_loss))
        if val_loss < self.best_val:
            self.best_val, self.best_w = val_loss, w.copy()
        return val_loss


def tune_gd(x, y, curve: Curve, iterations: int, lr: float):
    # Full-batch Adam: gradient of the mean BCE to the weights = X^T (sigmoid(z) - y) / (400 N)
    # Adam instead of plain gradient descent: the features have very different scales
    # (mobility up to ~20, passed pawns 0 or 1), Adam gives every weight its own step size
    w = initial_weights()
    m, v = np.zeros_like(w), np.zeros_like(w)
    beta1, beta2 = 0.9, 0.999
    for t in range(1, iterations + 1):
        evals = x @ w.astype(np.float32)
        z = evals / CP_SCALE
        error = (sigmoid(z) - y) / (CP_SCALE * len(y))
        grad = (x.T @ error).astype(np.float64)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2
        # Step size goes down with a cosine from lr to lr / 50, so the end is fine-tuning
        step = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * t / iterations)))
        w -= step * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + 1e-12)
        if t % 10 == 0 or t == 1:
            val = curve.add(2 * t, w, bce(evals, y))
            if t % 100 == 0:
                print(f"  gd   iteration {t:5d}   train {curve.points[-1][2]:.5f}   val {val:.5f}")
    return w


def tune_hc(x, y, curve: Curve, every: int):
    # Texel-style hill climbing: one weight at a time, the evaluation is updated incrementally
    # (eval + step * column) so one try costs one loss over the training set, not a matrix product
    w = initial_weights()
    evals = x @ w.astype(np.float32)
    loss = bce(evals, y)
    evaluations = 0
    curve.add(0, w, loss)
    for step in HC_STEPS:
        improved = True
        while improved:
            improved = False
            for j in range(len(w)):
                for sign in (1, -1):
                    trial = evals + (sign * step) * x[:, j]
                    trial_loss = bce(trial, y)
                    evaluations += 1
                    if evaluations % every == 0:
                        curve.add(evaluations, w, loss)
                    if trial_loss < loss:
                        w[j] += sign * step
                        evals, loss = trial, trial_loss
                        improved = True
                        # +step worked, so -step is not tried for this weight
                        break
        print(f"  hc   step {step:2d} done   evaluations {evaluations:5d}   train {loss:.5f}   val {curve.points[-1][3]:.5f}")
    curve.add(evaluations, w, loss)
    return w, evaluations


def tune_sa(x, y, curve: Curve, budget: int, every: int, seed: int = 0):
    # Simulated annealing: random weight and direction, a worse step is accepted with probability exp(-increase / T)
    # Why: hill climbing stops in the first point where no single step helps, annealing can still leave it
    rng = np.random.default_rng(seed)
    w = initial_weights()
    evals = x @ w.astype(np.float32)
    loss = bce(evals, y)
    best_loss = loss
    curve.add(0, w, loss)

    # Start temperature: half of the typical worsening steps are accepted at the start
    increases = []
    for _ in range(40):
        j = int(rng.integers(len(w)))
        increase = bce(evals + float(rng.choice([-16, 16])) * x[:, j], y) - loss
        if increase > 0:
            increases.append(increase)
    t_start = np.mean(increases) / np.log(2)
    t_end = t_start / 1000
    evaluations = 40
    # Fixed number of steps, so the temperature really goes from t_start to t_end
    steps = budget - evaluations

    for k in range(steps):
        frac = k / max(1, steps - 1)
        temperature = t_start * (t_end / t_start) ** frac
        # Step size drops with the temperature, same range as hill climbing (16 -> 1 cp)
        step = max(1, round(16 * (1 / 16) ** frac))
        j = int(rng.integers(len(w)))
        sign = 1 if rng.random() < 0.5 else -1
        trial = evals + (sign * step) * x[:, j]
        trial_loss = bce(trial, y)
        evaluations += 1
        if trial_loss < loss or rng.random() < np.exp(-(trial_loss - loss) / temperature):
            w[j] += sign * step
            evals, loss = trial, trial_loss
            best_loss = min(best_loss, loss)
        if evaluations % every == 0:
            val = curve.add(evaluations, w, loss)
            if evaluations % (every * 20) == 0:
                print(f"  sa   evaluations {evaluations:5d}   T {temperature:.2e}   train {loss:.5f}   val {val:.5f}")
    curve.add(evaluations, w, loss)
    return w


def pst_forward(x, p, phase, w, pst, chunk: int = 200_000):
    # eval = small model + middlegame/endgame piece-square tables blended by the phase
    # p is int8 (N, 384), converted in chunks: as one float matrix the training set needs 4.4 GB
    evals = np.empty(len(p), dtype=np.float32)
    for start in range(0, len(p), chunk):
        end = start + chunk
        pf = p[start:end].astype(np.float32)
        evals[start:end] = (x[start:end] @ w.astype(np.float32) + phase[start:end] * (pf @ pst[0].astype(np.float32))
                            + (1 - phase[start:end]) * (pf @ pst[1].astype(np.float32)))
    return evals


def tune_gd_pst(x, p, phase, y, x_val, p_val, phase_val, y_val, epochs: int, lr: float, batch: int, seed: int = 0):
    # Minibatch Adam on the small weights + 2 x 384 table weights, validation after every 1/10 epoch
    rng = np.random.default_rng(seed)
    w = initial_weights()
    pst = np.zeros((2, 384))
    params = [w, pst]
    m = [np.zeros_like(a) for a in params]
    v = [np.zeros_like(a) for a in params]
    beta1, beta2 = 0.9, 0.999
    steps_per_epoch = len(y) // batch
    total = epochs * steps_per_epoch
    start = time.perf_counter()
    points, best = [], (float("inf"), None)
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for b in range(steps_per_epoch):
            t += 1
            idx = np.sort(order[b * batch:(b + 1) * batch])
            xb, pb, phb, yb = x[idx], p[idx].astype(np.float32), phase[idx], y[idx]
            z = (xb @ w.astype(np.float32) + phb * (pb @ pst[0].astype(np.float32)) + (1 - phb) * (pb @ pst[1].astype(np.float32))) / CP_SCALE
            error = (sigmoid(z) - yb) / (CP_SCALE * len(yb))
            grads = [(xb.T @ error).astype(np.float64),
                     np.stack([pb.T @ (error * phb), pb.T @ (error * (1 - phb))]).astype(np.float64)]
            step = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * t / total)))
            for i in range(2):
                m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
                v[i] = beta2 * v[i] + (1 - beta2) * grads[i] ** 2
                params[i] -= step * (m[i] / (1 - beta1 ** t)) / (np.sqrt(v[i] / (1 - beta2 ** t)) + 1e-12)
            if t % max(1, steps_per_epoch // 10) == 0 or t == total:
                val_loss = bce(pst_forward(x_val, p_val, phase_val, w, pst), y_val)
                # Training loss per point on a fixed 200k sample (the whole set is slow with the tables)
                train_loss = bce(pst_forward(x[:200_000], p[:200_000], phase[:200_000], w, pst), y[:200_000])
                # One minibatch step = 2 * batch / N passes over the training set (forward + gradient)
                points.append((2 * t * batch / len(y), time.perf_counter() - start, train_loss, val_loss))
                if val_loss < best[0]:
                    best = (val_loss, (w.copy(), pst.copy()))
        print(f"  gd_pst epoch {epoch + 1}   train(200k) {points[-1][2]:.5f}   val {points[-1][3]:.5f}")
    return best, points


def combined_reference(bitboards_val, y_val, bitboards_test, y_test):
    """
    Hand-picked CombinedUtility on the same positions (only its scale fitted on val, its units are arbitrary).

    The shards have no move number, so the 3 ply-based weight sets are each tried, the best one on val is reported.
    """
    from fiveaichess.utilities.material_utility import MaterialUtility
    from fiveaichess.utilities.mobility_utility import MobilityUtility
    from fiveaichess.utilities.king_safety_utility import KingSafetyUtility

    material, mobility, kingsafety = MaterialUtility(), MobilityUtility(), KingSafetyUtility()
    weight_sets = {"opening (ply < 10)": (2, 0.2, 1), "middlegame (ply < 25)": (1.3, 0.7, 1), "late (ply >= 25)": (1.0, 1.3, 0.2)}

    def parts(bitboards):
        # Rebuild a board from the 12 planes: side to move = white (the planes are already from its view)
        rows = []
        for planes in bitboards:
            board = chess.Board(None)
            for plane in range(12):
                color = chess.WHITE if plane < 6 else chess.BLACK
                for square in chess.SquareSet(int(planes[plane])):
                    board.set_piece_at(square, chess.Piece(plane % 6 + 1, color))
            board.turn = chess.WHITE
            rows.append((material.board_value(board), mobility.board_value(board), kingsafety.board_value(board)))
        return np.array(rows)

    parts_val, parts_test = parts(bitboards_val), parts(bitboards_test)
    best = None
    for name, weights in weight_sets.items():
        value_val = parts_val @ np.array(weights) * 0.1
        # 1-D search for the scale: eval_cp = scale * value, best scale on val
        scales = np.linspace(10, 3000, 300)
        losses = [bce(scale * value_val, y_val) for scale in scales]
        scale = scales[int(np.argmin(losses))]
        result = {"weights": name, "scale": float(scale), "val": float(min(losses)),
                  "test": bce(scale * (parts_test @ np.array(weights) * 0.1), y_test)}
        print(f"  Combined {name:22s} scale {scale:6.0f}   val {result['val']:.5f}   test {result['test']:.5f}")
        if best is None or result["val"] < best["val"]:
            best = result
    return best


def network_reference(bitboards_test, y_test):
    # Value network on the same test positions: logit = cp / 400, so eval_cp = 400 * logit
    from fiveaichess.utilities.encoding import unpack
    from fiveaichess.utilities.nn_utility import NNUtility, DEFAULT_WEIGHTS
    if not os.path.exists(DEFAULT_WEIGHTS):
        return None
    network = NNUtility()
    logits = np.array([network.forward(np.flatnonzero(unpack(planes))) for planes in bitboards_test])
    return bce(CP_SCALE * logits, y_test)


def save_weights(path: str, method: str, w: np.ndarray, losses: dict, pst: np.ndarray | None = None):
    # Weights rounded to 0.1 cp, readable json (the engine loads it in tuned_utility.py and checks the feature list)
    k = len(FEATURES)
    data = {"method": method, "features": FEATURES,
            "mg": [round(float(a), 1) for a in w[:k]], "eg": [round(float(a), 1) for a in w[k:]],
            "pst_mg": None if pst is None else [[round(float(a), 1) for a in pst[0, piece * 64:(piece + 1) * 64]] for piece in range(6)],
            "pst_eg": None if pst is None else [[round(float(a), 1) for a in pst[1, piece * 64:(piece + 1) * 64]] for piece in range(6)],
            **losses}
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def plot(curves: dict, path: str):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, points in curves.items():
        points = np.array(points)
        axes[0].plot(points[:, 0], points[:, 3], label=name)
        axes[1].plot(points[:, 1], points[:, 3], label=name)
    axes[0].set_xlabel("loss evaluations (passes over the training set)")
    axes[1].set_xlabel("seconds")
    for ax in axes:
        ax.set_ylabel("validation loss (BCE)")
        ax.set_xscale("symlog", linthresh=10)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Tuning the handcrafted evaluation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def save_results(results_dir: str, summary: dict, curves: dict):
    # Merged with an earlier run: a run with only some --methods updates those methods and keeps the others
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, "eval_tuning.json")
    old = {"summary": {}, "curves": {}}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    old["summary"].update(summary)
    old["curves"].update(curves)
    with open(path, "w") as f:
        json.dump(old, f, indent=1)
    plot(old["curves"], os.path.join(results_dir, "eval_tuning.png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--methods", nargs="+", default=["gd", "hc", "sa", "gd_pst"], choices=["gd", "hc", "sa", "gd_pst"])
    parser.add_argument("--max-train", type=int, default=None, help="use only the first N training positions")
    parser.add_argument("--gd-iterations", type=int, default=1500)
    parser.add_argument("--gd-lr", type=float, default=10.0)
    parser.add_argument("--sa-budget", type=int, default=None, help="loss evaluations for sa (default: as many as hc used)")
    parser.add_argument("--pst-epochs", type=int, default=6)
    parser.add_argument("--pst-lr", type=float, default=10.0)
    parser.add_argument("--pst-batch", type=int, default=4096)
    parser.add_argument("--no-reference", action="store_true", help="skip the Combined and network reference losses")
    parser.add_argument("--out-dir", default="nn")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    # Load the three splits and compute the features once (seconds, so no cache file is needed)
    start = time.perf_counter()
    data = {}
    for split in ("train", "val", "test"):
        bitboards, cp = load_split(args.shards_dir, split, args.max_train if split == "train" else None)
        features, phase = batch_features(bitboards)
        data[split] = {"bitboards": bitboards, "x": design_matrix(features, phase), "phase": phase, "y": make_labels(cp)}
    print(f"features: train {len(data['train']['y'])}, val {len(data['val']['y'])}, test {len(data['test']['y'])} "
          f"positions, {2 * len(FEATURES)} weights ({time.perf_counter() - start:.0f} s)")

    tr, va, te = data["train"], data["val"], data["test"]
    summary = {"train_positions": len(tr["y"]), "features": FEATURES}

    # Floor: the loss of a perfect prediction (the labels are probabilities, not 0/1)
    y = te["y"].astype(np.float64).clip(1e-7, 1 - 1e-7)
    summary["floor_test"] = float(np.mean(-(y * np.log(y) + (1 - y) * np.log(1 - y))))
    summary["start_test"] = bce(te["x"] @ initial_weights().astype(np.float32), te["y"])
    print(f"floor (perfect prediction) test {summary['floor_test']:.5f}   start weights (only piece values) test {summary['start_test']:.5f}")

    if not args.no_reference:
        summary["combined"] = combined_reference(va["bitboards"], va["y"], te["bitboards"], te["y"])
        summary["network_test"] = network_reference(te["bitboards"], te["y"])
        if summary["network_test"] is not None:
            print(f"value network (nn/value_weights.npz) test {summary['network_test']:.5f}")

    curves, every = {}, 50
    hc_evaluations = None
    for method in args.methods:
        print(f"\n{method}:")
        curve = Curve(va["x"], va["y"])
        if method == "gd":
            tune_gd(tr["x"], tr["y"], curve, args.gd_iterations, args.gd_lr)
        elif method == "hc":
            _, hc_evaluations = tune_hc(tr["x"], tr["y"], curve, every)
        elif method == "sa":
            budget = args.sa_budget or hc_evaluations or 3000
            tune_sa(tr["x"], tr["y"], curve, budget, every)

        if method == "gd_pst":
            p_train, p_val, p_test = batch_pst(tr["bitboards"]), batch_pst(va["bitboards"]), batch_pst(te["bitboards"])
            (best_val, (w, pst)), points = tune_gd_pst(tr["x"], p_train, tr["phase"], tr["y"], va["x"], p_val, va["phase"], va["y"],
                                                     args.pst_epochs, args.pst_lr, args.pst_batch)
            curves[method] = points
            losses = {"train": bce(pst_forward(tr["x"], p_train, tr["phase"], w, pst), tr["y"]), "val": best_val,
                      "test": bce(pst_forward(te["x"], p_test, te["phase"], w, pst), te["y"]),
                      "seconds": points[-1][1]}
        else:
            curves[method] = curve.points
            w, pst = curve.best_w, None
            losses = {"train": bce(tr["x"] @ w.astype(np.float32), tr["y"]), "val": curve.best_val,
                      "test": bce(te["x"] @ w.astype(np.float32), te["y"]),
                      "evaluations": curve.points[-1][0], "seconds": curve.points[-1][1]}
        summary[method] = losses
        print(f"  {method}: train {losses['train']:.5f}   val {losses['val']:.5f}   test {losses['test']:.5f}   ({losses['seconds']:.0f} s)")
        save_weights(os.path.join(args.out_dir, f"eval_weights_{method}.json"), method, w, losses, pst)
        # Saved after every method, so a crash later in the run doesn't lose the curves of the methods before it
        save_results(args.results_dir, summary, curves)
    print("\nsaved results/eval_tuning.json and results/eval_tuning.png")


if __name__ == "__main__":
    main()
