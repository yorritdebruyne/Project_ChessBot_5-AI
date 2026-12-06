import os
import argparse

import numpy as np
import torch

from nn.dataset import PositionsDataset, batch_loader
from nn.learners import ValueLearner
from nn.model import ValueNetwork


"""
AI-assisted (Claude), test tooling, not part of the engine

Evaluates several value networks on exactly the same test positions (model selection, L4)

The training logs each report the test loss on the test set of their own data folder: data/shards (29 415 positions)
or data/shards_10 (292 856 positions, a bigger sample of the same kind). This script tests every network on both
test sets, so the 2x2 (model size x data size) compares on the same positions.

Same numbers as in train_value.py: ValueLearner.test (BCEWithLogitsLoss, accuracy on clear positions).
Per test set also the baseline (always predict the mean) and the floor (perfect prediction: the loss when the
output equals the target, > 0 because the targets are between 0 and 1), and the share of the reducible loss
(baseline - floor) that each network removes.

Usage: python -m scripts.eval_value
       python -m scripts.eval_value --weights nn/value_weights.npz --shards-dirs data/shards
"""

DEFAULT_WEIGHTS = [
    "nn/value_weights_h128-32_v1.npz",                     # v1: 128-32 on 2.9M positions
    "nn/value_weights_h256-64_wd0_sigmoid.npz",            # v2: 256-64 on 2.9M positions
    "nn/value_weights_h128-32_wd0_sigmoid_shards_10.npz",  # 128-32 on 29M positions
    "nn/value_weights_h256-64_wd0_sigmoid_shards_10.npz",  # 256-64 on 29M positions
]


def load_network(weights_path: str) -> ValueNetwork:
    # The hidden sizes follow from the shapes in the npz: fc1.weight (hidden1, 768), fc2.weight (hidden2, hidden1)
    npz = np.load(weights_path)
    model = ValueNetwork(npz["fc1.weight"].shape[0], npz["fc2.weight"].shape[0])
    model.load_state_dict({key: torch.from_numpy(npz[key]) for key in npz.files})
    return model


def main(args):
    criterion = torch.nn.BCEWithLogitsLoss()
    device = torch.device("cpu")

    for shards_dir in args.shards_dirs:
        test_dataset = PositionsDataset(shards_dir, "test")
        test_dataloader = batch_loader(test_dataset, args.batch_size, shuffle=False)
        targets = test_dataset.targets

        # Baseline: always predict the mean target (same as train_value.py)
        mean_target = targets.mean().item()
        logit = np.log(mean_target / (1 - mean_target))
        baseline_loss = criterion(torch.full_like(targets, logit), targets).item()

        # Floor: perfect prediction, the output equals the target (= the mean entropy of the targets)
        clipped = targets.clamp(1e-7, 1 - 1e-7)
        floor_loss = criterion(torch.log(clipped / (1 - clipped)), targets).item()

        print(f"test set {shards_dir}: {len(test_dataset)} positions, baseline {baseline_loss:.4f}, floor {floor_loss:.4f}")

        for weights_path in args.weights:
            if not os.path.exists(weights_path):
                print(f"   {weights_path}: not found, skipped")
                continue

            learner = ValueLearner(load_network(weights_path), criterion, None)
            test_loss, test_accuracy = learner.test(test_dataloader, device)

            # Share of the loss that can be removed at all (baseline -> floor) that this network removes
            reduced = (baseline_loss - test_loss) / (baseline_loss - floor_loss)

            print(f"   {os.path.basename(weights_path):<50} test loss = {test_loss:.4f}\taccuracy = {100 * test_accuracy:.2f}%\treducible loss removed = {100 * reduced:.1f}%")

        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", nargs="+", default=DEFAULT_WEIGHTS)
    parser.add_argument("--shards-dirs", nargs="+", default=["data/shards", "data/shards_10"])
    parser.add_argument("--batch-size", type=int, default=4096)
    main(parser.parse_args())
