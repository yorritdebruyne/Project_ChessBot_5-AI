import math
import os
import time
import argparse
import numpy as np
import torch

from nn.dataset import PositionsDataset, batch_loader
from nn.model import NUM_MOVES, PolicyNetwork
from nn.learners import PolicyLearner
from nn.utilities import plot_training_process


"""
train_policy
------------
Trains the policy network (Phase 4), same structure as train_value.py / run_classification.py in Lab 2.
Data: the same shards as the value network; the label is Stockfish's best move (from_square * 64 + to_square,
mirrored like the board), stored by build_dataset_lichess.py only for quiet positions whose best move is not a capture.
So the network learns to predict the best QUIET move; captures stay ordered by the search (MVV-LVA).

Run from the project root: python -m nn.train_policy
Model selection from the command line (overrides the parameters below), e.g.:
    python -m nn.train_policy --head fromto
    python -m nn.train_policy --hidden 512

Every run writes its own files (name from the parameters), the engine uses nn/policy_weights.npz
only after we copy the chosen run over it ourselves (same as the value network).
"""

## PARAMETERS

random_seed = 1

shards_dir = "data/shards"

batch_size_train = 512
batch_size_test = 4096

# Unknown how fast it overfits: the leader checkpoint (lowest validation loss) is used, so a few extra epochs cost only time
epochs = 10

learning_rate = 0.001

# Model selection (L4): output layer "full" (4096 outputs) or "fromto" (64 + 64, the plan's idea), size of the hidden layer
head = "full"
hidden = 256
weight_decay = 0

# Optional command line overrides of the parameters above (the values above stay the defaults)
parser = argparse.ArgumentParser()
parser.add_argument("--head", choices=["full", "fromto"], default=head)
parser.add_argument("--hidden", type=int, default=hidden)
parser.add_argument("--weight-decay", type=float, default=weight_decay)
parser.add_argument("--epochs", type=int, default=epochs)
parser.add_argument("--shards-dir", default=shards_dir)
args = parser.parse_args()

head = args.head
hidden = args.hidden
weight_decay = args.weight_decay
epochs = args.epochs
shards_dir = args.shards_dir

# Run name from the parameters above (e.g. full_h256_wd0), + the data folder when it isn't data/shards
run_name = f"{head}_h{hidden}_wd{weight_decay:g}"
if os.path.normpath(shards_dir) != os.path.normpath("data/shards"):
    run_name += "_" + os.path.basename(os.path.normpath(shards_dir))

weights_path = f"nn/policy_weights_{run_name}.npz"
plot_path = f"results/policy_training_{run_name}.png"

## INITIALISATION

# Manually set seeds for random number generators -> ensures reproducibility of results

torch.manual_seed(random_seed)

## HARDWARE ACCELERATION

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

print("device:", device)
print("run:", run_name)
print()

## DATA

# target="policy": the dataset gives the best move as class index instead of the value label
train_dataset = PositionsDataset(shards_dir, "train", target="policy")
valid_dataset = PositionsDataset(shards_dir, "val", target="policy")
test_dataset = PositionsDataset(shards_dir, "test", target="policy")

print("train positions:", len(train_dataset))
print("valid positions:", len(valid_dataset))
print("test positions:", len(test_dataset))
print()

# Already split in build_dataset_lichess.py (fixed split via a hash of the FEN), so no random_split here
train_dataloader = batch_loader(train_dataset, batch_size_train, shuffle=True)
valid_dataloader = batch_loader(valid_dataset, batch_size_test, shuffle=False)
test_dataloader = batch_loader(test_dataset, batch_size_test, shuffle=False)

## MODEL DEFINITION

# Create an instance of the model
model = PolicyNetwork(hidden, head)

# Define the loss function: one class out of 4096 -> cross-entropy (softmax inside), like MNIST in Lab 2
criterion = torch.nn.CrossEntropyLoss()

# Define our optimizer: Adam, same settings as the value network
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
print("neural network architecture:")
print()
print(model)
print()

learner = PolicyLearner(model, criterion, optimizer)

## BASELINE

# Always predict how often each move is the best move in the training set, without looking at the board:
# the network has to beat this clearly, otherwise it only learned which moves are common (e.g. castling, h3)
counts = np.bincount(train_dataset.moves, minlength=NUM_MOVES) + 1  # +1: a move that never occurs gets a small chance, no log(0)
log_prior = np.log(counts / counts.sum())
baseline_loss = -log_prior[test_dataset.moves].mean()
baseline_top1 = (test_dataset.moves == counts.argmax()).mean()

print(f"baseline (move frequencies):\ttest loss = {baseline_loss:.4f}\ttest top-1 = {100 * baseline_top1:.2f}%")
print(f"uniform over 4096 moves:\ttest loss = {math.log(NUM_MOVES):.4f}")
print()

## TRAIN MODEL

train_start = time.time()
train_losses, valid_losses, valid_top1s, valid_top3s = learner.train(train_dataloader, valid_dataloader, epochs, device)
train_time = time.time() - train_start

print(f"training time: {train_time / 60:.1f} min ({train_time / epochs:.0f} s per epoch)")
print()

min_valid_loss = min(valid_losses)
min_valid_loss_index = valid_losses.index(min_valid_loss)

print(f"train results:\tvalid loss = {min_valid_loss:.4f}\tvalid top-1 = {100 * valid_top1s[min_valid_loss_index]:.2f}%\tvalid top-3 = {100 * valid_top3s[min_valid_loss_index]:.2f}% (epoch {min_valid_loss_index + 1})")
print()

# plot the training loss versus the validation loss (saved for the report)
plot_training_process(train_losses, valid_losses, plot_path)

## TESTING

# load the best version of the model parameters
learner.load("leader")

test_loss, test_top1, test_top3 = learner.test(test_dataloader, device)

print(f"test results:\ttest loss = {test_loss:.4f}\ttest top-1 = {100 * test_top1:.2f}%\ttest top-3 = {100 * test_top3:.2f}%")
print("(top-1/top-3 over all 4096 moves; among the legal moves: python -m scripts.check_policy)")
print()

## EXPORT

# numpy weights for nn_policy.py (fc1.weight, fc1.bias, fc2.weight, fc2.bias) + the head, so the engine knows how to read fc2
learner.export_weights(weights_path, head=np.array(head))
print("saved", weights_path)
