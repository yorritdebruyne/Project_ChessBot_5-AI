import math
import os
import time
import argparse
import torch

from nn.dataset import PositionsDataset, batch_loader
from nn.model import ValueNetwork
from nn.learners import ValueLearner
from nn.utilities import plot_training_process


"""
train_value
-----------
Trains the value network, same structure as run_classification.py in Lab 2.
Data: the Lichess sample (Stockfish evaluations), shards written by build_dataset_lichess.py.
Labels = score for the side to move between 0 and 1 (see dataset.py).

Run from the project root: python -m nn.train_value
Model selection from the command line (overrides the parameters below), e.g.:
    python -m nn.train_value --hidden1 256 --hidden2 64
    python -m nn.train_value --weight-decay 1e-4
    python -m nn.train_value --label linear
    python -m nn.train_value --hidden1 256 --hidden2 64 --shards-dir data/shards_10

Every run writes its own files (name from the model selection parameters), so runs don't overwrite each other
and the engine keeps using nn/value_weights.npz until we copy a better run over it ourselves.
"""

## PARAMETERS

random_seed = 1

shards_dir = "data/shards"
# More data than Kasparov -> fewer epochs needed and a bigger batch size is fine (e.g. epochs = 5, batch_size_train = 1024)

batch_size_train = 512
batch_size_test = 4096

# The 30 epoch run had its best validation loss at epoch 11 -> 12 is enough
epochs = 12

learning_rate = 0.001

# Model selection (L4): v1 = 128, 32, weight_decay 0, sigmoid
hidden1 = 128
hidden2 = 32
weight_decay = 0  # compare 0 vs 1e-4
label = "sigmoid"  # "sigmoid" or "linear" (see dataset.py)

# Optional command line overrides of the model selection parameters above,
# so several runs can be queued in one command (the values above stay the defaults)
parser = argparse.ArgumentParser()
parser.add_argument("--hidden1", type=int, default=hidden1)
parser.add_argument("--hidden2", type=int, default=hidden2)
parser.add_argument("--weight-decay", type=float, default=weight_decay)
parser.add_argument("--label", choices=["sigmoid", "linear"], default=label)
parser.add_argument("--epochs", type=int, default=epochs)
parser.add_argument("--shards-dir", default=shards_dir)
args = parser.parse_args()

hidden1 = args.hidden1
hidden2 = args.hidden2
weight_decay = args.weight_decay
label = args.label
epochs = args.epochs
shards_dir = args.shards_dir

# Run name from the parameters above, so we can't forget to rename (e.g. h128-32_wd0_sigmoid)
run_name = f"h{hidden1}-{hidden2}_wd{weight_decay:g}_{label}"
# Other data than data/shards: the data folder goes in the name too (e.g. h256-64_wd0_sigmoid_shards_10),
# otherwise the run would overwrite the weights of the same network on the old data
if os.path.normpath(shards_dir) != os.path.normpath("data/shards"):
    run_name += "_" + os.path.basename(os.path.normpath(shards_dir))

weights_path = f"nn/value_weights_{run_name}.npz"
plot_path = f"results/value_training_{run_name}.png"

## INITIALISATION

# Manually set seeds for random number generators -> ensures reproducibility of results

torch.manual_seed(random_seed)

## HARDWARE ACCELERATION

# The network is small: CPU is fast enough, and the engine also runs it on the CPU
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

print("device:", device)
print("run:", run_name)
print()

## DATA

train_dataset = PositionsDataset(shards_dir, "train", label)
valid_dataset = PositionsDataset(shards_dir, "val", label)
test_dataset = PositionsDataset(shards_dir, "test", label)

print("train positions:", len(train_dataset))
print("valid positions:", len(valid_dataset))
print("test positions:", len(test_dataset))
print()

# Already split in build_dataset_lichess.py (fixed split via a hash of the FEN), so no random_split here
# batch_loader instead of DataLoader: one unpack per batch instead of per position (see dataset.py)
train_dataloader = batch_loader(train_dataset, batch_size_train, shuffle=True)
valid_dataloader = batch_loader(valid_dataset, batch_size_test, shuffle=False)
test_dataloader = batch_loader(test_dataset, batch_size_test, shuffle=False)

## MODEL DEFINITION

# Create an instance of the model
model = ValueNetwork(hidden1, hidden2)

# Define the loss function: one output (logit) with a target between 0 and 1 -> binary cross-entropy
criterion = torch.nn.BCEWithLogitsLoss()

# Define our optimizer: Adam needs a much lower learning rate than SGD
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
print("neural network architecture:")
print()
print(model)
print()

learner = ValueLearner(model, criterion, optimizer)

## BASELINE

# Loss of always predicting the mean label of the training set: the network has to beat this clearly,
# otherwise it only learned the label distribution
mean_target = train_dataset.targets.mean().item()
# Logit of the mean label: the same prediction for every position, without looking at the board
logit = math.log(mean_target / (1 - mean_target))
baseline_loss = criterion(torch.full_like(test_dataset.targets, logit), test_dataset.targets).item()

print(f"baseline (predict mean {mean_target:.3f}):\ttest loss = {baseline_loss:.4f}")
print()

## TRAIN MODEL

train_start = time.time()
train_losses, valid_losses, valid_accuracies = learner.train(train_dataloader, valid_dataloader, epochs, device)
train_time = time.time() - train_start

# Time per epoch: to measure the gain of batched unpacking (v1 without it: ~55 s per epoch)
print(f"training time: {train_time / 60:.1f} min ({train_time / epochs:.0f} s per epoch)")
print()

min_valid_loss = min(valid_losses)
min_valid_loss_index = valid_losses.index(min_valid_loss)
min_valid_accuracy = valid_accuracies[min_valid_loss_index]

print(f"train results:\tvalid loss = {min_valid_loss:.4f}\tvalid accuracy = {100 * min_valid_accuracy:.2f}% (epoch {min_valid_loss_index + 1})")
print()

# plot the training loss versus the validation loss (saved for the report)
plot_training_process(train_losses, valid_losses, plot_path)

## TESTING

# load the best version of the model parameters
learner.load("leader")

test_loss, test_accuracy = learner.test(test_dataloader, device)

print(f"test results:\ttest loss = {test_loss:.4f}\ttest accuracy = {100 * test_accuracy:.2f}%")
print()

## EXPORT

# numpy weights for nn_utility.py (Phase 3c)
learner.export_weights(weights_path)
print("saved", weights_path)
