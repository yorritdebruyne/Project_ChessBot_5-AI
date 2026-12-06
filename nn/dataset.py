import glob
import os

import numpy as np
import torch

from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from fiveaichess.utilities.encoding import CLIP, NUM_FEATURES, unpack


"""
dataset
-------
Positions dataset for the value network, same structure as HousesDataset in Lab 2 (data.py):
__getitem__ returns (data, targets), so the learner loop 'for data, targets in dataloader' stays the same.

Reads the shards written by build_dataset_lichess.py (data/shards/train_*.npz, val_*.npz, test_*.npz):
- X:    12 uint64 bitboards per position, from the side to move (pack() in fiveaichess/utilities/encoding.py)
- cp:   Stockfish evaluation in centipawns from the side to move (mate = +-MATE_CP)
- move: best move (from_square * 64 + to_square), for the policy network (Phase 4)
The label is made here from cp (D2), so linear and sigmoid can be compared without rebuilding the shards.
target = "value" (default): label from cp; target = "policy": the best move as class index (Phase 4),
so both networks read the same shards with the same class.
The split is already made in build_dataset_lichess.py (fixed, via a hash of the FEN), so no random_split here.

Batched unpacking (model selection): batch_loader() gives __getitem__ a whole batch of indices at once,
so unpack runs once per batch instead of 512 times (one numpy call instead of 512 small ones).
"""

# sigmoid(cp / CP_SCALE): +400 cp (about a rook less a pawn up) -> 0.73, +1000 cp -> 0.92
CP_SCALE = 400


def cp_to_label(cp: np.ndarray, label: str) -> np.ndarray:
    # Score for the side to move between 0 and 1, so BCEWithLogitsLoss (logistic regression, L4)
    # and the 0.5 threshold for the accuracy stay the same for both labels
    cp = cp.astype(np.float32)
    if label == "sigmoid":
        # Default (D2): a win probability (L9); only mates (+-MATE_CP, 11.7% of our Lichess sample) become 0 or 1
        return 1 / (1 + np.exp(-cp / CP_SCALE))
    if label == "linear":
        # Comparison for the report: clipped to [-CLIP, CLIP], then [-1, 1] -> [0, 1]
        return (np.clip(cp, -CLIP, CLIP) / CLIP + 1) / 2
    raise ValueError(f"unknown label: {label}")


class PositionsDataset(Dataset):
    def __init__(self, shards_dir: str, split: str, label: str = "sigmoid", target: str = "value"):
        # split = "train", "val" or "test" (the shard names written by build_dataset_lichess.py)
        paths = sorted(glob.glob(os.path.join(shards_dir, split + "_*.npz")))
        if not paths:
            raise FileNotFoundError(f"no {split} shards in {shards_dir}")

        # Read the sizes first, then fill one array shard by shard (05/12):
        # np.concatenate needs the memory twice (all shards + the result), with 29M positions ~2.8 GB extra
        # (np.load on an .npz only unpacks the array that is asked for, so reading "cp" is cheap)
        sizes = [len(np.load(path)["cp"]) for path in paths]
        total = sum(sizes)

        # Kept as 12 uint64 bitboards per position (96 bytes): 5M positions ~ 480 MB instead of 15 GB as 768 floats
        self.data = np.empty((total, 12), dtype=np.uint64)
        self.cp = np.empty(total, dtype=np.int16)
        # Best moves are loaded already, the policy network (Phase 4) uses them as class labels
        # Kept as uint16 (from * 64 + to < 4096), converted per batch later instead of 4x the memory as int64
        self.moves = np.empty(total, dtype=np.uint16)

        start = 0
        for path, size in zip(paths, sizes):
            arrays = np.load(path)
            self.data[start:start + size] = arrays["X"]
            self.cp[start:start + size] = arrays["cp"]
            self.moves[start:start + size] = arrays["move"]
            start += size

        self.targets = torch.from_numpy(cp_to_label(self.cp, label)).float()
        self.target = target

    def __len__(self):
        return len(self.cp)

    def __getitem__(self, idx):
        # idx = one index, or a list of indices (a whole batch, see batch_loader)
        # Only the batch in use exists as 768 floats in memory
        # unpack() flattens all bits, so reshape gives one row of 768 features per position
        # (same unpack as nn_utility.py, so training and playing keep the same input)
        features = unpack(self.data[idx]).reshape(-1, NUM_FEATURES)
        features = torch.from_numpy(features).float()

        if np.ndim(idx) == 0:
            # One position: (768,) as before, so a normal DataLoader still works
            features = features[0]

        if self.target == "policy":
            # Class index for CrossEntropyLoss (int64), converted per batch so self.moves stays uint16
            return features, torch.from_numpy(np.asarray(self.moves[idx], dtype=np.int64))

        return features, self.targets[idx]


def batch_loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    # The sampler gives whole batches of indices, so __getitem__ unpacks one batch at once
    # batch_size=None turns off the automatic batching of the DataLoader (the batch is already made)
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset=dataset, sampler=BatchSampler(sampler, batch_size, drop_last=False), batch_size=None)
