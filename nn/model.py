import torch

from fiveaichess.utilities.encoding import NUM_FEATURES


"""
model
-----
The networks, same structure as models.py in Lab 2.
ValueNetwork: 768 -> 128 -> 32 -> 1, the logit of the score for the side to move
(between 0 and 1 after the sigmoid, the engine flips it to white's view).
PolicyNetwork (Phase 4): 768 -> hidden -> 4096 logits, one per move from_square * 64 + to_square
(the same number as the label in the shards), so a classification like MNIST in Lab 2.
"""

# Number of move classes: every (from_square, to_square) pair, 64 * 64
NUM_MOVES = 64 * 64


class ValueNetwork(torch.nn.Module):
    def __init__(self, hidden1: int = 128, hidden2: int = 32):
        super().__init__()
        # Hidden sizes as arguments: model selection (L4) only changes the constructor call
        # Small on purpose: the search evaluates every leaf with this network

        self.fc1 = torch.nn.Linear(NUM_FEATURES, hidden1)
        self.fc2 = torch.nn.Linear(hidden1, hidden2)
        self.fc3 = torch.nn.Linear(hidden2, 1)

    def forward(self, x: torch.Tensor):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x.squeeze(1) # Shape (batch, 1) -> (batch,), same shape as the targets

class PolicyNetwork(torch.nn.Module):
    def __init__(self, hidden: int = 256, head: str = "full"):
        super().__init__()
        # head = "full": one output per (from, to) pair, 256 * 4096 weights in the last layer
        # head = "fromto": 64 from-square + 64 to-square outputs, move score = from_logit + to_logit (the plan's idea)
        # Both give 4096 logits, so the loss, the accuracy and the engine code are the same for both heads
        self.head = head

        self.fc1 = torch.nn.Linear(NUM_FEATURES, hidden)
        if head == "full":
            self.fc2 = torch.nn.Linear(hidden, NUM_MOVES)
        elif head == "fromto":
            self.fc2 = torch.nn.Linear(hidden, 64 + 64)
        else:
            raise ValueError(f"unknown head: {head}")

    def forward(self, x: torch.Tensor):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        if self.head == "fromto":
            # (batch, 64, 1) + (batch, 1, 64) -> (batch, 64, 64): logit[from, to] = from_logit + to_logit
            # reshape -> (batch, 4096) with index from * 64 + to, the same index as the label
            x = (x[:, :64, None] + x[:, None, 64:]).reshape(-1, NUM_MOVES)
        return x # Shape (batch, 4096): logits, CrossEntropyLoss does the softmax
