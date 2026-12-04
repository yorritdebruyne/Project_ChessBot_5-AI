# Report notes

Words, not numbers: why we chose something, which lecture it comes from, what surprised us, what didn't work.
The numbers are in results.md.

## Phase 0 - Baseline (20/11)

- We started from last year's engine instead of from scratch: the minimax + alpha-beta structure (MAX/MIN branches, L8) was correct, it lacked the AI part. The baseline shows where we start: 27/50 tactics, score 10% vs Stockfish skill 0.
- Symmetry test (mirrored positions give the opposite evaluation and the mirrored move) passed, so the difference between white (0/10) and black (2/10) in the baseline match was chance, not a bug in the MAX/MIN branches.

## Phase 3 - Value network data (28/11)

- Data: Lichess evaluation database (Stockfish evaluations of positions played on Lichess) instead of labelling positions ourselves with Stockfish. Why: millions of evaluations at high depth are already there, labelling ourselves would take days of computer time.
- Kasparov.pgn (game results as labels) is paused. The first test (27/11) overfitted from epoch 1: with ~1 700 training games the network recognises the games instead of learning chess, and the validation loss never beat predicting the mean. Game results are noisy labels (an early position of a won game isn't winning); DeepChess needed millions of positions for this. Kept for a noisy vs. clean label comparison later (L4).
- Encoding from the side to move (board mirrored when black is to move, NNUE convention): the network learns "good for the side to move" once, instead of separately for white and for black. The engine flips the value when black is to move, because MinimaxAgent scores from white's view.
- Sample: every 100th line of the whole file instead of the first lines, so the sample is spread over the whole database.
- Quiet positions only (not in check, best move is no capture): in the middle of a capture sequence the score swings, so it's a bad label. Same reason as quiescence search (L8, horizon effect). This removed ~27% of the positions.
- The shards store raw centipawns, the label is made in dataset.py: linear vs. sigmoid can be compared without rebuilding the data. Default label sigmoid(cp / 400): a win probability (L9) between 0 and 1 that fits the cross-entropy loss (logistic regression, L4).
- Split 98/1/1 per position (fixed via a hash of the FEN) instead of by game: in the Lichess database every position appears only once, from millions of different games, so there are hardly any near-copies between train and test. 1% is still ~29 000 positions, enough for a reliable number.
- The best move (first move of Stockfish's variation) is stored too, for the policy network (Phase 4), so no second pass over the 20 GB file is needed.
- Surprise: Lichess writes castling as "king takes rook" (e1h1), python-chess generates e1g1. Without converting, the policy network would learn other moves than the engine asks about.
- 11.7% of the positions are mates: label exactly 0 or 1 even with the sigmoid.

## Phase 3b - Value network v1 (28/11)

- Loss: binary cross-entropy (BCEWithLogitsLoss) instead of CrossEntropyLoss: one output (the score for the side to move) with a soft target between 0 and 1 = logistic regression (L4). CrossEntropyLoss comes back for the W/D/L head (3 classes) and the policy network (4096 move classes), like MNIST in Lab 2.
- The loss can't go to 0 with soft labels: a perfect prediction still has a loss of 0.563 on the test set (entropy of the labels). Comparing with the baseline (always predict the mean, 0.6923) and this floor gives a clearer picture than the loss alone: v1 removes 69% of the reducible loss.
- Accuracy is only measured on clear positions (|cp| > ~80, 54% of the test set): in a balanced position there's no right side of 0.5. 89.5% on the test set.
- CPU is enough: the network is small (~100k weights), so a GPU would only speed up half of the work; loading the data (unpacking the bitboards) takes about as long as the training math. One epoch on 2.87M positions takes ~1.2 min on a laptop CPU.
- Train and validation loss stay close (0.6013 vs 0.6031 after 5 epochs): no overfitting with 2.87M positions and ~100k weights, unlike the Kasparov test (1 700 games).
- 30 epochs instead of 5 (28/11): the validation loss is lowest at epoch 11 (0.6025) and then slowly rises while the training loss keeps falling: the network starts to memorise the training positions (overfitting, L4). Early stopping via the "leader" checkpoint (lowest validation loss, same as in Lab 2) keeps epoch 11. The test loss is the same as after 5 epochs (0.6037 vs 0.6035), so more epochs don't help: this small network (128-32) has learned what it can from this data. Next step is model selection (bigger hidden layers, weight decay) instead of training longer.
- The model is chosen on the validation loss, not on the test loss: the test set is only used once at the end, otherwise the test number would be optimistic too.

## Search - iterative deepening (04/12)

- Iterative deepening (Maarten, L2/L8) searches depth 1 and 2 again before depth 3, so bench needs 18% more nodes than without it (86 175 vs 72 811). That's the price for always having the best move of the last finished depth when the time runs out, and the best move of the previous iteration is searched first, which makes alpha-beta prune more. The stored iterations (depth, move, score, nodes) are the input for the think controller (Phase 5).
- This bench (CombinedUtility, 6 598 nodes/s) is the reference for the value network in Phase 3c: same search, only the utility changes.

## Phase 3c - Value network in the engine (04/12)

- NNUtility is a new Utility next to CombinedUtility: the agent only calls board_value(board), so the network replaces the whole handcrafted sum without changing the search. That makes the comparison fair (same search, only the evaluation changes) and gives the ablation later.
- Inference in numpy instead of torch: torch has a fixed overhead per call, and the search evaluates one position at a time at every leaf.
- First layer = sum of the rows of w1 for the active features (at most 32, one per piece) instead of a 768 x 128 matrix product: same result, ~24x less work. This is the idea behind NNUE (Stockfish, state of the art); the next step would be updating this sum on push/pop instead of recomputing it.
- active_features reuses pack() + unpack() from training (np.flatnonzero on the 768 features): the engine sees exactly the same input as the training, so there is no second place for an encoding mistake. Faster than a Python loop over the bitboards (13 vs 18 us per position).
- Output scale: the label was sigmoid(cp / 400), so the logit is cp / 400 and 4 * logit is in pawns, the same scale as MaterialUtility and the "score cp" output of the agent. Clipped at +-30 pawns, so an evaluation can never come near the mate score of the search (100 000); mates were +-10 000 cp in the data, so the network can give very large values.
- The network scores for the side to move, board_value flips the sign when black is to move (minimax: white = MAX).
- Check against the torch network: max logit difference 1.9e-06 over 2 000 positions (float rounding), so the numpy forward pass and the encoding are correct. The symmetry test passes too, but for the network it mostly tests the sign flip: because of the side-to-move encoding a mirrored position gives exactly the same input, so it is symmetric by construction (weaker test than for the handcrafted evaluation).
- board_value alone: ~31 000 evals/s on the laptop (32 us per position), the whole CombinedUtility search ran at ~6 600 nodes/s.
- Bench (same search, depth 3): the network is 1.84x faster per node than CombinedUtility (12 172 vs 6 598 nodes/s). CombinedUtility generates the legal moves for both sides at every leaf for mobility, the network only adds at most 32 rows and does two small matrix products. The search visits 36% more nodes with the network (117 297 vs 86 175): another evaluation gives other scores, so alpha-beta prunes differently (most of the difference is position 5, 64 909 nodes). Net: 26% less time for the same depth.
- Tactics (same commit, same search): both 32/50, but the network needs 25 s instead of 54 s. They don't solve the same puzzles: 28 by both, 4 only by the network and 4 only by CombinedUtility. So the network is not simply better or worse at tactics, it judges the quiet end positions of the search differently. That fits the training data: only quiet positions, so tactics are mainly the job of the search (quiescence).
- Match NN vs CombinedUtility (same search, both depth 3, 20 games, colours alternated): +10 =9 -1, score 72%, about +168 Elo. Both sides reach the same depth, so this measures the quality of the evaluation alone, not the speed advantage: the network judges the end positions of the search better. It scores the same with white and black (+5 each), so it is not a colour effect. 20 games is a small sample (the Elo number has a wide margin), but one loss in 20 is a clear signal. Still to measure: the same match with a fixed time per move, where the 1.84x faster network can also search deeper.
