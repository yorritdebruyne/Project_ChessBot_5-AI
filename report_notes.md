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
- Match NN vs CombinedUtility with a fixed time (1 s per move, 04/12, bd2511a with Maarten's new search): +9 =11 -0, again 72% (~+168 Elo), but now without a single loss. Same score as at fixed depth, so the network's speed (1.84x more nodes per second) did not add a measurable amount on top of the better evaluation in 20 games: at 1 s per move both sides probably reach about the same depth, one extra ply needs ~3-5x more nodes, not 1.84x. More draws (11 vs 9): both sides play more solidly with the new search (repetition = draw). 20 games remain a small sample.
- Whole engine vs Stockfish skill 0 (05/12, bd2511a: network + Maarten's search, 1 s per move): +15 =5 -0, 88%, about +338 Elo, against +1 =2 -17 (about -382) for last year's engine. From losing almost every game to not losing one: roughly 700 Elo of progress against the same opponent. Not a clean comparison of one technique: the baseline played at depth 3 with 5 s per move and the old search, this run has the new search (quiescence, iterative deepening, move ordering, mate/draw handling) and the network together. The ablation (same match with --utility combined) splits the gain between search and evaluation. Skill 0 is now too weak to measure us well (88% is close to the ceiling, the Elo estimate gets unreliable near 100%): next measurement against a stronger, calibrated opponent (Stockfish UCI_Elo).
- Elo estimate (05/12): 40 games against Stockfish with UCI_Elo 1800 (both 1 s per move): 25% -> -191, so our engine is about 1610 Elo (95% margin about 1510-1690). Elo difference D = -400 * log10(1 / score - 1); the margin comes from the spread of the game scores (+-2 standard errors). Caveats: UCI_Elo is calibrated by Stockfish at longer time controls, so the absolute number is an approximation; the result depends on the hardware (1 s per move on another laptop gives another depth). Maarten's adaptive script (raises or lowers Stockfish's Elo after every win or loss) gave about 1816 with 5 s per move for our engine over 300 games (on his laptop). An Elo always belongs to a time control: with 5 s the search goes deeper, so ~1610 at 1 s and ~1816 at 5 s can both be true, and together they show that the engine gets stronger with more thinking time (link to Phase 5). Still to check: how much time Stockfish gets in his script (if less than ours, it plays below its UCI_Elo and our number is too high).


## Phase 3 - Model selection (05/12)

- Batched unpacking: the DataLoader now hands a whole batch of indices to the dataset, so the bitboards of 512 positions are unpacked in one numpy call instead of 512 small ones. One epoch of 128-32 went from ~55 s to 18-29 s. On 28/11 we saw that loading the data took about as long as the training math; this removed most of that cost.
- Diagnosis first (L4, bias-variance): after the 30-epoch run of v1 the training loss stopped at 0.594 while the floor is 0.563, and the overfitting was small (+0.003). So the main problem was bias (the network is too simple), not variance. Prediction before the runs: a bigger network should help, weight decay should not.
- 256-64 (4x more weights in the first layer): the training loss goes lower than v1 (0.5919 vs 0.5939), so less bias, but the best validation loss now comes at epoch 6 instead of 11 and the gap between training and validation loss grows faster: more capacity means more variance. Test loss 0.6026 vs 0.6037 (69.4% vs 68.5% of the reducible loss): a small gain. Width alone is not the bottleneck; to use the extra capacity, the bigger network would need more data. Both sides of the bias-variance trade-off show up in one run.
- Weight decay 1e-4 (L2 regularization via Adam's weight_decay): training and validation loss are now equal (no overfitting at all), but both are higher than v1 (test 0.6079): the penalty lowers the variance, which was not our problem, and raises the bias, which was. This is what we predicted, so it confirms the diagnosis. Not used further.
- Linear label (clipped cp scaled to [0, 1]) instead of sigmoid(cp / 400): its loss can't be compared with the sigmoid runs because the targets are different, and its accuracy is measured on a slightly different set of clear positions (|cp| > 100 instead of ~80). So the label choice is decided by playing: a match against v1 with the same search.
- The model is chosen on the validation loss, but for the engine a better loss isn't enough: a bigger network costs time per evaluation, so fewer nodes per second. That's why every candidate is judged by evals/s and by a match against v1 with a fixed time per move, where speed and quality both count.
- Speed of 256-64 in the engine: 26 703 evals/s vs 31 407 for v1, only 15% slower although layers 2 and 3 do ~4x more multiplications. Most of the time per evaluation is building the input (pack + unpack) and Python overhead, not the matrix products. So in our engine a bigger network costs little search speed; the input encoding is the real cost (an incremental first layer as in NNUE would attack that part).
- Match 256-64 vs v1 (same search, 1 s per move, 20 games): +6 =11 -3, 57.5% (+53 Elo). The better loss and the small speed cost (-15%) roughly cancel into a small plus, but with 20 games the 95% margin runs from about -53 to +168 Elo, so this is not yet proof. Rule we set beforehand: a new network only replaces v1 when it clearly wins (about 60% or more); when it's close, play 20 more games. The extra 20 games use 10 new openings (match.py --first-opening 10): both agents are deterministic apart from timing, so replaying the same openings and colours would partly repeat the same games and make the result look more certain than it is.
- Match linear label vs v1 (same settings): +3 =10 -7, 40% (-70 Elo, margin about -196 to +39). Not better, so we keep the sigmoid label. Reasons it fits our engine better: the sigmoid is a win probability (L9) that also matches the planned W/D/L head, and it keeps the network's scale in pawns (4 * logit) without a conversion; the linear label treats everything above 10 pawns (including mates) as equal. The engine could play the linear network without changes because the search only compares scores (only the mate scores are fixed numbers), but its printed scores would be on another scale.
- 20 more games 256-64 vs v1 on 10 new openings: +6 =12 -2 (60%). Together 40 games: +12 =23 -5, 58.75%, about +61 Elo (95% margin about -9 to +137). Both halves are positive on different openings (57.5% and 60%), and the bigger network scores more than half with both colours, so the gain is consistent; the margin only just touches 0, so the honest summary is "probably +30 to +90 Elo, at worst about equal". Decision: 256-64 becomes the engine's network (v2), v1 stays available as a file. Model selection result for the report: a 4x bigger first layer lowers the test loss only a little (0.6037 -> 0.6026) and costs 15% speed, but still wins about 60 Elo; weight decay and the linear label did not help.


## Phase 4 - Policy network: design (05/12)

- Goal (professor: "replace a heuristic in the search with a neural network"): alpha-beta prunes more when the best move is tried first (L8: O(b^(m/2)) with perfect order). The history heuristic is a hand-made guess of "moves that were good before"; the policy network learns that guess from 2.9M Stockfish best moves instead.
- What it learns: the shards only store the best move for quiet positions whose best move is not a capture (the value network's data filter). So the network predicts the best QUIET move, and that is exactly the part of the move list where our ordering is weakest: captures already have a good order (MVV-LVA), quiet moves were only ordered by killers/history and "checks first". Captures stay first; the network only reorders the quiet moves.
- Output layer, two options (model selection, L4): "full" = 4 096 outputs, one per (from, to) pair, the same index as the label, so it is the MNIST classification of Lab 2 with 4 096 classes and cross-entropy. "fromto" = 64 + 64 outputs and score = from_logit + to_logit (the plan's original idea): 30x fewer weights in the last layer, but it can't express that a move is good because of the combination of from and to square (Nf3 and Bf3 share their to-square score). Both give 4 096 logits, so the loss, the metrics and the engine code are the same; we train both and compare.
- Cost in the engine: the network only computes the outputs of the asked moves (~29 rows of the last layer instead of 4 096), so the full head is not slower in the search. One call costs about as much as one value evaluation (~32 us, mostly pack/unpack again). It is only called at nodes with remaining depth >= 2 (and at the root): near the leaves there are many nodes and little to gain, higher up there are few nodes and every pruned subtree is big.
- In order_moves: captures (MVV-LVA) -> promotions -> quiet moves sorted by (killer, policy score). Killers stay in front because they are refutations found in this search for this exact position, which the network can't know. The policy replaces both the history table and the separate "checks first" group (the network also scores checking moves, and we no longer need a push/pop per move to find checks). policy=None gives the old order, so the effect can be measured one-to-one (ablation).
- How we measure (plan): (1) top-1/top-3 among the legal quiet moves on the test set vs the handcrafted order and a random order (scripts/check_policy.py; train_policy.py counts over all 4 096 outputs, which is harder and not what the engine uses); (2) % of cut-offs on the first move and nodes to a fixed depth (bench.py --policy); (3) a match with vs without policy at 1 s per move, where both the better order and the time cost of the network count.
- Baselines from the data: always predicting castling (the most frequent label) is right 1.5% of the time, a random order of the ~29 quiet moves 4.85% (top-3 13.9%).
- Test with a toy network (3 epochs on 29k positions, not a result): numpy vs torch max difference 4e-06, mirrored positions give identical scores, the search with the policy still plays mirrored moves with opposite scores in all 10 bench positions (node counts were never mirror-equal, also without the policy: python-chess generates moves from a1 to h8, so equal-scored moves tie-break differently).

## Phase 4 - Policy network: training, full vs fromto (05/12)

- Both heads learn far more than the move frequencies (baseline test loss 6.49, top-1 1.5%), so the network really reads the position and doesn't just predict common moves like castling.
- The full head wins clearly: test loss 2.76 vs 4.28, top-1 21.7% vs 10.5%, top-3 45.4% vs 22.4%. In 45% of the positions Stockfish's best move is among the network's first three, out of 4 096 outputs. Even the fromto head after 10 epochs is still far behind the full head's first epoch (4.29 vs 2.96).
- Why: fromto scores a move as from + to, so it cannot express that a move is good because of the combination (e.g. the knight to f3 is good but the bishop to f3 is not, or e2 is a good from-square only for e4). The full head has a separate output per (from, to) pair. This is a bias problem (L4): for fromto, train and valid loss stay almost equal (4.23 vs 4.29) and are both high, so the model is too restricted; more epochs only help slowly (still -0.02 per epoch).
- The full head is close to converged: valid loss improved only 0.04 over the last 5 epochs while train loss kept dropping (gap 0.15 at epoch 10), so mild overfitting starts. More epochs would bring little; more data (shards_10) would help more, like for the value network.
- The extra weights of the full head (256 x 4 096 = 1M) cost training time (171 vs 55 s/epoch) but not time in the engine, because the engine only computes the rows of the legal moves.
- Note: these accuracies count over all 4 096 outputs, including illegal moves. The engine only compares legal moves, which can only make the numbers higher -> measured next with scripts/check_policy.py.
- Decision: full head = policy v1 (nn/policy_weights.npz).

## Phase 4 - Policy network: accuracy among legal moves and first bench (05/12)

- Among the legal moves (as the engine uses it) the full head puts Stockfish's best quiet move first in 22.1% of the test positions and in the top 3 in 46.1%. The handcrafted order (checks first, then python-chess order, at the start of a search) gets 7.4% / 17.9%, random 4.8% / 13.7%. So as a predictor the network is 3x better than our static heuristic.
- Restricting to legal moves barely changes the full head (21.7% -> 22.1%): it has learned which moves are legal. The fromto head jumps from 10.5% to 17.2%: a lot of its probability went to illegal from/to combinations, another sign that from + to is too restricted.
- But bench depth 4 shows no gain: +1.4% nodes, +12% time, first-move cut-offs 90.3% -> 89.9%. A better predictor of the best move did not give a better move order for the search. Reasons (first guesses, tested in the next section):
  1. The order was already good: 90% of the cut-offs happen on the first move, so at most 10% of the cut-offs can still improve.
  2. The handcrafted comparison in check_policy is pessimistic: in a real search the killers and the history table are filled and they already order the quiet moves well; the policy replaces history, it doesn't add to it.
  3. The policy is only used at nodes with remaining depth >= 2; at depth 4 most nodes (and cut-offs) are at depth 1 and in quiescence, where nothing changed.
  4. For a cut-off any move that is good enough works, often a capture (always first in both orders) or a killer. The network predicts Stockfish's BEST move in normal game positions, while most nodes in the tree come after a bad move, where the refutation is usually a capture.
  5. The network costs ~38 us per call, and it replaces the cheap history lookup.
  Position 5 has exactly the same node count in both runs: order only changes the node count at nodes where a cut-off happens; there all cut-offs came from captures or killers.
- This is an "idea that didn't (yet) work" for the report, with a clear measurement of why. Next: deeper search (depth 5, where nodes with depth >= 2 have bigger subtrees) and a match with fixed time, which is what counts in the end.

## Phase 4 - Why the policy doesn't reduce nodes: measured instead of guessed (05/12)

scripts/analyze_ordering.py runs the bench with a subclass of MinimaxAgent that only observes (same node counts as bench.py) and counts where the nodes and the cut-offs are, which move causes each cut-off, and where both orders put that move.

- Guess "the policy is used at few nodes": **confirmed.** Only 0.8% (depth 4) and 1.2% (depth 5) of all nodes have depth >= 2. Most nodes are quiescence (57-69%) and depth 0/1, where nothing changed.
- Guess "cut-offs come from captures and killers": **confirmed.** At depth >= 2, 92% (depth 4) and 96% (depth 5) of the cut-offs are captures or killers. Both come before the policy's moves, so the network can only change the order for 8% resp. 4% of these cut-offs (checks and other quiet moves). Position 5: all 129 cut-offs at depth >= 2 are captures -> the quiet order never matters there, hence the identical node count.
- Guess "killers + history are already good in a real search": **confirmed, and stronger than expected.** At the nodes where a quiet move (killer, check or other) caused the cut-off, the handcrafted order of that search had the move first in 83% (depth 4) / 89% (depth 5), the network alone in 24% / 28%. Even in the search that uses the policy (where the cut moves were found by the policy order, which favours the policy), handcrafted still puts it first more often: 73% vs 39% (depth 4), 61% vs 29% (depth 5). The history table knows which moves just refuted the opponent in the sibling positions of THIS search; the network only knows what Stockfish plays in normal game positions, and positions in the tree are often not normal (after a bad move).
- Guess "the network costs time": **wrong.** The policy calls are only 0.6% (depth 4) and 1.2% (depth 5) of the search time, because the network is only called at the few nodes with depth >= 2. The +12% time in the depth-4 bench on the laptop is mostly timing noise: positions with FEWER nodes also took more time (position 2: -2% nodes, +33% time; position 6: -1% nodes, +70% time). Node counts are deterministic, so we compare node counts, not time, between move orders.
- Guess "a deeper search would help the policy": **wrong at depth 5.** With the policy the search needs 4.3% MORE nodes at depth 5 (1 380 933 vs 1 324 165), worse than at depth 4 (+1.4%). The deeper the search, the more the history table learns during the search, and the bigger its advantage.
- Conclusion (10 bench positions only; corrected in the next section with 115 game positions): replacing the history heuristic by the policy network doesn't work in our search. Not because the network learned nothing (it's 3x better than the static order on test positions), but because the history table has information the network can't have: what worked in this search. For the report: a measured "idea that didn't work", with the reason. Options that use the network where the search has no information yet: only as a tie-break after killers + history (history is 0 for moves that never caused a cut-off), only at the root/first iteration, or for forward pruning (reduce moves that both history and the network rate low) once the search has LMR.

## Phase 4 - Five ways to use the policy in the move order, on our own game positions (05/12)

scripts/compare_orderings.py compares move orders by node count to a fixed depth (deterministic, unlike time). Positions: the 10 bench positions and data/ordering_positions.txt (115 positions after ply 20/40/60 of our own 40 games). The script first checks that its handcrafted and replace variants give exactly MinimaxAgent's node counts.

- The 10 bench positions were misleading: they are mostly tactical test positions (all cut-offs captures in some). On 115 positions from real games, even the current policy version saves 5.8% of the nodes at depth 4 (fewer nodes in 77 of 115 positions). Lesson: measure on positions like the ones the engine really meets.
- The first version changed two things at once: the policy replaced history AND checks lost their place in front of the killers. Keeping checks first is worth about 1 point: 7.0% fewer nodes (84 vs 28 positions). Why checks in front matter this much was not measured further.
- Policy as tie-break (checks first, then killers, history, and the network only between moves with the same killer/history score) is just as good: -7.0% (85 vs 28). Most quiet moves have history 0, so the network decides their order, but it never overrides what the search itself learned. Policy at the root only already gives -4.3%: the root is ordered once and then searched every iteration.
- The gain shrinks with depth: on the same 40 positions -5.5% at depth 4, -2.7% at depth 5 (tie-break). The deeper the search, the more the history table learns, and the less the network adds. Which depth the engine reaches at 1 s per move is still to read from the info lines of a match; at depth 5 or deeper the gain is a few % of nodes at most. The network itself costs ~1% of the search time.
- What this means for playing strength: a few % fewer nodes is worth a few Elo at most, far below what a match can measure (40 games = about +-70 Elo). So we do NOT claim an Elo gain for the move order; the node counts are the result.
- What the network does well is predict the move (3x the static order on the test set); what limits its effect is the search: only ~1% of the nodes have depth >= 2, and 92-96% of the cut-offs there come from captures and killers. A network that predicts moves has more value where the search decides how much to look at (pruning, Phase 2b LMR) or how long to think (Phase 5), than in the order of moves that are searched anyway.


## Phase 3 - Model selection: more data (06/12)

- Why: the 256-64 run on 2.9M positions overfitted from epoch 6, while v1 (128-32) was limited by bias. A bigger model needs more data, and we had used only ~1% of the Lichess file (~417M positions). So we built every 10th line instead of every 100th: 29.3M positions (28.7M train), same filters and the same FEN-hash split, in ~54 min overnight.
- Result, 2x2 (test loss): 128-32 0.6037 -> 0.5965, 256-64 0.6026 -> 0.5943 with 10x more data. More data helps both sizes about 7x more than the bigger network did on the small set (data: -0.007/-0.008, size: -0.001 on 2.9M, -0.002 on 29M). The small network on 29M is already better than the big one on 2.9M.
- The learning curves confirm the diagnosis: on 29M neither network overfits anymore (training and validation loss stay together, the best epoch is the last or almost the last), and the gap between the two sizes doubles. More data takes the variance away, so the extra capacity of 256-64 becomes useful. This is the bias-variance trade-off of L4 from both sides: first too little capacity (v1), then too little data (256-64 on 2.9M), then both in balance.
- Accuracy on clear positions: 90.3% -> 92.5% (256-64). In the remaining loss there is still the part a static evaluation can't learn (tactics that need search).
- Caution in the comparison: the 29M test set is a 10x bigger sample of the same kind of positions (it contains the old test positions), not exactly the same positions. Both baselines are 0.6923, so the numbers are comparable, but the final choice is made in a match (same search, 1 s per move), as for v2.
- Cost: the time per epoch grows linearly with the data (28 s -> 223 s for 256-64), the network in the engine stays exactly as fast (same size), so a better network on more data is a free gain in the search.
- Same test set (06/12): all four networks tested on both test sets with scripts/eval_value.py. The ranking and the differences are the same on both (e.g. 256-64 on 29M: 0.5947 on the old test set, 0.5943 on the new one), so the comparison of yesterday holds; the floor (perfect prediction) is 0.563 on both, so the networks on 29M remove ~75% of the loss that can be removed at all, against ~69% before.
- Matches vs v2 (same search, 1 s per move): 256-64 on 29M scores 63.75% over 40 games (about +98 Elo, 95% margin about +30 to +175, both halves positive, both colours positive). Unlike v2 vs v1 (margin touching 0), this is a clear gain: 10x more data was worth more Elo than the 4x bigger network (+61). 128-32 on 29M scores 62.5% over 20 games (+89): with enough data the small network is almost as strong, and it is 15% faster per evaluation. Together: in our engine the data mattered most, the size of the network much less.
- Head-to-head 256-64 vs 128-32, both on 29M (same search, 1 s per move, 40 games): +7 =27 -6, 51.25%, about +9 Elo: equal strength. The bigger network evaluates better (test loss 0.5943 vs 0.5965) but is 15% slower, so at a fixed time it searches a bit less; at 1 s per move the two effects cancel out. This is the trade-off of L8 in one measurement: a good evaluation must be accurate and fast. Rule set before the match: 128-32 only if 256-64 scored 40% or less, otherwise 256-64 (better loss, 40 games of evidence against v2). So 256-64 on 29M becomes v3 and the value network is frozen. With a faster search (more time per move, or an incremental first layer as in NNUE) the better evaluation should count more; that is a report idea, not something we test.

## SUMMARY value network: model selection 05/12-06/12 (for the report and for Maarten)

**Result in one sentence:** the engine now uses v3, a 768-256-64-1 network trained on 29M positions; it beats v2 by about +100 Elo with the same search, and the biggest gain came from more data, not from a bigger network.

**What we did and why (in order):**
1. v1 (128-32, 2.9M positions) stopped learning: training and validation loss stayed close (bias, the network is too small).
2. v2 = 4x bigger first layer (256-64), same data: slightly better loss, +61 Elo vs v1 (40 games, margin just touching 0), but it now overfitted from epoch 6 (variance: too little data for its size).
3. Weight decay (L2) and a linear label instead of sigmoid(cp/400) did not help (weight decay only adds bias; linear label -70 Elo).
4. More data: we had used only 1% of the Lichess file. Every 10th line instead of every 100th gives 29M positions (built in ~54 min).
5. With 29M positions both sizes improve a lot and neither overfits anymore. 256-64 on 29M (v3) beats v2 by +98 Elo (40 games, margin +30 to +175).
6. 128-32 on 29M is as strong as 256-64 on 29M (head-to-head 51%): better evaluation vs 15% more speed cancel out at 1 s per move. Rule set beforehand -> 256-64 = v3. The value network is now frozen.

**Main table (test loss on the same 29 415 test positions; lower is better; always predicting the mean = 0.6923, perfect prediction = 0.5630):**

| Network | 2.9M positions | 29M positions |
|---|---|---|
| 128-32 | 0.6037 (v1) | 0.5972 |
| 256-64 | 0.6026 (v2) | **0.5947 (v3)** |

**Matches (same search, 1 s per move, depth cap 20):** v2 vs v1 +61 Elo (40 games); v3 vs v2 +98 Elo (40 games); 128-32 on 29M vs v2 +89 (20 games); v3 vs 128-32 on 29M +9 (40 games, equal).

**Conclusions for the report (L4 + L8):**
- Bias-variance in practice: first too little capacity (v1), then too little data (v2), then both in balance (v3). Diagnosed from the gap between training and validation loss, predicted before each run, and confirmed.
- Data was worth more than network size: 10x data -0.008 loss and +98 Elo; 4x bigger network -0.001 loss and +61 Elo.
- For a search engine a better evaluation is only worth it if it stays fast (L8): at 1 s per move the bigger network's better evaluation and the smaller one's speed balance out. Most of the cost per evaluation is building the input, not the network (26 703 vs 31 407 evals/s), so an incremental first layer as in Stockfish's NNUE would be the next speed step (idea, not tested).
- How we decided: test loss on the same test set to choose candidates, then always a match with the same search and fixed time per move; 40 games with 20 openings (both colours) and a rule set before the match.

**Figures for the report:** (1) the 2x2 above as a small bar chart; (2) training curves results/value_training_h256-64_wd0_sigmoid.png (overfits from epoch 6) next to results/value_training_h256-64_wd0_sigmoid_shards_10.png (no overfitting); (3) Elo steps v1 -> v2 -> v3 with 95% margins.

**Files:** nn/value_weights.npz = v3 (copy of nn/value_weights_h256-64_wd0_sigmoid_shards_10.npz); v1 = nn/value_weights_h128-32_v1.npz, v2 = nn/value_weights_h256-64_v2.npz; data in data/shards (2.9M) and data/shards_10 (29M, not in git); all numbers in results.md; scripts/eval_value.py compares networks on the same test set.

## SUMMARY policy network (Phase 4, 05/12-06/12, for the report and for Maarten)

- What: a network 768 -> 256 -> 4 096 (one output per from/to pair) learns Stockfish's best quiet move from the same 2.9M positions as the value network (data/shards). Trained like MNIST in Lab 2 (cross-entropy, Adam, 10 epochs, 28.5 min).
- Model selection (L4): the plan's from + to head (64 + 64 outputs) is too restricted (bias): it can't express which piece goes where. Full head test top-1 21.7% vs 10.5% over all outputs; among the legal moves 22.1% / 46.1% (top-1 / top-3) vs 17.2% / 36.6%.
- As a predictor it works: 3x better than our static order (7.4% / 17.9%) and random (4.8% / 13.7%).
- In the search the effect is small, and we measured why: only ~1% of the nodes have >= 2 plies left (where it's used), 90% of the cut-offs already happen on the first move, and 92-96% of the cut-offs at those nodes come from captures and killers, which stay in front of it.
- Five ways to use it were compared on 115 positions from our own games (node counts to a fixed depth, scripts/compare_orderings.py). Best: the network only as tie-break (checks first sorted by the network, then killers, history, network). It only adds information; it never overrides what the search learned. Replacing history and taking away "checks first" was the worst choice (the first version).
- Final (06/12, value network v3, depth 4): -2.6% nodes, fewer nodes in 75 of 115 positions. With v2 the same test gave -7.0% (and -2.7% at depth 5): the gain shrinks with a better evaluation and with depth. Why the gain is smaller with v3 was not measured; v3 itself already needs 11% fewer nodes than v2 for the handcrafted order (3 123 017 vs 3 523 266).
- Playing strength: a few % fewer nodes is worth a few Elo at most, below what a 40-game match can show (about +-70), so we report node counts, not Elo. The policy is on in the engine (chess_engine.py) because it is consistently (slightly) better and costs ~1% of the time.
- Lessons for the report ("ideas that didn't work" + method): (1) a better predictor isn't automatically a better move order: the search's own information (killers, history) is better at the nodes that matter; (2) test on positions the engine really meets: the 10 bench positions (mostly tactical) pointed the wrong way; (3) change one thing at a time: the first version changed two things and hid that "checks first" mattered.
- Better uses of the network, for later: where it decides what the search does, e.g. which moves get reduced (LMR) or as a feature for the Phase 5 agent (how spread out its move probabilities are at the root) - both still to be tested.


## Phase 5 - Design: time model, decision problem, data (06/12)

**Why the time model had to change first:** before, one time (search_time) was both the budget and the deadline that aborts the search. A controller could then only stop earlier, never think longer. Now calculate_move has a normal budget (computed as before) and a hard maximum (max_factor x budget, at most 1/5 of the remaining clock so we can't lose on time); the deadline is the maximum. After every finished depth should_continue asks the controller "play now or one ply deeper?". With controller=None and max_factor=1.0 the engine plays exactly as before (checked: 60/60 searches identical at depth 3 and 4, same deadlines), so the controller can be switched off for the ablation, like the policy network. Only difference: with a clock and a big increment the budget is now never more than 1/5 of the remaining time (before it could exceed the remaining time near the end).

**Why matches with a clock:** with a fixed time per move, time saved on an easy move is lost. With a clock (match.py --clock base+inc) saved time stays on the clock and can be spent in a critical position, as in a real game (L1 "chess with a clock").

**Decision problem (L6):** state = features after depth d; actions = stop (play the move of depth d) / deeper; deterministic transitions (iterative deepening is reproducible per position); a depth that doesn't finish before the maximum is aborted, so we play the move of depth d after spending the whole maximum (the agent must learn not to start a depth it can't finish). Reward per step: deeper = -lambda * time / budget (like the living reward in the Lab 3 gridworld), stop = -loss of the played move. Loss in expected score: sigmoid(best/4) - sigmoid(played/4) (same scale as our value labels): losing 3 pawns when you're already +10 doesn't matter. We still report the average centipawn loss because that's the usual number. Time as a fraction of the budget, so lambda means the same at every time control.

**Fair comparison:** lambda (and the one knob of the rule-based baseline) is chosen so the average time per move equals the budget, so every method uses the same total time and only the spreading differs. Main figure: loss vs. average time per method (fixed time: vary the budget; controllers: vary lambda). Main measurement offline on held-out positions, a clock match only as a check (small gains are not measurable in 40 games, the Phase 4 lesson).

**Features we really have:** best move changed, depths in a row with the same best move, score change and score drop for the side to move, closeness of the score to 0 (stand-in for uncertainty: v3 has no win/draw/loss head), elapsed / budget, predicted time of the next depth / budget and whether it would pass the maximum, depth, legal moves, in check, captures, game phase; policy spread at the root to test. Not available: the gap between the best and second-best root move (alpha-beta only gives bounds for the other moves).

**Data (scripts/build_think_table.py):** positions from our own games where our engine is to move (the Lichess shards only hold quiet positions; the controller needs critical ones), first 8 plies skipped, duplicates removed, split by game 70/15/15. Per position one iterative-deepening search up to a time cap and Stockfish scores each distinct best move once (same depth for all, root_moves=[move]). An episode is then a walk through this table.

**First observation:** one more ply costs ~5-8x the time so far (example: depth 3 0.21 s, depth 4 1.57 s). With a 1 s budget the choice is mostly "depth 4 or depth 5", and depth 5 often doesn't fit in 3x the budget. The table will show how often it fits; that decides max_factor and the budget for the experiments.

**Oracle (first step after the data job):** the table knows every loss, so the best stopping depth per position can be computed. That is the ceiling for any controller: if fixed time is already close to it, Phase 5 can't gain much, and we know that before training.

## Phase 5 - The table before training: thinking longer is worth little for our engine (06/12)

**What we expected:** some positions are critical, there one more ply finds a better move, so moving time from easy to critical positions gives better moves at the same total time.

**What the table shows (2 454 positions, analysis before any training, so we know the room for a controller):**
- The fixed-time curve is flat: 16x more time (0.25 -> 4 s) lowers the loss by only 23% (ACPL 88.7 -> 73.3). One more ply costs 5-8x the time so far (median depth 4 at 0.85 s, depth 5 at 1.29 s, depth 6 at 2.00 s).
- Deeper isn't always better: thinking 3 s instead of 1 s gives a better move (by Stockfish) in 13.5% of positions but a worse one in 11.4%. Our evaluation and search at depth 5-6 still make different mistakes, not fewer (and part of it is noise in judging close moves at Stockfish depth 14).
- In 33.9% of positions every depth gives the same move: there time is pure waste. But a perfect "stability" rule (stop those at depth 3, give the saved time to the others) only lowers the loss by 2%, because the extra time is worth little.
- The oracle (knows the losses) halves the loss with on average 0.17x the time, but that is mostly picking the lucky depth, which no controller can know. A realistic controller sits between -2% and the -10% of thinking 3x longer everywhere.

**What this means for Phase 5 (L9, value of information):** thinking longer only pays when the extra information is likely to change the decision for the better. For our engine at this level that is rare, so the main benefit of a controller is saving time on stable positions (a third of them), not finding better moves. That is a result in itself for the report, measured before training.

**Consequences for the method:** (1) the differences between methods are small compared to the noise per position (std 0.037), so one test set of a few hundred positions can't show them: we evaluate with k-fold cross-validation by game (L4) so every position is tested once; (2) more positions help the measurement more than the training (a linear Q-function has ~15 weights), so the table job keeps running; (3) a clock match will not show such a difference in 40 games, it stays a check that nothing breaks.

## Phase 5 - The controllers (06/12)

**Features (5a, think_controller.py FEATURES):** 13 numbers that say how settled the search is after a depth: bias, best move changed, how many depths in a row the best move stayed the same, score change and score drop for the side to move, how close the score is to 0 (stand-in for uncertainty), time used, predicted time of the next depth (last depth x the growth of the last step), whether that next depth still fits before the maximum, depth, number of legal moves, in check, game phase. All scaled to about 0..1 (like the features of SimpleExtractor in Lab 3) so no feature dominates the weight updates by its scale. The same function is used in the engine and in the offline training, so both see exactly the same numbers.

**Rule-based baseline (5b, RuleController):** always finish depth 3, stop when the next depth can't finish before the maximum (it would be aborted), go deeper when the best move changed or the score dropped more than 0.3, stop early on a stable search (same move twice, score change < 0.1) once stable_factor x budget is used, otherwise go deeper as long as the next depth fits in the budget. stable_factor is the one knob, set so the average time equals the budget.

**Approximate Q-learning (5c, ApproximateQController):** Q(s, a) = sum of weights x features with one weight vector per action (stop / deeper), the update of Lab 3 with discount 1 (short episodes). In the engine it only plays greedily with learned weights. With all weights 0 both actions have Q = 0 and it stops after the minimum depth.

**Example of the idea in one position (budget 1 s, maximum 3 s):** fixed time plays the move of depth 3 because depth 4 doesn't finish within 1 s. The rule controller sees that the best move changed at depth 3, searches depth 4 (1.27 s in total) and then stops because the search is stable and depth 5 wouldn't fit before 3 s. That is the "think longer in critical positions" behaviour, which is why the time model needed a maximum above the budget.

## Phase 5 - The table depends on the laptop: busy-laptop filter (06-07/12)

**Problem:** every row stores how long each depth took on the laptop. When the laptop is busy with other programs (chat app, PyCharm, browser, git), the same search takes longer, so the row says depth 5 costs more than it really does. The moves and Stockfish scores of such a row are still right (a finished depth gives the same move at any speed), only the clock is wrong. The controller learns exactly that trade-off (is one more depth worth its time?), so wrong times would teach it wrong lessons.

**How we detect it:** the positions were shuffled before the run, so position difficulty is spread evenly over the file. A slow stretch of rows in file order can only be the laptop. Per row we take nodes / seconds, then a rolling median over 51 rows (robust against single slow positions), compared with the normal speed (75th percentile of those medians, ~15 000 nodes/s). Rows below 0.85x are left out. Filtering per row instead would remove the positions that are slow by nature (expensive move generation) and bias the table against them.

**What happened:** on 06/12 1 929 rows were made below 0.85x (worst stretch 14:30-15:05 at 40-65%, while the laptop was used for other work). Whenever someone worked on the laptop the speed dropped to ~70-80%, overnight it stayed at ~97%. We kept a full backup, moved those rows out and measured them again on an idle laptop (133.7 min, all at normal speed). Final table: 20 678 rows, 20 622 used. Lesson for timing data: run measurements on an idle machine and check the speed afterwards instead of assuming it.

## Phase 5 - Full table: the picture before training holds (07/12)

With 20 622 positions (8x the snapshot) every number of the snapshot analysis comes back within noise: fixed time 1 s loss 0.0215 (snapshot 0.0223), median time to depth 4 0.84 s (0.85), 33.1% of positions never change their move (33.9%), oracle -50% (-48%). The difference 3 s vs 1 s is now clearly measurable: -0.0021 +- 0.0003 (-10%), with 3 s better in 14.3% and worse in 11.4% of positions. The stability oracle gives -4% (snapshot -2%).

Correction: the average depths logged for the snapshot (3.2 to 9.8) were inflated by one K+Q vs K position with 12 711 depths (every move is an immediate draw). The scripts keep at most 30 depths per row; the real averages are 2.9 (0.25 s) to 4.7 (4 s).

With all positions in the cross-validation the standard error of a paired difference is 0.0003 (0.0006 on the test split alone): small enough to see differences of ~5% between methods.

## Phase 5 - Training and evaluation: a controller is worth ~1.8x more time (07/12)

**Setup (why this way):** the table lets us replay every controller on every position in microseconds, so we can compare methods on 20 622 positions instead of a few games. Every method gets the same average time (1 s, maximum 3 s): the one knob of each method (stable_factor for the rule, lambda for the learned controllers) is set by bisection on the training folds. Without that rule a method could look better just by thinking longer on average. 5-fold cross-validation by game (L4): knobs and weights are chosen on 4 folds and tested on the 5th, so every position is judged by a controller that never saw its game. The differences are reported per position against fixed time (paired), because the loss of one position is noisy (std ~0.036) but the noise is the same for both methods.

**Two ways to learn the same linear Q-function:** Q-learning with the Lab 3 update (epsilon-greedy episodes through the table, one weight update per step) is the course method. Fitted Q-iteration fits the same Q(s, a) = w_a . f(s) in batch with least squares. Why both: the losses per position are noisy (std ~0.05) while the value of one more depth is small (~0.002), so the step-by-step updates keep jumping around. With alpha 0.05 the average time even went up and down as lambda rose, so lambda couldn't be tuned to the budget. 60 epochs with a decaying alpha fixed most of it. The table knows the outcome of both actions in every state, so the batch version needs no exploration and averages over all states at once (no learning rate), which gives a smooth curve.

**Result at the same average time (1 s):**
- Rule: loss 0.0202, **-0.0012 +- 0.0002 vs fixed 1 s (-5.6%)**, ~6 standard errors, so a real effect.
- Fitted Q-iteration: 0.0204, -0.0011 +- 0.0002 (-5.1%), equal to the rule (+0.0002 +- 0.0002).
- Q-learning (Lab 3 update): 0.0208, -0.0007 +- 0.0002 (-3.3%), worse than the rule (+0.0006 +- 0.0002), and its lambda bisection didn't land on the budget in 2 of 5 folds (1.058 s on average).
- On the fixed-time curve (interpolated on a log time axis) the rule at 1 s plays like fixed time at ~1.8 s, fitted Q-iteration ~1.7 s, Q-learning ~1.4 s. So a controller is worth almost doubling the thinking time, without using more time.
- The rule beats the stability oracle (-4%): it doesn't only stop stable searches, it also spends the saved time where the move changed or the score dropped.
- The realistic range we predicted before training (between -2% and -10%) holds: -5.6% is about half of what 3x more time everywhere gives (-10%).

**The curves (figure results/think_training.png):** both learned curves lie below the fixed-time curve over the whole range. The gain is largest at small budgets (0.25 s: 0.0225 vs 0.0259), partly because the controllers always finish depth 3 while fixed 0.25 s sometimes has to play the move of depth 2. Near 2 s the curves meet fixed time again because the maximum stays at 3 s (no room left to move time). The rule never uses more than ~1.42 s on average (it only goes deeper while the next depth fits the budget or the search is unstable), and the tuned stable_factor is 0: the best use of the rule is to stop a stable search as soon as depth 3 is done.

**What the learned weights say (deeper - stop, > 0 pushes to deeper):** fitted Q-iteration mostly uses depth (-0.017: deeper is worth less the deeper you are, each depth costs 5-8x more), score_drop (+0.005: go deeper when the score falls) and legal_moves (-0.006: positions with many moves are expensive to search). Q-learning finds the same signs for the stability features (stable_depths -0.014, best_move_changed +0.009, score_drop +0.014) but also odd ones (elapsed +0.018) because its lambda is tiny (time almost free) and the features are correlated (depth, elapsed and next_fits move together). Weights of correlated features should not be read one by one; the decision only depends on their combination.

**Why learning doesn't beat the rule here (L6/L9):** the useful information is a few clear signals (move changed, score dropped, stable for 2 depths) that the rule already uses as thresholds. A linear Q-function needs to predict the loss of the move (mostly unpredictable noise) to compare stop and deeper, and its decision boundary is linear in the features. With 20 622 positions it reaches the rule, but it can't find signals that aren't in the features. Ideas: a small Q-network (non-linear), or features we don't have yet (policy spread at the root, a win/draw/loss head).

**Choice for the engine:** open (Yorrit). Rule and fitted Q-iteration are equal offline; the rule needs no training, fitted Q-iteration is the learned version (AI technique, criterion 2). Next: a clock match controller vs fixed time as a check that it works in real games (small gains like 5% are not measurable in 40 games, the Phase 4 lesson).

## Phase 5 - Matches: the controller is worth about a doubling of the thinking time (08/12)

**Why two matches:** a controller match alone gives an Elo number without a scale. So we first measured what one doubling of the time per move is worth for our engine (fixed 1 s vs fixed 2 s), then the controller against fixed time on the same clock (30+0.5, ~0.85 s per move). The clock is what makes the comparison fair: a controller only helps if the time it saves on easy moves can be spent later, which only happens with a clock.

**Results (40 games each):**
- 2 s vs 1 s per move: **+70 Elo** (95% +8 to +138). Mostly draws (26 of 40): our engine gains little from more time, as the table already showed (2x time = -7% loss).
- Controller vs fixed time, same clock: **+70 Elo** (95% -14 to +164), while it used slightly *less* time per move (0.822 vs 0.855 s). No time losses.
- So the controller gives about the same as thinking twice as long, without using more time. That matches the offline result (the controller plays like fixed time at ~1.8 s).

**Caveat (honest):** 40 games are few. The controller match on its own is not significant (the interval includes 0, ~1.7 standard errors). It is the agreement with the offline evaluation on 20 622 positions (-5.6% loss, 6 standard errors) that makes the conclusion solid, not this match. The match mainly shows that the controller works in real games: it manages the clock correctly, never runs out of time and doesn't play worse.

**Phase 5 conclusion for the report:** an RL agent that decides when to think longer (MDP after every depth, reward = move quality minus a price for time, Lab 3 approximate Q-learning + its batch version fitted Q-iteration) lowers the move loss by ~5% at equal time, worth about a doubling of the thinking time (~+70 Elo at ~1 s per move). A simple hand-written rule does as well: the useful signals (move changed, score dropped, search stable) are few and clear. The biggest lesson is about measuring: compare at equal average time, use paired differences with cross-validation by game, and check that timing data was not made on a busy machine.

## Phase 5 - Where the engine stands now: ~1720 vs Stockfish (08/12)

**Measurement:** current engine (v3 value network, policy network for move ordering, fitted Q-iteration think controller) vs Stockfish UCI_Elo 1800, both on a 30+0.5 clock, 80 games: 38.75% -> about **1720 Elo** (95% about 1650-1785). On 05/12 the v1 network with the new search scored ~1610 at 1 s per move. So ~+110 Elo in three days.

**Why less than the self-play steps add up to (+61 v2, +98 v3, +70 controller = +229):** a match against your own older version measures the gain where the two versions differ, but they share the same blind spots (same search, same type of evaluation). Against a different engine those shared weaknesses still decide many games, so self-play gains are usually smaller against other opponents. Our numbers: +229 in self-play vs ~+110 against Stockfish, about half.

**Caveats:** the setting is not exactly the same as on 05/12 (clock 30+0.5, ~0.88 s per move for us vs 1 s fixed then). Stockfish used a bit more time per move (1.03 s) than we did. UCI_Elo is calibrated at longer time controls, so the absolute number is approximate; the difference between the two measurements is more reliable than the number itself.

**Open question:** as white 28.7%, as black 48.7%. Usually white scores a bit better. The difference is about 2 standard errors (40 games per colour), so it may be chance, but worth checking per opening (some of the 20 openings may be bad for us with white).


## Phase 5 optional - A Q-network doesn't beat the linear Q-function (08/12)

**Why we tried it:** the linear Q-function can only add up the features. A small network (13 -> hidden -> 2, one output per action) can also learn combinations, e.g. "a score drop only matters when the next depth still fits". It links Lab 2 (networks) with Lab 3 (Q-learning) and costs nothing new: the table already has the outcome of both actions in every state. Same evaluation as the linear version (equal average time, 5-fold cross-validation by game, paired differences), with the linear fitted Q-iteration trained again per fold as the reference.

**How it is trained (neural fitted Q-iteration):** the same targets as the linear version (stop = -loss of this depth, deeper = -lambda x time of the next depth + best Q of the next state). Every iteration computes the deeper targets with the current network and then trains it 100 full-batch Adam steps on both outputs, keeping its weights (warm start). Both targets are known in every state, so there is no masking and no exploration.

**Result:** no network size is clearly better than linear. h16 +0.0001 +- 0.0002 (equal), h32 -0.0003 +- 0.0001, h64 -0.0001 +- 0.0001 (equal). h32 is 1.8 standard errors better, but it is the best of three sizes we tried, so that is within what chance gives (with 3 tries the chance that one looks 1.8 SE better by luck alone is ~10%). Honest conclusion: equal to linear and to the rule (0.0202).

**Why not (L4, L6):**
- The network does decide differently: only 67-71% of the test decisions are the same as linear. Since the loss is the same, those must mostly be states where stop and deeper are worth almost the same (another depth rarely changes the move), so the choice there barely matters.
- In-sample vs held-out: the bigger nets fit the training folds slightly better (h64 0.0200 vs 0.0204 for linear) but not the test folds (0.0203). That is the start of overfitting: the extra capacity learns noise of the training positions.
- The training error is the same for every size (~11 in x100 units): most of the target is the loss of the move, which is noise the features can't predict. The part that matters for the decision (stop vs deeper, ~0.002) is small next to it.
- This confirms the Phase 5 diagnosis: the limit is the information in the features, not the shape of the Q-function. A non-linear Q-function can't find gain that the features don't contain. New signals would be needed (policy spread at the root, a win/draw/loss head).

**For the report:** an "idea that didn't work, with the reason". The engine keeps the linear fitted Q-iteration controller: just as good, explainable (one weight per feature) and cheaper per decision.

## Ablation: the new search gave ~60% of the progress, the network ~40% (08/12)

**Why:** the ~720 Elo progress against Stockfish skill 0 (-382 on 20/11 to +338 on 05/12) came from Maarten's new search and the value network together. Playing the new search with the old Combined utility separates the two (same settings as the network run, only the utility changed).

**Result (20 games):** new search + Combined scored 57.5% (+53 Elo). So:
- old search -> new search (both Combined): 10% -> 57.5%, **~+435 Elo**, about 4.4 standard errors
- Combined -> value network (same new search): 57.5% -> 87.5%, **~+285 Elo**, about 3 standard errors
- both steps are clearly real, the search was the bigger one (~60/40, with a +-150 Elo margin per 20-game match the split is approximate)

**Why the network still matters this much:** the Combined games last almost twice as long (125.5 vs 67.5 plies). Combined reaches good positions but struggles to win them, because it only counts material, mobility and king safety, while the network has learned from 29M Stockfish-scored positions which positions are really winning. This matches the earlier match network vs Combined with the same search (+168 Elo, 04/12).

**Caveat:** the 20/11 baseline ran at depth 3 and 5 s/move, the later runs at 1 s/move without a depth limit. So the "search" step also contains that change in settings, not only the new search code. The network step is clean (same search, same settings).

**For the report (ablation table):** old search + Combined -382, new search + Combined +53, new search + network +338, plus the later steps measured against Stockfish 1800 (~1610 -> ~1720).

## Phase 6 - Tuning the handcrafted evaluation: logistic regression beats local search (08/12)

**Why:** CombinedUtility uses hand-picked weights (3 sets chosen by move number, x0.1), its parts are on different scales and pawnPush is always 0. Phase 6 replaces the guesses with weights learned from the same Lichess positions as the value network, and compares two course methods to learn them (L3 local search, L4 gradient descent).

**Design:**
- New features (eval_features.py), all from the pieces only, because the shards store only 12 bitboards (no move number, no castling): material, bishop pair, mobility per piece type (safe squares: not own pieces, not attacked by enemy pawns), pawn shield, open files at the king, doubled / isolated / protected / passed pawns (passed per rank), rooks on (half-)open files, king zone attacked, tempo. Every feature is own minus opponent from the side to move (same convention as the network encoding).
- Game phase from the remaining material instead of the move number (L8, "pieces become more valuable towards the end"): a game with early trades is an endgame at move 20, ply() can't see that. Every weight has a middlegame and an endgame value: eval = phase * mg + (1 - phase) * eg (tapered evaluation). Still linear in the weights.
- Because eval is linear in the weights and the loss is cross-entropy on sigmoid(eval / 400), tuning is exactly logistic regression (L4), with the same label and loss as the value network. So the test loss of the handcrafted evaluation and of the network are directly comparable.
- One feature function for the tuning (numpy, whole batch) and for the engine (Python ints, one board): only bit shifts and popcounts, tested equal on 300 random positions. Same reason as encoding.py: training and play must compute the same thing.

**Results (test loss, lower = better; floor 0.5630):** hand-picked Combined 0.6291 -> tuned 50 weights 0.6159 -> tuned + piece-square tables 0.6127 -> value network 0.5947. Tuning closes ~40-50% of the gap between Combined and the network.

**Method comparison (same 50 weights, same start):**
- Gradient descent and hill climbing end on the same loss (0.6159) and almost the same weights. That fits the theory: the cross-entropy of logistic regression is convex, so there is one optimum and both reach it. Hill climbing is just slower: one weight at a time, 11 076 loss evaluations and 15 min vs 178 s for GD (and GD was already there after ~30 s).
- Simulated annealing with the same budget is worse (0.6179). On a convex problem accepting worse steps only costs time: there is no local optimum to escape, so the random worse steps early on (start temperature: half of the worse steps accepted) must be undone later.
- With 818 weights (piece-square tables) local search is no longer practical (each weight one at a time over 2.9M positions), gradient descent does it in 6 epochs of minibatches. So: local search (L3) works for a few weights and gives the same answer, gradients (L4) scale.

**What the tuning learned (readable, like the planned E4 heatmap for the network):** passed pawns are worth much more the further they are (endgame +44 cp on rank 4 up to +446 on rank 7), the pawn shield helps in the middlegame (+25) but not in the endgame (-22, the king must be active), open files at the own king cost 40 cp in the middlegame, bishop pair +48 / +74, being on move +27 / +33, rooks on open files +45 in the middlegame, doubled pawns -73 in the endgame.

**Caveat (honest):** the middlegame piece values are very small (pawn 13, rook -19 cp) and the endgame values very large (queen 1531). The phase itself is computed from the same pieces, so piece value and phase are mixed up in a linear model (correlated features). The blend at a typical phase is still sensible (pawn ~106 cp at phase 12). Also, 11.7% of the labels are mates (0 or 1), which a static evaluation can't predict.

**Next:** matches with the same search (tuned vs hand-picked Combined, tuned vs network): does a lower loss give more Elo? The engine keeps NNUtility, TunedUtility is the baseline for the report and Plan B.


## Policy labels: the "one best move" label is often too strict (08/12)

**Why:** idea from Max (Stockfish labels for value + policy, the policy picks among the best ~5 moves). Value and policy are already trained on Stockfish labels (Lichess eval DB), but the policy label is only the first variation (pvs[0]). The database often stores more variations with their score, so we checked how often and how close they are.

**Result (first 1M positions):** 44% of the positions have 2 or more variations in the deepest evaluation (73% in some evaluation). When there is a 2nd move, it is within 20 cp of the best in 57% of the cases (median gap 15 cp): practically just as good.

**What that means:** the policy is trained as if only one move is right, so it is punished for choosing an almost equal move, and its top-1 of 22% underestimates how often it picks a good move. A soft label (probability over the top-k moves, e.g. softmax of their cp / T) would fit the data better. This needs no new Stockfish runs, only rebuilding the shards with the extra variations.

**On "only search the policy's top 5" (hard pruning):** our policy has the best move in its top 3 only 46% of the time (legal moves, test set), so pruning to the top 5 would remove the best move in a large share of positions and hurt tactics. A safer version is a reduction instead of pruning (E3: low-policy moves 1 ply shallower, re-searched when they look good). For the report as a designed idea with this number as the reason.

**Caveat:** first 1M lines of the file only, before the quiet filter (the shards keep quiet positions only).


## Phase 6 - The tuned evaluation wins clearly against the hand-picked one (10/12)

**Result (40 games, same search, 1 s/move):** tuned evaluation (piece-square version) vs hand-picked CombinedUtility +35 =4 -1, 92.5%, **about +436 Elo** (95% roughly +310 to +830). Same thinking time on both sides (1.04 s per move), so the gain is the evaluation, not speed.

**Why so large:**
- The hand-picked weights mix scales (material in pawns, mobility as a raw move count x0.5, king safety as a count) and switch on the move number, which says little about the position. The tuned weights are all in centipawns and blend by the material on the board.
- The tuned evaluation knows things Combined doesn't have at all: passed pawns by rank, pawn structure, rooks on open files, piece-square tables for every piece, the king going forward in the endgame. Combined has no endgame knowledge, which fits the earlier observation that Combined games drag on (125.5 plies vs Stockfish skill 0); here the games are 74.7 plies on average.
- The offline loss already showed it (test 0.6291 -> 0.6127), the match shows that a lower loss also means stronger play.

**For the report:** Elo ladder with the same search: hand-picked Combined -> tuned handcrafted +436 -> network (match B still to do). Together with the method comparison (GD = hill climbing on a convex loss, annealing worse, only gradients scale to 818 weights) this is the Phase 6 story. Caveat: 40 games, and at 92.5% the margin is wide, the direction is certain (only 1 loss).


## Blunder 13. Nb5: horizon effect, and the think controller stops too early with long time (12/12)

**What:** in a game vs full-strength Stockfish 19 (En Croissant, Maarten) our engine played 13. Nb5?? (-0.6 -> -4.2, best h3), after which Bxh2+ Kh1 Qh6 gives a mate on the h-file. Maarten saw a similar strange knight move with black.

**Why (two causes):**
- **Horizon effect, odd-even.** Up to depth 4 the best move switches between two knight moves: Nxd5 (odd depths, grabs a pawn) and Nb5 (even depths, attacks the queen on d6). The refutation (a king attack with checks on the h-file) lies deeper. From depth 5 the engine drops Nb5. So the "knight problem" is a knight move that wins something within the horizon while the counterattack falls behind it, not a bug in the knight itself.
- **The think controller stops after depth 4 even with 15 s budget (1.7 s used).** It was trained only on positions searched with a 1 s budget, where depth 4 is the normal end, so it learned "stop at depth 4" and does not generalise to longer budgets (features like depth are absolute). On the 30+0.5 clock (budget ~1.15 s, close to training) this costs nothing, but in a GUI with long time it throws the extra time away.

**Fixes (ideas, not done):** search: check extension and checks in the first quiescence ply (Maarten), so a king attack made of checks is seen earlier. Controller: never stop before a minimum share of the budget (e.g. 50%), or retrain with several budgets.

**Caveat:** one position, searched in Claude's workspace (other speed than the laptop: depth 5 at 3.8 s there).


## Second blunder 14...Ng4: same pattern, the controller is the main cause in GUI games (13/12)

Engine as black vs Stockfish 19 played 14...Ng4?? (+1.30 -> +7.24), a knight sacrifice for an attack on the king that does not work. Same pattern as 13. Nb5: at depth 2-3 the knight move looks best (the refutation is behind the horizon), from depth 4 (1.2 s in Claude's workspace) the engine plays Re8 instead. The full engine stopped after depth 3 and **0.3 s of a 15 s budget**: the think controller saw the same best move at depth 2 and 3 ("stable") and stopped. Trained only with a 1 s budget, it doesn't use longer budgets. So in both games the blunder disappears with 1-2 s of plain fixed-time search: with long GUI time the controller is the main cause, the horizon effect the underlying one.

For the report: a learned component that is fine inside its training distribution (1 s budget, +70 Elo on the clock) can fail outside it (long budgets). Fix: a minimum share of the budget before the controller may stop, or training with several budgets.


## Think controller fix: use long budgets (14/12)

**Change:** the controller may only stop once less than 1 s of the budget is left (TRAINED_BUDGET = 1.0, the budget it was trained with). Why: with 15 s per move it stopped after 0.3-1.7 s, which caused the blunders 13. Nb5 and 14...Ng4. With a 1 s budget the rule never applies, so the controller behaves exactly as when it was trained and measured (+70 Elo on 30+0.5, the ~1720 vs Stockfish 1800 stay valid).

**Result:** with 15 s both blunders are gone: Qxd5 (-0.80, close to the best h3 -0.52) instead of Nb5 (-3.77), and c3 (+1.75, close to the best Re8 +1.43) instead of Ng4 (+4.68).

**Still open:** at short time (1 s) the search still reaches only depth 3-4 and plays the knight moves: that is the horizon effect, which Maarten is fixing in the search (check extension, checks in quiescence). Measure the two changes separately. Clock check (30+0.5) still to run to confirm nothing changed there.


## Phase 8 - Final Elo and what each part is worth (18/12)

**Final engine: ~1890 Elo** (63.1% vs Stockfish 1800 on 30+0.5, 80 games, 95% ~1820-1975). On 08/12 the same measurement gave ~1720, so Maarten's search work since then (check extension, transposition table, quiescence clamp, passed pawns, LMR, null move, policy-guided reductions, PVS) added roughly +170, with wide margins.

**Ablation (each part switched off once, 40 games each, vs Stockfish 1800):**
- **Clearly real (outside the noise):** the evaluation. Network -> tuned handcrafted: -261 Elo. Network -> hand-picked Combined: -431 Elo. The order hand-picked < tuned < network matches the offline test losses (0.6291 > 0.6127 > 0.5947) and the Phase 6 match (+436 tuned vs Combined).
- **Probably real:** the think controller (-146 without it, margins just touch). Fits the Phase 5 result (+70 on the clock) and the 14/12 fix. Without the controller the engine also used less time per move (0.88 vs 0.99 s): the controller thinks longer where it matters.
- **Within the noise (40 games = about +-100 Elo):** selective search (-110), policy-guided reductions E3 (-102), pawn extras (-76), transposition table (+34), the whole policy network (+5). The two policy results even contradict each other (E3 off -102, all of the policy off +5), which shows that 40 games cannot separate effects of this size. Maarten's own self-play tests (17/12, +35 to +70 per part, all within the noise) say the same: none of these parts makes the engine worse, their exact value is not measurable with this many games.
- **TT without gain:** a possible reason is that the table is cleared before every move (one table per move), so it only helps within one search, and in Python the hashing costs time.

**For the report:** the learned evaluation is the biggest single factor (~+260 vs a tuned handcrafted one, ~+430 vs hand-picked), then the search as a whole (~+435 in the 08/12 ablation), then the think controller (~+70 to +150). Selective-search details and the policy give no measurable gain at this sample size: state that honestly with the margins. Also: the white/black gap of 08/12 (28.7% vs 48.7%) is now the other way round (75% white, 51% black), so it was mostly noise or opening-dependent.
\r\n