# Results

Every measurement: date, commit, what changed, settings, result.
The report graphs and tables are made from this file.

## Baseline (old engine from last year, with orientation fix in material_utility)

| Date | Commit | Test | Settings | Result |
|---|---|---|---|---|
| 20/11 | c62f345 | bench | depth 3 | 20 330 evals (leaf nodes), 2.85 s, 7 128 evals/s |
| 20/11 | c62f345 | tactics | WAC 1-50, 5 s, depth 3 | 27/50 (54%) |
| 20/11 | c62f345 | match | 20 games vs Stockfish skill 0 (0.1 s/move), agent depth 3 | +1 =2 -17, score 10%, Elo diff -382 (white 0/10, black 2/10; symmetry test OK) |

## Search

| Date | Commit | Technique | bench (nodes / time, depth 3) | tactics | match |
|---|---|---|---|---|---|
| 20/11 | abe95f7 | One alpha-beta copy at the root + node counter | 22 046 nodes / 2.62 s, same moves as baseline | - | - |
| 27/11 | 75d8495 | Maarten: quiescence, terminal states, time management, move ordering | 72 811 nodes / 9.82 s (incl. quiescence nodes, not comparable to 22 046) | 32/50 (+5) | - |
| 04/12 | 28ee05a (merge of 1ffaee4 into value-net) | Maarten: iterative deepening (depth 1, 2, 3, best move of the previous iteration searched first) | 86 175 nodes / 13.06 s, 6 598 nodes/s (nodes of all iterations together, +18% vs 72 811) | - | - |

## Data (value and policy network)

| Date | Commit | Dataset | Settings | Result |
|---|---|---|---|---|
| 28/11 | 64343ac | Lichess eval database, test run | `--limit 1000000`, every 100th line | 10 000 lines read: 7 286 kept, 2 714 skipped as noisy (27%: in check or best move is a capture), 0 broken; 7 129 / 82 / 75 |
| 28/11 | 64343ac | Lichess eval database, full run (`data/shards`) | every 100th line of the whole file, quiet positions only, split 98/1/1 via FEN hash | 2 927 057 positions: train 2 868 353 / val 29 289 / test 29 415 (97.99 / 1.00 / 1.00%); mates 11.7%; median cp 0; ~21 pieces per position; 21 min; TODO: kept / skipped noisy from the terminal output |
| 05/12 | policy-net branch (05/12 evening) | Lichess eval database, full run (`data/shards_10`) | every 10th line of the whole file (`--sample-every 10`), same filters and FEN-hash split as data/shards (so the old test positions stay test positions) | 417 210 000 lines read (whole file): 29 265 437 kept (7.0%), 12 515 633 skipped as noisy (in check or best move a capture), 5 168 broken; train 28 680 446 (29 shards) / val 292 135 / test 292 856; ~54 min (from the shard file times; overnight, laptop otherwise idle); ~600 MB on disk; log results/build_shards_10.log |

## Evaluation

| Date | Commit | Utility | bench | tactics | match |
|---|---|---|---|---|---|
| 04/12 | 28ee05a | CombinedUtility (reference before Phase 3c) | depth 3: 86 175 nodes / 13.06 s, 6 598 nodes/s | - | - |
| 04/12 | 8d90c67 | NNUtility check (scripts/check_nn_utility.py, 2 000 positions from random games) | numpy vs torch: max logit difference 1.91e-06; symmetry 0/2 000 asymmetric; start position +0.18 pawns; board_value alone 31 407 evals/s (31.8 us) | - | - |
| 04/12 | 8d90c67 | NNUtility | depth 3: 117 297 nodes / 9.64 s, 12 172 nodes/s (vs Combined 86 175 / 13.06 s, 6 598 nodes/s: 1.84x faster per node, +36% nodes, -26% time) | WAC 1-50, 5 s, depth 3: 32/50 (64%) in 25 s | vs CombinedUtility (same search, depth 3, max 5 s/move, 20 games, colours alternated): +10 =9 -1, score 72%, Elo diff +168 (NN as white +5 =4 -1, as black +5 =5 -0); results/match_20261204_1154.pgn |
| 04/12 | 8d90c67 | CombinedUtility (same commit, fair comparison) | see 28ee05a row | WAC 1-50, 5 s, depth 3: 32/50 (64%) in 54 s; 28 solved by both, only NN: 017, 019, 026, 033; only Combined: 006, 030, 042, 043 | see NNUtility row |
| 04/12 | bd2511a (main: + killers/history, mate with ply, repetition) | NNUtility vs CombinedUtility, fixed time | - | - | 1 s per move, depth cap 20 (time decides the depth), 20 games, colours alternated: +9 =11 -0, score 72%, Elo diff +168 (NN as white +5 =5 -0, as black +4 =6 -0); one En Croissant game vs Stockfish ran in parallel around game 14 (CPU shared); results/match_20261204_1222.pgn |
| 05/12 | bd2511a | NNUtility (whole engine: network + new search) vs Stockfish | - | - | Stockfish skill 0 (0.1 s/move), our agent 1 s/move, depth cap 20, 20 games: +15 =5 -0, score 88%, Elo diff +338 (white +10 =0 -0, black +5 =5 -0); baseline c62f345 was +1 =2 -17 (-382, depth 3, 5 s/move); results/match_20261205_0938.pgn |
| 05/12 | bd2511a | NNUtility (whole engine) vs Stockfish UCI_Elo 1800 | - | - | both 1 s/move, depth cap 20, 40 games: +2 =16 -22, score 25%, Elo diff -191 (95% margin about -290 to -110) -> our Elo about 1610 (about 1510-1690) at 1 s/move on Yorrit's laptop; white +1 =10 -9, black +1 =6 -13; first 20 games 17.5%, last 20 games 32.5%; results/match_20261205_0956.pgn |

## Value network

| Date | Commit | Data | Label | Network | Settings | Baseline loss | Test loss | Test accuracy | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 28/11 | b9b0373 | data/shards_test (7 129) | sigmoid(cp/400) | 768-128-32-1 | lr 0.001, batch 512, 3 epochs, wd 0 | 0.6842 | 0.6578 | 58.33% (36 clear positions, not reliable) | pipeline test only |
| 28/11 | b9b0373 | data/shards (2 868 353) | sigmoid(cp/400) | 768-128-32-1 | lr 0.001, batch 512, 5 epochs, wd 0, CPU ~1.2 min/epoch | 0.6923 | 0.6035 | 89.54% | best epoch 5 (valid 0.6031); still improving; perfect-prediction floor 0.563 -> 69% of the reducible loss removed; plot results/value_training_process.png |
| 28/11 | 72c8479 + epochs 30 | data/shards (2 868 353) | sigmoid(cp/400) | 768-128-32-1 | lr 0.001, batch 512, 30 epochs, wd 0, CPU ~55 s/epoch (27.5 min) | 0.6923 | 0.6037 | 90.07% | best epoch 11 (valid 0.6025), after that valid loss rises to 0.6054 while train loss keeps falling (0.5974 -> 0.5939): mild overfitting; leader = epoch 11 exported; same test loss as 5 epochs (0.6035) -> more epochs don't help; 68.5% of the reducible loss removed; log results/train_30ep.log |
| 05/12 | 15baa4c (working tree: batched unpacking + train_value.py command line options) | data/shards (2 868 353) | sigmoid(cp/400) | 768-256-64-1 | lr 0.001, batch 512, 12 epochs, wd 0, CPU 28 s/epoch (5.5 min) | 0.6923 | 0.6026 | 90.31% | model selection; best epoch 6 (valid 0.6021), then valid loss rises to 0.6052 while train loss keeps falling (0.5965 -> 0.5919); 69.4% of the reducible loss removed (v1 68.5%); nn/value_weights_h256-64_wd0_sigmoid.npz; log results/train_h256-64.log |
| 05/12 | 15baa4c (working tree) | data/shards (2 868 353) | sigmoid(cp/400) | 768-128-32-1 | lr 0.001, batch 512, 12 epochs, wd 1e-4 (Adam L2), CPU 29 s/epoch (5.9 min) | 0.6923 | 0.6079 | 88.10% | model selection; best epoch 12 (valid 0.6077); train loss 0.6083 = valid loss: no overfitting but higher loss than v1 (65.3% of the reducible loss removed); nn/value_weights_h128-32_wd0.0001_sigmoid.npz; log results/train_wd1e-4.log |
| 05/12 | 15baa4c (working tree) | data/shards (2 868 353) | linear: clip(cp, +-1000) scaled to [0, 1] | 768-128-32-1 | lr 0.001, batch 512, 12 epochs, wd 0, CPU 18 s/epoch (3.6 min) | 0.6923 | 0.6055 | 90.80% | model selection; best epoch 10 (valid 0.6050); loss NOT comparable with the sigmoid rows (other targets), accuracy on a slightly other set of clear positions (|cp| > 100 instead of ~80); to be judged by a match vs v1; nn/value_weights_h128-32_wd0_linear.npz; log results/train_linear.log |
| 06/12 | policy-net branch (05/12 evening) | data/shards_10 (28 680 446) | sigmoid(cp/400) | 768-256-64-1 | lr 0.001, batch 512, 12 epochs, wd 0, CPU 223 s/epoch (44.7 min) | 0.6923 | 0.5943 | 92.46% | 10x more data; best epoch 12 (valid 0.5939), train 0.5929 ~ valid: no overfitting and still improving slowly; 75.8% of the reducible loss removed (same net on 2.9M: 69.4%); test set = 292 856 positions of the same kind as the old test set (see note below); nn/value_weights_h256-64_wd0_sigmoid_shards_10.npz; log results/train_h256-64_shards_10.log |
| 06/12 | policy-net branch (05/12 evening) | data/shards_10 (28 680 446) | sigmoid(cp/400) | 768-128-32-1 | lr 0.001, batch 512, 12 epochs, wd 0, CPU 150 s/epoch (30.1 min) | 0.6923 | 0.5965 | 91.48% | 10x more data; best epoch 11 (valid 0.5961), train 0.5960 = valid: no overfitting; 74.1% of the reducible loss removed (same net on 2.9M: 68.5%); better than 256-64 on 2.9M (0.6026); nn/value_weights_h128-32_wd0_sigmoid_shards_10.npz; log results/train_h128-32_shards_10.log |

Batched unpacking (nn/dataset.py, 05/12): 128-32 now 18-29 s per epoch vs ~55 s before (30-epoch run of 28/11), 1.9-3.1x faster; the spread between the two 128-32 runs (29 vs 18 s) is probably other load on the laptop.
Speed of the 256-64 network in the engine (05/12, scripts/check_nn_utility.py, 2 000 positions from random games): numpy vs torch max logit difference 1.91e-06, symmetry 0/2 000, start position +0.10 pawns, board_value 26 703 evals/s (37.4 us) vs v1 31 407 evals/s (31.8 us): 15% slower.

Model size x data size (06/12, test loss, sigmoid label, 12 epochs): 128-32: 0.6037 (2.9M) -> 0.5965 (29M); 256-64: 0.6026 (2.9M) -> 0.5943 (29M). The 29M test set is 10x bigger than the 2.9M one but drawn the same way (same file, same filters, same FEN-hash split, and it contains all old test positions); both baselines are 0.6923, so the numbers compare well, but not on exactly the same positions. Epoch time scales linearly with the data: 256-64 28 s (2.9M) -> 223 s (29M).

## Value network - model selection matches (vs v1, same search)

| Date | Commit | Candidate vs v1 (nn/value_weights.npz, 128-32 sigmoid) | Settings | Result |
|---|---|---|---|---|
| 05/12 | 15baa4c (working tree) | 256-64 sigmoid (nn/value_weights_h256-64_wd0_sigmoid.npz) | 1 s per move, depth cap 20, 20 games, openings 0-9, colours alternated | +6 =11 -3, score 57.5%, Elo diff +53 (95% margin about -53 to +168: not significant); 256-64 as white +2 =7 -1, as black +4 =4 -2; results/match_20261205_1248.pgn, results/match_h256-64_vs_v1.log; extended with 20 games on openings 10-19 (see next row) |
| 05/12 | 15baa4c (working tree) | 128-32 linear label (nn/value_weights_h128-32_wd0_linear.npz) | 1 s per move, depth cap 20, 20 games, openings 0-9, colours alternated | +3 =10 -7, score 40%, Elo diff -70 (95% margin about -196 to +39); linear as white +2 =7 -1, as black +1 =3 -6; results/match_20261205_1322.pgn, results/match_linear_vs_v1.log -> not better than v1, dropped |
| 05/12 | 15baa4c (working tree) | 256-64 sigmoid, part 2 | 1 s per move, depth cap 20, 20 games, openings 10-19 (--first-opening 10), colours alternated | +6 =12 -2, score 60%, Elo diff +70 (95% margin about -26 to +180); results/match_20261205_1425.pgn, results/match_h256-64_vs_v1_part2.log |
| 05/12 | 15baa4c (working tree) | 256-64 sigmoid, both parts together | 40 games, 20 openings, each with both colours | +12 =23 -5, score 58.75%, Elo diff +61 (95% margin about -9 to +137); 256-64 as white +5 =13 -2, as black +7 =10 -3 -> chosen as the new network (v2) |

## Policy network (Phase 4)

| Date | Commit | Test | Settings | Result |
|---|---|---|---|---|
| 05/12 | policy-net (uncommitted) | Policy labels in data/shards (test shard) | best move = from * 64 + to, quiet positions only (best move is never a capture) | 29 415 positions, 1 713 different moves used as label (of 4 096 classes); 5 000/5 000 checked labels are legal in the rebuilt position (26 = promotion without capture); most frequent label e1g1 (O-O) = 1.51% (always-predict-it baseline); on average 28.7 quiet legal moves per position -> random order top-1 4.85%, top-3 13.94% |
| 05/12 | policy-net (uncommitted) | Train policy, head full (results/train_policy_full.log) | PolicyNetwork(256, "full"): 768 -> 256 -> 4096, CrossEntropyLoss, Adam lr 0.001, batch 512, 10 epochs, data/shards (2 868 353 train) | baseline (move frequencies) test loss 6.4880, top-1 1.51%; best epoch 10 (valid 2.7575, still dropping ~0.005/epoch); train loss 2.6083; **test loss 2.7615, top-1 21.72%, top-3 45.37%** (over all 4 096 outputs); 171 s/epoch, 28.5 min; nn/policy_weights_full_h256_wd0.npz |
| 05/12 | policy-net (uncommitted) | Train policy, head fromto (results/train_policy_fromto.log) | PolicyNetwork(256, "fromto"): 768 -> 256 -> 64 + 64, score = from + to, rest identical | best epoch 10 (valid 4.2912, still dropping ~0.02/epoch); train loss 4.2335; **test loss 4.2778, top-1 10.52%, top-3 22.44%**; 55 s/epoch, 9.2 min; nn/policy_weights_fromto_h256_wd0.npz |
| 05/12 | policy-net (uncommitted) | check_policy, full head (29 415 test positions, among the LEGAL moves) | nn/policy_weights_full_h256_wd0.npz | numpy vs torch max diff 9.54e-06, symmetry 0/500; **all legal: top-1 22.14%, top-3 46.05%; quiet: top-1 22.14%, top-3 46.08%**; handcrafted order (quiet, empty killers/history) top-1 7.42%, top-3 17.91%; random (quiet) top-1 4.79%, top-3 13.70%; 26 466 calls/s (37.8 us per call, 28.9 moves) |
| 05/12 | policy-net (uncommitted) | check_policy, fromto head | nn/policy_weights_fromto_h256_wd0.npz | numpy vs torch 1.14e-05, symmetry 0/500; all legal: top-1 17.19%, top-3 36.57%; quiet: top-1 17.20%, top-3 36.59%; 15 608 calls/s (64.1 us per call) |
| 05/12 | policy-net (uncommitted) | bench depth 4, nn (v2), handcrafted order | 10 bench positions | 198 545 nodes, 16.67 s (11 908 nodes/s); cut-offs 14 777, on first move 13 344 (**90.3%**) |
| 05/12 | policy-net (uncommitted) | bench depth 4, nn (v2) + policy (full head = nn/policy_weights.npz, policy_min_depth 2) | 10 bench positions | 201 314 nodes (+1.4%), 18.74 s (+12%, 10 741 nodes/s); cut-offs 15 083, on first move 13 565 (**89.9%**); per position: fewer nodes in 1, 2, 4, 6, 9, 10; more in 3 (+26%), 7, 8; position 5 identical (61 818) |
| 05/12 | policy-net (uncommitted) | analyze_ordering depth 4, handcrafted order (scripts/analyze_ordering.py, run by Claude in the cloud workspace; node counts identical to Yorrit's bench) | 10 bench positions, nn v2 | 198 545 nodes; nodes with depth >= 2 (where the policy is used): 1 463 = 0.8%, depth 1 7.5%, depth 0 22.9%, quiescence 68.9%; cut-offs depth 3/2/1: 318/725/13 734, first move 91.2/76.3/91.0%; cut-off move at depth >= 2: capture 73.5%, killer 18.1%, check 5.9%, other quiet 2.4%; quiet/killer/check cut-off moves at depth >= 2 (276): first among the quiet moves in handcrafted order (killers + history) 83.3% vs policy alone 24.3% (top-3 94.2 vs 65.9%); position 5: all 129 cut-offs at depth >= 2 are captures |
| 05/12 | policy-net (uncommitted) | analyze_ordering depth 4, policy order | same | 201 314 nodes; depth >= 2 cut-offs: capture 76.0%, killer 18.3%, check 3.2%, quiet 2.5%; quiet/killer/check cut-off moves (241): handcrafted first 73.0% vs policy alone 38.6%; 1 430 policy calls = 0.13 s (0.6% of the search time) |
| 05/12 | policy-net (uncommitted) | analyze_ordering depth 5, handcrafted order | same | 1 324 165 nodes; depth >= 2 nodes 1.2%, quiescence 57.1%; cut-off move at depth >= 2: capture 86.1%, killer 10.1%, check 3.0%, quiet 0.7%; quiet/killer/check cut-off moves (2 041): handcrafted first 89.2% vs policy alone 28.3% |
| 05/12 | policy-net (uncommitted) | analyze_ordering depth 5, policy order | same | **1 380 933 nodes (+4.3%)**; depth >= 2 cut-offs: capture 85.1%, killer 13.5%, check 0.5%, quiet 1.0%; quiet/killer/check cut-off moves (2 253): handcrafted first 60.9% vs policy alone 29.4%; 16 337 policy calls = 1.38 s (1.2% of the search time) |
| 05/12 | policy-net (uncommitted) | compare_orderings depth 4, bench (scripts/compare_orderings.py, Claude's workspace; variants checked against MinimaxAgent) | 10 bench positions | handcrafted 198 545; replace (current policy=) 201 314 (+1.4%); replace_keepchecks 193 133 (-2.7%); tiebreak 193 589 (-2.5%); root 198 460 (-0.0%) |
| 05/12 | policy-net (uncommitted) | compare_orderings depth 5, bench | 10 bench positions | handcrafted 1 324 165; replace 1 380 933 (+4.3%, fewer in 4 / more in 6); replace_keepchecks 1 297 055 (-2.0%); tiebreak 1 303 306 (-1.6%); root 1 314 191 (-0.8%) |
| 05/12 | policy-net (uncommitted) | compare_orderings depth 4, game positions | data/ordering_positions.txt: 115 positions (ply 20/40/60 of the 40 games 256-64 vs v1) | handcrafted 3 523 266; replace 3 318 458 (**-5.8%**, fewer in 77 / more in 36); replace_keepchecks 3 277 859 (**-7.0%**, 84 / 28); tiebreak 3 276 540 (**-7.0%**, 85 / 28); root 3 371 726 (-4.3%, 72 / 31) |
| 05/12 | policy-net (uncommitted) | compare_orderings depth 4 vs 5, first 40 game positions | same file, --limit 40 | depth 4: handcrafted 1 303 140, tiebreak 1 231 321 (-5.5%, 26 / 13), replace_keepchecks 1 231 721 (-5.5%, 28 / 10); depth 5: handcrafted 7 535 238, tiebreak 7 332 951 (**-2.7%**, 28 / 12), replace_keepchecks 7 378 428 (-2.1%, 26 / 13) |


## Value network - same test set and matches vs v2 (06/12)

Same test positions for all networks (scripts/eval_value.py, AI-assisted; same loss and accuracy as train_value.py via ValueLearner.test; log results/eval_value_2x2.log):

| Network | Data | data/shards test (29 415; baseline 0.6923, floor 0.5630) | data/shards_10 test (292 856; baseline 0.6923, floor 0.5616) |
|---|---|---|---|
| 128-32 (v1) | 2.9M | 0.6037 / 90.07% / 68.6% | 0.6032 / 89.82% / 68.2% |
| 256-64 (v2) | 2.9M | 0.6026 / 90.31% / 69.4% | 0.6022 / 90.24% / 68.9% |
| 128-32 | 29M | 0.5972 / 91.61% / 73.6% | 0.5965 / 91.48% / 73.2% |
| 256-64 | 29M | 0.5947 / 92.51% / 75.5% | 0.5943 / 92.46% / 75.0% |

(test loss / accuracy on clear positions / share of the reducible loss baseline -> floor removed; the order is the same on both test sets)

| Date | Commit | Candidate vs v2 (nn/value_weights.npz = 256-64 on 2.9M) | Settings | Result |
|---|---|---|---|---|
| 06/12 | policy-net branch | 256-64 on 29M (nn/value_weights_h256-64_wd0_sigmoid_shards_10.npz), part 1 | 1 s per move, depth cap 20, 20 games, openings 0-9 | +8 =10 -2, 65%, Elo diff +108 (95% about +2 to +237); results/match_20261206_0657.pgn, results/match_shards10_vs_v2.log |
| 06/12 | policy-net branch | 256-64 on 29M, part 2 | same, openings 10-19 (--first-opening 10) | +6 =13 -1, 62.5%, +89 (95% about +1 to +189); results/match_20261206_0732.pgn, results/match_shards10_vs_v2_part2.log |
| 06/12 | policy-net branch | 256-64 on 29M, both parts | 40 games, 20 openings, both colours | **+14 =23 -3, 63.75%, about +98 Elo (95% about +30 to +175)**; as white +9 =9 -2, as black +5 =14 -1 -> clearly better than v2 |
| 06/12 | policy-net branch | 128-32 on 29M (nn/value_weights_h128-32_wd0_sigmoid_shards_10.npz) | 1 s per move, depth cap 20, 20 games, openings 0-9 | +6 =13 -1, 62.5%, +89 (95% about +1 to +189); as white +2 =7 -1, as black +4 =6 -0; results/match_20261206_0803.pgn, results/match_128-32_shards10_vs_v2.log |
| 06/12 | policy-net branch | Head-to-head: 256-64 on 29M vs 128-32 on 29M, part 1 | 1 s per move, depth cap 20, 20 games, openings 0-9 | 256-64: +1 =16 -3, 45%, -35 (95% about -108 to +35); results/match_20261206_0854.pgn, results/match_256_vs_128_shards10.log |
| 06/12 | policy-net branch | Head-to-head, part 2 | same, openings 10-19 (--first-opening 10) | 256-64: +6 =11 -3, 57.5%, +53 (95% about -53 to +168); results/match_20261206_0934.pgn, results/match_256_vs_128_shards10_part2.log |
| 06/12 | policy-net branch | Head-to-head, both parts | 40 games, 20 openings, both colours | **256-64: +7 =27 -6, 51.25%, about +9 Elo (95% about -55 to +73): equal strength**; 256-64 as white +4 =12 -4, as black +3 =15 -2 -> by the rule set beforehand (128-32 only if 256-64 scores 40% or less) 256-64 on 29M becomes v3 |

## Policy network (Phase 4) - final, with value network v3

| Date | Commit | Test | Settings | Result |
|---|---|---|---|---|
| 06/12 | policy-net (after merge 4386ad7, Phase 4 changes not yet committed) | compare_orderings depth 4, handcrafted vs tiebreak (= MinimaxAgent(policy=NNPolicy()) since 06/12), run by Yorrit | v3 (nn/value_weights.npz), policy full head (nn/policy_weights.npz), data/ordering_positions.txt (115 game positions) | handcrafted 3 123 017 nodes; tiebreak 3 040 890 (**-2.6%**, fewer in 75 / more in 39 positions); 335 s / 313 s |


## Phase 5 - Time model, think-controller hook, clock matches (06/12)

| Date | Commit | Test | Settings | Result |
|---|---|---|---|---|
| 06/12 | think-controller (before commit) | Default settings play exactly as before: old vs new calculate_move (budget + maximum, should_continue hook, controller=None, max_factor=1.0), checked by Claude | 10 bench positions + first 20 of data/ordering_positions.txt, with and without policy = 60 searches, v3 + policy full head, fixed depth 3 and 4 | **60/60 identical at depth 3 and at depth 4** (best move, total nodes, and per depth move/score/nodes); nodes 326 479 = 326 479 (depth 3), 1 750 441 = 1 750 441 (depth 4); deadline identical for 14 time settings (no clock, movetime, wtime/btime with and without increment/movestogo, time_limit_move 1 and 15 s) |
| 06/12 | think-controller (before commit) | Hook works with a test controller (stop when the best move is the same for 3 depths), checked by Claude | max_factor 3 with clock 30+0.5 / 2 without clock / movetime 0.5 s | controller called after every finished depth with (elapsed, budget, maximum) = (.., 1.0, 3.0) / (.., 1.0, 2.0) / (.., 0.5, 0.5); search stopped at maximum 3.03 s / 2.01 s / 0.55 s; time per depth stored (example: depth 3 0.21 s, depth 4 1.57 s) |
| 06/12 | think-controller | compare_orderings on the laptop with the new calculate_move (run by Yorrit) | depth 3, 10 bench positions, v3 + policy full head | check OK (handcrafted and tiebreak variants match MinimaxAgent); handcrafted 45 055 nodes, tiebreak 45 810 (+1.7%), replace 46 233 (+2.6%), replace_keepchecks 45 810 (+1.7%), root 46 556 (+3.3%); 3 s each -> engine runs unchanged on the laptop (bench positions are tactical, see Phase 4: not used for conclusions about the order) |
| 06/12 | think-controller (before commit) | match.py --clock smoke test (Claude's test machine, not the laptop) | --clock 10+0.2 vs Stockfish UCI_Elo 1800 (Stockfish on the same clock), 2 games | runs, no time losses; average time per move ours 0.332 s, Stockfish 0.365 s; %emt per move in the PGN |
| 06/12 | think-controller (before commit) | build_think_table.py test (Claude's test machine, not the laptop) | 4 positions, cap 2 s, Stockfish depth 14 | 20 504 candidate positions in results/match_*.pgn (train 15 056 / val 2 093 / test 3 355, split by game); ~2.3 s per position (search 2.0 s + Stockfish 0.2-0.4 s); deepest finished depth: d3 1, d4 3 -> time per position on the laptop still to measure |
| 06/12 | think-controller | Clock smoke test on the laptop (run by Yorrit) | --clock 30+0.5, v3 + policy, no depth cap, vs Stockfish UCI_Elo 1800 on the same clock, 4 games | +2 =1 -1 (62%), no time losses; **average time per move ours 0.872 s** (191 moves), Stockfish 1.073 s (190 moves); results/match_20261206_1132.pgn, results/match_clock_smoke.log |
| 06/12 | think-controller | build_think_table.py on the laptop (run by Yorrit, still running) | all 20 678 positions of results/match_*.pgn (train 15 138 / val 2 185 / test 3 355), cap 4 s, Stockfish depth 14, random order | **4.16 s per position** (~870 per hour; all 20 678 would take ~24 h, not needed); snapshot at 14:28: 2 454 positions (train 1 818 / val 246 / test 390); results/build_think_table.log |
| 06-07/12 | think-controller | build_think_table.py finished on the laptop (run by Yorrit) | same settings; stopped with Ctrl+C at 7 348 positions (06/12 evening, travel), resumed with the same command (skips finished positions) | **all 20 678 positions done** 07/12 13:45; second part 13 330 positions in 923.8 min (4.16 s per position); no broken lines, no duplicates; deepest finished depth (second part): d3 689, d4 6 151, d5 3 740, d6 2 087, d7 528, d8+ 135 |
| 06-07/12 | think-controller | Laptop load check on the table (Claude): nodes/s per row in file order, rolling median over 51 rows vs normal speed (75th percentile of the medians) | positions were shuffled before the run, so a slow stretch of rows = busy laptop, not harder positions | normal ~14 800-15 100 nodes/s; slow stretches 06/12 ~14:30-15:05 (40-65% speed), ~16:00-16:15 and ~16:40-17:15 (70-80%): **1 929 rows below 0.85x normal** (moves and Stockfish scores fine, times too long) |
| 07/12 | think-controller | Redo of the busy-laptop rows (run by Yorrit) | busy rows moved to data/think_table_busy.jsonl, full backup data/think_table_full.jsonl, same build command | **1 929 positions in 133.7 min** (14 400 nodes/s median, 0 rows below 0.85x); final table 20 678 rows, 56 borderline rows left out by the filter -> **20 622 positions from 281 games** (train 15 098 / val 2 180 / test 3 344) |

## Phase 5 - What the table says before training (snapshot 2 454 positions, 06/12)

Analysis by Claude on the snapshot of data/think_table.jsonl. Loss = expected-score loss vs Stockfish depth 14 (sigmoid(cp/400)), ACPL = centipawn loss (capped at 1000 per move).

**Correction (07/12):** the average depths in this table are wrong: the K+Q vs K row (12 711 depths) added ~5 to every average. scripts/analyze_think_table.py keeps at most 30 depths per row; on the same snapshot the averages are 2.8-4.6 (see the full-table section below). The other numbers are not affected.

| Question | Result |
|---|---|
| Deepest finished depth within 4 s | d3 125, d4 1 167, d5 679, d6 378, d7 85, d8+ 20 (one K+Q vs K position runs to depth 12 711: every move is an immediate draw, the search is trivial) |
| Median time until depth 3 / 4 / 5 / 6 finishes | 0.17 / 0.85 / 1.29 / 2.00 s |
| Positions where every depth gives the same move | 33.9% |
| Fixed time per move B = 0.25 / 0.5 / 1 / 2 / 4 s | loss 0.0253 / 0.0233 / 0.0223 / 0.0211 / 0.0195; ACPL 88.7 / 84.6 / 82.1 / 78.0 / 73.3; average depth 3.2 / 4.0 / 5.1 / 6.9 / 9.8 |
| 1 s vs 3 s for every move | 3 s better in 13.5% of positions, worse in 11.4%, same move in 75.1%; mean gain 0.0023 (std per position 0.037) |
| Oracle (knows Stockfish's losses, may think up to 3x B, B = 1 s) | loss 0.0117 / ACPL 49.8 (-48% vs fixed) with only 0.17 s on average: optimistic ceiling, it also profits from lucky shallow moves no controller can know |
| Stability oracle (knows which positions never change their move: those stop at depth 3, the others get 1.43 s, max 3 s, average 1 s) | loss 0.0219 vs 0.0223 fixed (-2%) |
| Measurable? | std of the per-position difference 1 s vs 3 s = 0.037 -> on 390 test positions the standard error is ~0.0019, as big as the whole gain of 3x more time -> evaluate with k-fold cross-validation by game on all positions instead of one small test set |

## Phase 5 - Controllers in the engine (06/12)

| Date | Commit | Test | Settings | Result |
|---|---|---|---|---|
| 06/12 | think-controller (think_controller.py not yet committed) | get_features, RuleController and ApproximateQController in MinimaxAgent, checked by Claude (test machine) | Position r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4, v3 + policy, budget 1 s, max_factor 3 (fixed: max_factor 1) | Fixed time: depth 3 in 1.01 s (depth 4 aborted). RuleController: depth 4 in 1.27 s (best move changed at depth 3 -> deeper, stable after depth 4 and depth 5 wouldn't fit before 3 s -> stop). ApproximateQController with all weights 0: stops after depth 3 in 0.17 s (Q equal). Features match the documented example (stable_depths 0.4, score_change 0.013, closeness_to_zero 0.97), sign correct with black to move, mate score gives closeness_to_zero 0 without overflow |
| 07/12 | think-controller (before commit) | Fitted Q-iteration controller in the engine (chess_engine.py: controller=load_think_controller(), max_factor=3.0), checked by Claude (test machine) | 10 random positions of the think table, v3 + policy, budget 1 s | weights loaded = nn/think_weights_fqi.json; fixed time: average 1.03 s (max 1.07), depths 3-5; fqi: **average 0.67 s** (max 2.51 s), stops after depth 3 in stable positions (0.1-0.3 s), goes to depth 6 once; UCI test 30+0.5 after 1.e4 e5: depth 4, bestmove g1f3 |
| 07/12 | think-controller (before commit) | match.py --controller / --vs-agent-time smoke tests (test machine, short games, not for conclusions) | 2 games fixed 0.2 s vs fixed 0.4 s (max 40 plies); 2 games --clock 10+0.1 fqi vs fixed (max 60 plies) | runs; average time per move 0.215 / 0.421 s; on the clock fqi 0.387 s vs fixed 0.289 s per move (same clock, the controller spends time it saved), no time losses |

## Phase 5 - Table analysis on the full table (07/12)

scripts/analyze_think_table.py (AI-assisted) on data/think_table.jsonl, 20 622 positions (busy-laptop rows left out, max 30 depths per row), budget 1 s, maximum 3 s. Log: results/analyze_think_table.log.

| Question | Result |
|---|---|
| Deepest finished depth within 4 s | d3 1 055, d4 9 648, d5 5 768, d6 3 156, d7 799, d8 141, d9 35, d10 6, d11 13, d30 1 |
| Median time until depth 3 / 4 / 5 / 6 / 7 finishes (positions that reach it) | 0.17 / 0.84 / 1.26 / 2.02 / 2.43 s |
| Share of all positions where depth 4 / 5 / 6 finishes by 1 / 2 / 3 / 4 s | d4 52 / 77 / 89 / 95%; d5 20 / 33 / 41 / 48%; d6 4 / 10 / 15 / 20% |
| Positions where every depth gives the same move | 33.1% |
| Fixed time per move B = 0.25 / 0.5 / 1 / 2 / 4 s | loss 0.0259 / 0.0232 / 0.0215 / 0.0200 / 0.0188; ACPL 90.7 / 84.0 / 79.4 / 74.9 / 70.9; average depth 2.91 / 3.38 / 3.76 / 4.23 / 4.69 |
| 3 s vs 1 s for every move | 3 s better in 14.3%, worse in 11.4%, same move 73.6%; mean loss difference -0.0021 +- 0.0003 (SE) |
| Oracle (knows the losses, max 3 s) | loss 0.0108, ACPL 48.5, 0.19 s on average (-50% vs fixed 1 s) |
| Stability oracle (stable positions stop at depth 3, the others 1.42 s, max 3 s, average 1 s) | loss 0.0206 (-4% vs fixed 1 s) |
| Measurability | std of the per-position difference (3 s vs 1 s) 0.0361 -> SE 0.0006 on the test split (3 344), **0.0003 on all positions** (cross-validation) |

## Phase 5 - Offline training and evaluation of the think controller (07/12)

scripts/train_think.py (AI-assisted), same 20 622 positions, budget 1 s, maximum 3 s, 5-fold cross-validation by game (rule knob, lambda and Q-weights chosen on 4 folds, tested on the 5th). Q-learning (Lab 3 update): 60 epochs, alpha 0.01 / (1 + epoch), epsilon 0.3 / (1 + epoch); fitted Q-iteration: same linear Q-function, least squares, 20 iterations, ridge 1e-3. 16.6 min on the laptop. Logs: results/train_think.log, results/think_training.json, figure results/think_training.png, weights nn/think_weights_q.json and nn/think_weights_fqi.json.

| Method | Knob (per fold) | Loss | ACPL | Avg time | Avg depth | vs fixed 1 s (paired, +- SE) | Better / worse than fixed |
|---|---|---|---|---|---|---|---|
| Fixed 1 s | - | 0.0215 | 79.4 | 1.000 s | 3.76 | - | - |
| Oracle (max 3 s) | - | 0.0108 | 48.5 | 0.188 s | 1.80 | -0.0107 +- 0.0003 | 29.9% / 0.0% |
| **Rule (5b)** | stable_factor 0.001 (all folds) | **0.0202** | 76.7 | 1.009 s | 3.82 | **-0.0012 +- 0.0002** | 10.5% / 9.1% |
| Q-learning (5c, Lab 3 update) | lambda 0.00001-0.00066 | 0.0208 | 77.1 | 1.058 s | 3.62 | -0.0007 +- 0.0002 | 9.6% / 8.4% |
| **Fitted Q-iteration (5c, batch)** | lambda 0.00126-0.00140 | **0.0204** | 76.2 | 0.994 s | 3.89 | **-0.0011 +- 0.0002** | 9.0% / 7.3% |

Learned vs rule (paired): Q-learning +0.0006 +- 0.0002 (worse), fitted Q-iteration +0.0002 +- 0.0002 (equal).

Trade-off curves (cross-validated for q/fqi, all positions for the rule):

| Lambda | Q-learning loss / time | Fitted Q-iteration loss / time |
|---|---|---|
| 0 | 0.0206 / 1.284 s | 0.0197 / 2.311 s |
| 0.0003 | 0.0207 / 0.986 s | 0.0199 / 2.014 s |
| 0.001 | 0.0208 / 0.902 s | 0.0201 / 1.304 s |
| 0.002 | 0.0212 / 0.839 s | 0.0212 / 0.603 s |
| 0.003 | 0.0214 / 0.774 s | 0.0217 / 0.387 s |
| 0.005 | 0.0220 / 0.394 s | 0.0222 / 0.278 s |
| 0.01 | 0.0224 / 0.253 s | 0.0225 / 0.238 s |

Rule, stable_factor 0 / 0.3 / 0.6 / 1 / 1.5 / 2: loss 0.0202 / 0.0199 / 0.0198 / 0.0198 / 0.0198 / 0.0198 at 1.009 / 1.225 / 1.376 / 1.415 / 1.419 / 1.419 s (the rule never uses more than ~1.42 s on average).

Final controllers trained on all positions: Q-learning lambda 0.00003, 1.163 s (bisection not on the budget), in-sample loss 0.0208; fitted Q-iteration lambda 0.00131, 0.997 s, in-sample loss 0.0204. Weights (deeper - stop, > 0 pushes to deeper): see results/train_think.log; largest for fitted Q-iteration: depth -0.0165, bias +0.0096, legal_moves -0.0059, score_drop +0.0052; for Q-learning: elapsed +0.0176, phase -0.0165, stable_depths -0.0140, score_drop +0.0136, bias +0.0117, closeness_to_zero -0.0110, best_move_changed +0.0085.

## Phase 5 - Matches with the think controller (07-08/12)

Engine on branch think-controller: v3 value network + policy network (nn/policy_weights.npz), fitted Q-iteration controller from nn/think_weights_fqi.json (max_factor 3) where stated. 40 games each (20 openings x 2 colours), laptop idle, run back to back by Yorrit. Elo 95% interval from the per-game score spread (+-2 SE).

| Date | Commit | Match | Settings | Result |
|---|---|---|---|---|
| 07/12 21:04-23:06 | think-controller | Fixed 1 s vs fixed 2 s per move (what a doubling of time is worth) | depth cap 20, no controller on either side; results/match_fixed1_vs_fixed2.log, results/match_20261207_2104.pgn | 1 s side **+3 =26 -11, 40%, -70 Elo** (95% -138 to -8) -> 2 s per move = **+70 Elo**; 1 s as white +1 =16 -3, as black +2 =10 -8; average 1.025 / 2.030 s per move, 124 plies per game |
| 07/12 23:06-08/12 00:10 | think-controller | Fitted Q-iteration controller vs fixed time, same clock | --clock 30+0.5, controller side max_factor 3, fixed side max_factor 1; results/match_clock_fqi_vs_fixed.log, results/match_20261207_2306.pgn | controller **+16 =16 -8, 60%, +70 Elo** (95% -14 to +164); as white +7 =8 -5, as black +9 =8 -3; **average 0.822 s per move (controller) vs 0.855 s (fixed)**; 0 time losses, 0 illegal moves, 117 plies per game |
| 08/12 08:10-10:24 | think-controller | **Current engine vs Stockfish UCI_Elo 1800** (v3 + policy + fitted Q-iteration controller) | --clock 30+0.5 for both, 80 games (20 openings, each twice per colour; Stockfish plays randomly at limited strength); results/match_20261208_0810.pgn (the Tee log was not written, numbers from the PGN) | **+20 =22 -38, 38.75%, -80 Elo -> our Elo ~1720** (95% about 1650-1785); as white +7 =9 -24 (28.7%), as black +13 =13 -14 (48.7%); average time per move ours 0.879 s, Stockfish 1.03 s; compare 05/12 (v1, new search, 1 s per move fixed): ~1610 -> **~+110 Elo** |


## Phase 5 optional - Q-network with fitted Q-iteration vs the linear Q-function (08/12)

scripts/train_think_net.py (AI-assisted), same table and setup as train_think.py: 20 622 positions, budget 1 s, maximum 3 s, 5-fold cross-validation by game, lambda bisected on the training folds to equal average time. Q-network 13 features -> hidden (ReLU) -> 2 outputs (stop, deeper), neural fitted Q-iteration: 20 iterations x 100 full-batch Adam steps (lr 0.01, weight_decay 1e-4), targets x100. The linear fitted Q-iteration is trained again per fold as the paired reference (same lambdas as on 07/12: 0.00126-0.00140). Run in Claude's workspace on a copy of data/think_table.jsonl (timing doesn't matter, the times come from the table), 35.1 min for 3 sizes. Log: results/train_think_net.log, all numbers: results/think_net.json. Replay check: vectorised replay = should_continue on 300 test positions per fold, both controllers.

| Method | Loss | ACPL | Avg time | Avg depth | vs fixed 1 s (paired, +- SE) | vs linear fqi (paired, +- SE) | Same action as linear | In-sample loss (training folds) |
|---|---|---|---|---|---|---|---|---|
| Fixed 1 s | 0.0215 | 79.4 | 1.000 s | 3.76 | - | - | - | - |
| Linear fitted Q-iteration | 0.0204 | 76.2 | 0.994 s | 3.89 | -0.0011 +- 0.0002 | - | - | 0.0204 |
| Q-network h16 | 0.0205 | 77.7 | 0.896 s | 3.74 | -0.0010 +- 0.0002 | +0.0001 +- 0.0002 | 71.0% | 0.0203 |
| Q-network h32 | 0.0201 | 77.1 | 0.991 s | 3.79 | -0.0013 +- 0.0002 | -0.0003 +- 0.0001 | 67.7% | 0.0201 |
| Q-network h64 | 0.0203 | 76.9 | 1.008 s | 3.75 | -0.0012 +- 0.0002 | -0.0001 +- 0.0001 | 66.6% | 0.0200 |

Network lambdas per fold: h16 0.00128-0.00162, h32 0.00121-0.00169, h64 0.00107-0.00146. h16 lands below the budget (0.896 s, the bisection steps in time are coarse for this net). Final training MSE (x100 units squared) ~11 for every size.

## Ablation: new search + Combined vs Stockfish skill 0 (08/12)

Same settings as the 05/12 network run (1 s/move, depth cap 20, Stockfish skill 0 at 0.1 s, no policy, no controller), only --utility combined. Branch phase5-extras (= main 7fea035, no engine changes since the Phase 5 merge). Laptop on the charger, run 12:13-12:37. results/match_ablation_combined_skill0.log, results/match_20261208_1213.pgn. A first attempt at 11:54 stopped after 5 games (battery empty, on battery power, +2 =1 -2, results/match_20261208_1154.pgn), not used.

| Engine vs Stockfish skill 0 (20 games) | Date / commit | Result | Score | Elo diff (95%) |
|---|---|---|---|---|
| Old search + Combined, depth 3, 5 s/move | 20/11 c62f345 | +1 =2 -17 | 10% | -382 |
| **New search + Combined, 1 s/move** | **08/12 7fea035** | **+8 =7 -5** | **57.5%** | **+53 (about -75 to +200)** |
| New search + value network v1, 1 s/move | 05/12 bd2511a | +15 =5 -0 | 87.5% | +338 |

Combined as white +4 =2 -4, as black +4 =5 -1. Average time per move ours 1.077 s (1 216 moves), Stockfish 0.101 s; average game length 125.5 plies (network run 05/12: 67.5). Differences in score: network vs Combined (same search) +0.30 +- 0.10 (SE, ~3 SE); new vs old search (both Combined) +0.475 +- 0.11 (~4.4 SE). Split of the ~720 Elo: search ~+435, network ~+285.

## Phase 6 - Tuning the handcrafted evaluation offline (08/12)

nn/tune_eval.py (AI-assisted), branch eval-tuning (22dbeef + uncommitted). Evaluation = 25 features from fiveaichess/utilities/eval_features.py (own minus opponent, from the side to move), each with a middlegame and an endgame weight blended by the game phase from material (N/B 1, R 2, Q 4, max 24): 50 weights. gd_pst adds full piece-square tables (6 x 64 x 2 = 768 weights). Prediction sigmoid(eval_cp / 400), label sigmoid(cp / 400), binary cross-entropy (same label and loss as the value network). Data: data/shards (train 2 868 353 / val 29 289 / test 29 415). Every method starts from piece values 100/320/330/500/900, the rest 0. Decisions on train, weights with the best val kept, test reported once. Run in Claude's workspace (2 CPUs). Logs: results/eval_tuning_run1.log (gd, hc, sa, crashed in gd_pst: out of memory in the final train loss, fixed by computing it in chunks), results/eval_tuning.log (gd again + gd_pst). Numbers: results/eval_tuning.json, figure results/eval_tuning.png (gd and gd_pst only, the hc/sa curves were lost in the crash).

| Evaluation | Weights | Method | Train loss | Val loss | Test loss | Loss evaluations | Time |
|---|---|---|---|---|---|---|---|
| Floor (perfect prediction) | - | - | - | - | 0.5630 | - | - |
| Start weights (only piece values) | 10 | - | - | - | 0.6368 | - | - |
| Hand-picked CombinedUtility (only scale fitted on val) | - | - | - | 0.6322 | 0.6291 | - | - |
| Tuned, 50 weights | 50 | Gradient descent (full-batch Adam, 1500 steps, lr 10) | 0.61612 | 0.61616 | **0.6159** | 3 000 | 178 s |
| Tuned, 50 weights | 50 | Hill climbing (steps 16-8-4-2-1 cp) | 0.61614 | 0.61625 | **0.6159** | 11 076 | 916 s |
| Tuned, 50 weights | 50 | Simulated annealing (same budget as hc) | 0.61886 | 0.62039 | 0.6179 | 11 076 | 881 s |
| Tuned + piece-square tables | 818 | Gradient descent (minibatch Adam, 6 epochs, batch 4096, lr 10) | 0.61287 | 0.61282 | **0.6127** | ~12 | 29 s |
| Value network v3 (nn/value_weights.npz) | 256-64 | - | - | - | 0.5947 | - | - |

Combined per weight set (shards have no move number, so each ply-based set tried): opening set scale 510 val 0.6322 test 0.6291, middlegame set scale 480 val 0.6332 test 0.6317, late set scale 310 val 0.6419 test 0.6415. Gap closed between Combined and the network (test): 50 weights 39%, + tables 48%. GD reaches its final val loss after ~500 loss evaluations (~30 s). GD and hc end on almost the same weights (largest difference queen mg 148 vs 187 cp).

Tuned weights (gd, cp, middlegame / endgame): pawn 13 / 199, knight 53 / 464, bishop 40 / 512, rook -19 / 882, queen 148 / 1531, bishop pair 48 / 74, mobility per safe square N 12 / 23, B 10 / 16, R 8 / 13, Q 2 / 22, king shield 25 / -22, open files at king -40 / 2, doubled pawns 8 / -73, isolated -17 / -11, protected -5 / -2, passed pawn by rank 2-7 (endgame) -1 / -7 / 44 / 110 / 239 / 446, rook open file 45 / 22, rook half-open -2 / 59, king zone attacked (own minus opponent) -59 / 13, tempo 27 / 33.

Engine: TunedUtility (fiveaichess/utilities/tuned_utility.py) gives the same value as the tuner (checked to 0.1 cp, both versions), mirrored position = opposite value, ~90-100 us per board in Claude's workspace. nn/eval_weights.json = copy of eval_weights_gd_pst.json (default of TunedUtility).


## Policy labels: how many positions have several Stockfish variations (08/12)

Scan of the first 1 000 000 lines of datasets/lichess_db_eval.jsonl.zst (zstdcat | head, before the quiet filter), 9 s. Per position the evaluation with the highest depth (the one build_dataset_lichess.py uses, it takes only pvs[0]).

| Measure | Value |
|---|---|
| Deepest evaluation with 1 / 2 / 3 / 4 / 5 variations | 56.4% / 9.2% / 16.9% / 2.9% / 14.6% (more than 5: 0.1%) |
| Deepest evaluation has more than 1 variation | 43.6% |
| Any evaluation of the position (also shallower ones) has more than 1 variation | 72.6% |
| Score gap best move vs 2nd move (cp, when both are cp) | median 15, p25 4, p75 52 |
| 2nd move within 20 cp / within 50 cp of the best | 57.1% / 74.7% |
| Depth of the deepest evaluation | median 28 |


## Phase 6 - Match: tuned evaluation vs hand-picked Combined, same search (10/12)

Branch eval-tuning (26d9ec2). Both sides MinimaxAgent with the new search, 1 s/move, depth cap 20, no policy, no controller, 20 openings x 2 colours. A = TunedUtility with nn/eval_weights.json (= gd_pst, 818 weights), B = CombinedUtility. Laptop on the charger, run 11:45-~13:15. results/match_tuned_vs_combined.log, results/match_20261210_1145.pgn.

| Match (40 games) | Result | Score | Elo diff (95%) | Avg time per move A / B | Avg game length |
|---|---|---|---|---|---|
| **Tuned (gd_pst) vs Combined** | **+35 =4 -1** | **92.5%** | **+436 (about +310 to +830)** | 1.041 s / 1.046 s (1 501 / 1 485 moves) | 74.7 plies |

Tuned as white +17 =3 -0, as black +18 =1 -1. 95% margin from +-2 SE on the per-game scores (SE 0.033); at a score this high the upper bound is very wide. Match B (tuned vs network) still to do.


## Blunder 13. Nb5 vs Stockfish 19 (Maarten, En Croissant, 11-12/12)

Game Maarten (engine white vs Stockfish 19 full strength, 0-1 in 17 moves). Stockfish 16 depth 20 (Claude's workspace): 13. Nb5 -0.6 -> -4.2 (best 13. h3), then 13...Bxh2+ 14. Kh1 Qh6 and mate on the h-file; smaller errors 5. cxd5, 6. Bb5+, 9. Bd3 (-0.25 -> -0.56). Our engine on the position before move 13 (rn2k2r/pp3ppp/3q4/3pbp2/8/2N1P3/PP3PPP/R1BQ1RK1 w kq - 2 13), run in Claude's workspace (not the laptop, so times differ):

| Engine | Time | Best move per depth (score, pawns, white) | Played |
|---|---|---|---|
| Full engine (NN + policy + fqi controller, budget 15 s, max 45 s) | 1.7 s used | d1 Nxd5 +1.46, d2 Nb5 +1.12, d3 Nxd5 +0.63, d4 Nb5 +0.30, then the controller stops | Nb5 |
| NN, no policy, no controller, movetime 60 s | 60 s | d1-d4 same, d5 Qxd5 +0.13 (3.8 s), d6 Qa4+ -0.03 (34.2 s) | Qa4+ |


## Blunder 14...Ng4 vs Stockfish 19 (engine black, Maarten, En Croissant, 11/12)

Game 1-0 in 37 moves. En Croissant eval: 13...Bd6 +0.62 -> +1.22, 14...Ng4?? +1.30 -> +7.24 (knight sacrifice for a Qh4 attack that doesn't work). Our engine on the position before move 14 (r1bq1rk1/2p2ppp/p2b1n2/2Np4/2pP4/1P5P/P1P2PP1/R1BQRBK1 b - - 0 14), Claude's workspace; scores white-positive:

| Engine | Time | Best move per depth | Played |
|---|---|---|---|
| Full engine (NN + policy + fqi controller, budget 15 s, max 45 s) | 0.3 s used | d1 Bg4 -0.16, d2 Ng4 -0.44, d3 Ng4 +0.03, then the controller stops | Ng4 |
| NN, no policy, no controller, movetime 60 s | 60 s | d1-d3 same, d4 Re8 +0.18 (1.2 s), d5 c3 +0.48 (5.4 s), d6 Re8 +0.39 (35.1 s) | Re8 |

Stockfish 16 depth 20 best move: c3.


## Think controller: minimum use of long budgets (14/12)

fiveaichess/agents/think_controller.py, ApproximateQController.should_continue: never stop while elapsed < budget - TRAINED_BUDGET (1.0 s) and the next depth fits before the maximum. Same 2 blunder positions, full engine (NN + policy + fqi controller), Claude's workspace, movetime as in En Croissant (15 s). Stockfish 16 depth 20 after the move, white-positive.

| Position | Before (15 s) | After (15 s) | 1 s (unchanged rule) | Stockfish after the move |
|---|---|---|---|---|
| 13 (white) | Nb5 after 1.7 s, depth 4 | Qxd5 after 5.8 s, depth 5 (depth 6 doesn't fit in 15 s) | Nxd5, depth 3 (workspace) | h3 -0.52 (best), Qxd5 -0.80, Nb5 -3.77, Nxd5 -4.37 |
| 14 (black) | Ng4 after 0.3 s, depth 3 | c3 after 8.7 s, depth 5 | Ng4, depth 3 (workspace) | Re8 +1.43, c3 +1.75, Ng4 +4.68 |


## Phase 8 - Final Elo and ablation table (17-18/12)

Branch phase8-final (631bfb0 = main 6af6204 + match.py --disable switches + scripts/run_phase8.ps1). All matches vs Stockfish UCI_Elo 1800, clock 30+0.5, laptop on the charger, one run after the other (20:52-07:54). Every run changes one part of the full engine (NN v3 + policy + fqi think controller + all search parts). The 40-game runs use the same 20 openings x 2 colours as games 1-40 of the final run. Logs results/phase8_<run>.log, PGNs results/match_20261217_2052.pgn ... match_20261218_0647.pgn. Elo = -400*log10(1/score - 1) vs Stockfish 1800, 95% = +-2 SE on the per-game scores.

| Run | Changed vs full engine | Games | Result | Score | Elo vs SF 1800 (95%) | Diff vs final | White / black | Avg s/move |
|---|---|---|---|---|---|---|---|---|
| **final** | - | 80 | +46 =9 -25 | **63.1%** | **+93 (+21 to +175)** | - | 75% / 51% | 0.991 |
| no_controller | think controller off (fixed time) | 40 | +15 =4 -21 | 42.5% | -53 (-167 to +51) | -146 | 62% / 22% | 0.883 |
| no_policy_lmr | policy-guided reductions (E3) off | 40 | +14 =11 -15 | 48.8% | -9 (-105 to +87) | -102 | 57% / 40% | 0.979 |
| tuned_eval | tuned handcrafted eval instead of NN | 40 | +7 =8 -25 | 27.5% | -168 (-298 to -72) | -261 | 38% / 18% | 1.031 |
| no_selective | LMR + null move + policy LMR + PVS off | 40 | +16 =6 -18 | 47.5% | -17 (-123 to +85) | -110 | 52% / 42% | 1.019 |
| no_tt | transposition table off | 40 | +22 =10 -8 | 67.5% | +127 (+35 to +241) | +34 | 68% / 68% | 1.023 |
| no_policy | policy network off (ordering + E3) | 40 | +23 =5 -12 | 63.7% | +98 (-3 to +219) | +5 | 68% / 60% | 1.020 |
| no_pawn_extras | passed-pawn bonus + pawn-push extension off | 40 | +16 =10 -14 | 52.5% | +17 (-79 to +117) | -76 | 52% / 52% | 0.970 |
| combined_eval | hand-picked Combined instead of NN | 40 | +1 =8 -31 | 12.5% | -338 (-519 to -239) | -431 | 15% / 10% | 1.086 |

Final run split: games 1-40 68.8% (+137), games 41-80 57.5% (+53). Rating estimate: 1800 + 93 = **~1890 (95% ~1820-1975)**, was ~1720 on 08/12 with the same setting (before check extension, TT, stand-pat clamp, passed pawns, opening variation, LMR, null move, policy LMR, PVS).
\r\n