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

Batched unpacking (nn/dataset.py, 05/12): 128-32 now 18-29 s per epoch vs ~55 s before (30-epoch run of 28/11), 1.9-3.1x faster; the spread between the two 128-32 runs (29 vs 18 s) is probably other load on the laptop.
Speed of the 256-64 network in the engine (05/12, scripts/check_nn_utility.py, 2 000 positions from random games): numpy vs torch max logit difference 1.91e-06, symmetry 0/2 000, start position +0.10 pawns, board_value 26 703 evals/s (37.4 us) vs v1 31 407 evals/s (31.8 us): 15% slower.

## Value network - model selection matches (vs v1, same search)

| Date | Commit | Candidate vs v1 (nn/value_weights.npz, 128-32 sigmoid) | Settings | Result |
|---|---|---|---|---|
| 05/12 | 15baa4c (working tree) | 256-64 sigmoid (nn/value_weights_h256-64_wd0_sigmoid.npz) | 1 s per move, depth cap 20, 20 games, openings 0-9, colours alternated | +6 =11 -3, score 57.5%, Elo diff +53 (95% margin about -53 to +168: not significant); 256-64 as white +2 =7 -1, as black +4 =4 -2; results/match_20261205_1248.pgn, results/match_h256-64_vs_v1.log; extended with 20 games on openings 10-19 (see next row) |
| 05/12 | 15baa4c (working tree) | 128-32 linear label (nn/value_weights_h128-32_wd0_linear.npz) | 1 s per move, depth cap 20, 20 games, openings 0-9, colours alternated | +3 =10 -7, score 40%, Elo diff -70 (95% margin about -196 to +39); linear as white +2 =7 -1, as black +1 =3 -6; results/match_20261205_1322.pgn, results/match_linear_vs_v1.log -> not better than v1, dropped |
| 05/12 | 15baa4c (working tree) | 256-64 sigmoid, part 2 | 1 s per move, depth cap 20, 20 games, openings 10-19 (--first-opening 10), colours alternated | +6 =12 -2, score 60%, Elo diff +70 (95% margin about -26 to +180); results/match_20261205_1425.pgn, results/match_h256-64_vs_v1_part2.log |
| 05/12 | 15baa4c (working tree) | 256-64 sigmoid, both parts together | 40 games, 20 openings, each with both colours | +12 =23 -5, score 58.75%, Elo diff +61 (95% margin about -9 to +137); 256-64 as white +5 =13 -2, as black +7 =10 -3 -> chosen as the new network (v2) |
