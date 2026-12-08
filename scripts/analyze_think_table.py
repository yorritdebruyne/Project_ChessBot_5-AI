import os
import math
import argparse
import statistics

from scripts.train_think import DATA_DIR, load_table, play, evaluate, paired_difference, oracle_choice, bisect_knob


"""
AI-assisted (Claude), test tooling, not part of the engine

What the think table says before any training (Phase 5): how much room is there for a controller?

Same table, loss and simulation as scripts/train_think.py (expected-score loss vs Stockfish depth 14, ACPL capped
at 1000, a depth that doesn't finish before the deadline is aborted, rows made on a busy laptop left out). Questions:
  - how deep does the search get within the cap, how long does each depth take
  - how often does the best move never change (time there is pure waste)
  - fixed time per move at several budgets (the trade-off without a controller)
  - 1 s vs 3 s for every move: how often is deeper better / worse
  - oracle (knows the losses, may think up to max_factor x budget): ceiling for any controller
  - stability oracle (knows which positions never change their move: those stop at depth 3, the others share the
    saved time, average = budget): what perfect knowledge of stability alone would give
  - measurability: standard error of a paired difference on the test split and on all positions

Usage: python -m scripts.analyze_think_table
       python -m scripts.analyze_think_table --budget 1 --max-factor 3
"""


def main(args):
    rows = load_table(args.table, args.min_speed)
    budget = args.budget
    maximum = args.max_factor * budget
    splits = {name: sum(row['split'] == name for row in rows) for name in ('train', 'val', 'test')}
    print(f"{len(rows)} positions from {len(set(row['game'] for row in rows))} games "
          f"(train {splits['train']} / val {splits['val']} / test {splits['test']}), "
          f"cap {min(row['total_time'] for row in rows):.2f} s")

    # Deepest finished depth within the cap (the table keeps at most 30 depths per position, see load_table)
    deepest = {}
    for row in rows:
        depth = row['results'][-1][0]
        deepest[depth] = deepest.get(depth, 0) + 1
    print("Deepest finished depth within the cap: " + ', '.join(f"d{d} {n}" for d, n in sorted(deepest.items())))

    # Time until each depth finishes: median over the positions that reach it, plus the share that reaches it by t seconds
    for depth in range(3, 8):
        times = [row['elapsed'][depth - 1] for row in rows if len(row['elapsed']) >= depth]
        if not times:
            continue
        reached = ', '.join(f"{sum(t <= limit for t in times) / len(rows):.0%} by {limit:g} s" for limit in (1, 2, 3, 4))
        print(f"Depth {depth}: finished in {len(times)} positions, median {statistics.median(times):.2f} s  ({reached})")

    # Positions where every depth gives the same best move: there more time can't change anything
    same = [row for row in rows if len({result[1] for result in row['results']}) == 1]
    print(f"Same best move at every depth: {len(same) / len(rows):.1%}")

    # Fixed time per move: no controller, deadline = budget
    print('-' * 60)
    fixed = {}
    for fixed_budget in args.fixed_budgets:
        fixed[fixed_budget] = [play(row, None, fixed_budget, fixed_budget) for row in rows]
        result = evaluate(rows, fixed[fixed_budget])
        print(f"Fixed {fixed_budget:g} s: loss {result['loss']:.4f}  ACPL {result['acpl']:.1f}  depth {result['depth']:.2f}")

    # The same position with budget vs max_factor x budget for every move
    reference = [play(row, None, budget, budget) for row in rows]
    longer = [play(row, None, maximum, maximum) for row in rows]
    difference = paired_difference(rows, longer, reference)
    same_move = sum(row['results'][i][1] == row['results'][j][1] for row, (i, _), (j, _) in zip(rows, longer, reference)) / len(rows)
    print(f"{maximum:g} s vs {budget:g} s for every move: better {difference['better']:.1%}, worse {difference['worse']:.1%}, "
          f"same move {same_move:.1%}; mean loss difference {difference['mean']:+.4f} +- {difference['se']:.4f} (SE)")

    # Oracle: knows every loss, stops at the best depth that finishes before the maximum
    oracle = [oracle_choice(row, maximum) for row in rows]
    result = evaluate(rows, oracle)
    reference_result = evaluate(rows, reference)
    print(f"Oracle (max {maximum:g} s): loss {result['loss']:.4f}  ACPL {result['acpl']:.1f}  time {result['time']:.2f} s  "
          f"({result['loss'] / reference_result['loss'] - 1:+.0%} vs fixed {budget:g} s)")

    # Stability oracle: stable positions stop at depth 3, the others get a longer fixed time so the average = budget
    def stability_choices(other_time):
        choices = []
        for row in rows:
            if id(row) in same_ids:
                index = min(2, len(row['results']) - 1)
                choices.append((index, row['elapsed'][index]))
            else:
                deadline = min(other_time, maximum)
                choices.append(play(row, None, deadline, deadline))
        return choices

    same_ids = {id(row) for row in same} # By identity: comparing the row dicts themselves would be slow
    other_time = bisect_knob(lambda t: evaluate(rows, stability_choices(t))['time'], budget, budget, maximum, 20, increasing=True)
    result = evaluate(rows, stability_choices(other_time))
    print(f"Stability oracle (stable: depth 3, others {other_time:.2f} s, max {maximum:g} s): loss {result['loss']:.4f}  "
          f"time {result['time']:.2f} s  ({result['loss'] / reference_result['loss'] - 1:+.0%} vs fixed {budget:g} s)")

    # Measurability: the standard error of a paired difference shrinks with 1 / sqrt(number of positions)
    differences = [row['loss'][i] - row['loss'][j] for row, (i, _), (j, _) in zip(rows, longer, reference)]
    spread = statistics.stdev(differences)
    print(f"Std of the per-position difference ({maximum:g} s vs {budget:g} s): {spread:.4f} -> standard error "
          f"{spread / math.sqrt(splits['test']):.4f} on the test split ({splits['test']}), "
          f"{spread / math.sqrt(len(rows)):.4f} on all positions (cross-validation)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--table', default=os.path.join(DATA_DIR, 'think_table.jsonl'))
    parser.add_argument('--min-speed', type=float, default=0.85, help='leave out rows made on a busy laptop (0 = keep all)')
    parser.add_argument('--budget', type=float, default=1.0)
    parser.add_argument('--max-factor', type=float, default=3.0)
    parser.add_argument('--fixed-budgets', type=float, nargs='+', default=[0.25, 0.5, 1.0, 2.0, 4.0])
    main(parser.parse_args())
