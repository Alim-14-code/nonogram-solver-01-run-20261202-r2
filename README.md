# Nonogram Solver — make.fun entry (R2)

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Alim-14-code/nonogram-solver-01-run-20261202-r2/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Alim-14-code/nonogram-solver-01-run-20261202-r2/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

An original nonogram solver for the make.fun bounty
`nonogram-solver-01-run-20261202` (Node 22, standard library only, no
network, deterministic — no clock, no environment variation; search is
budgeted by work, not by time).

R1 (line solving + probing + backtracking) solved 6/10 practice puzzles
and could not crack any of the four 60–70 puzzles. R2 replaces the search
with belief propagation plus simulated-annealing polish, which solves the
big random planted grids that line forcing cannot touch.

## How it works

`main.ts` reads every instance under `/input/<id>/puzzle.txt` (or
`$MAKEFUN_INPUT_DIR` for local runs) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one line per row,
`#` filled / `.` empty.

- **Belief propagation:** each row and column is a factor over its cells.
  A forward–backward sum-product pass over the states (blocks done,
  current run) computes, for every cell, the posterior marginal of being
  filled given the line's clue and the priors sent by the other
  dimension. Row and column messages are exchanged with damping (0.5)
  for a fixed 150 iterations. The rounded beliefs land within a few
  line-distance points of a solution (typically cost 2–30 on the big
  tier), where line solving alone leaves ~4,000 cells unknown.
- **Simulated-annealing polish:** single-cell flips on cost = sum of
  row + column line distances (min flips to match each clue, same O(L·K)
  DP), focused on violated lines, geometric cooling, starting from the
  BP grid. Two attempts with different schedules/seeds; the best grid
  found is kept.
- **Always answered:** every puzzle is written in valid format even if
  unsolved, so the entry stays passing (a missing file would rank it
  below every passing entry and take no reward).

## Local test

```sh
mkdir -p /tmp/nonogram-out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=/tmp/nonogram-out \
  node main.ts
```

Practice set (10 puzzles, 22×17 to 65×69): 9/10 solved in ~46 s total,
well inside the 60 s wall budget — all six small/medium puzzles plus
three of the four 60–70 puzzles. Two freshly drawn sets (same generator)
score 10/10 and 10/10 with the same budgets. The remaining practice
puzzle (i008) resists every schedule tried (BP + SA + decimation +
belief-ordered DFS); it is emitted as a valid-format grid.

## License

MIT — see `LICENSE`.
