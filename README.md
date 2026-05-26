# Analytical sorting networks via reachable-set minimization

Can good [sorting networks](https://en.wikipedia.org/wiki/Sorting_network) be
**constructed analytically** instead of evolved by stochastic search? This repo
explores that question through the lens of the **reachable set** under Knuth's
0/1 principle, and benchmarks a family of construction + optimization methods
against the known/best-known optima.

## The core idea

By Knuth's **0/1 principle**, a comparator network sorts every input iff it
sorts every binary input. So for `n` wires we only track the network's effect
on the `2^n` binary vectors. Define the **reachable set** `S_d ⊆ {0,1}^n` as the
distinct outputs the depth-`d` partial network produces over all `2^n` inputs:

- `|S_0| = 2^n`; a complete sorter ends at the `n+1` sorted vectors `0^k 1^{n-k}`.
- Every comparator is **non-expanding**: `|f_{i,j}(S)| ≤ |S|` (it merges vectors
  or does nothing). Comparators also **preserve Hamming weight**, so `S`
  decomposes into `n+1` independent weight classes, each collapsing to one sorted
  vector.

So **sorting = collapsing `2^n` vectors down to `n+1`**, and "build a good
network" becomes "minimize `|S|` as fast as possible." `S` is stored as a single
`2^n`-bit integer, making each comparator application an `O(1)` bitmask op.

## What's here

| method | file | one-line summary |
|--------|------|------------------|
| Greedy `|S|`-minimization | `greedy.py` | pick the comparator that most reduces `|S|`; **matches the size optimum for all n ≤ 8** with zero search |
| Similarity/composition potentials | `greedy_sim.py` | greedy variants scored by inversions / within-set Hamming spread instead of raw `|S|` |
| Simulated annealing | `sa.py`, `sa_long.py` | fixed-size search, energy = #unsorted outputs; **reaches proven optima up to n=12** |
| GA / tabu / cross-entropy | `solvers.py` | other discrete-opt baselines (all beaten by SA here) |
| Layer-greedy, beam, look-ahead | `algorithms.py` | depth-oriented and breadth variants |
| Parallel tempering | `pt.py` | replica-exchange SA |
| SOTA push (n=13–17) | `sota_push.py`, `sota_drop_sa.py`, `sota_seeds.py`, `two_one_opt.py` | seed from best-known networks and try to shave one comparator |
| 18-core parallel sweep | `parallel_sweep.py` | fan drop-seed SA jobs over all cores, n=13–17 at once |
| Analysis / benchmarks | `analysis.py`, `compare.py`, `final_compare.py`, `bench_solvers.py`, `sweep.py` | submodularity tests, lower bounds, `|S|`-trajectory diagnostics |

Run logs from experiments are the `*.log` files. The full research narrative —
every idea, why it was tried, and what it showed — lives in **[`NOTES.md`](NOTES.md)**.

## Headline findings

- **Greedy `|S|`-minimization matches the proven size optimum for all n ≤ 8**
  (1/3/5/9/12/16/19) with no seed, no randomness, and no backtracking. It's +1
  at n=9 and +2 at n=10.
- **Simulated annealing matches proven/best-known optima up to n = 12**
  (including the n=9 → 25 case that needed a SAT solver to *prove* optimal),
  in seconds-to-minutes of pure Python.
- **Similarity-aware potentials don't help.** Scoring greedy or SA by
  distance-to-sorted (inversions) or within-set Hamming spread *ties or loses*
  to plain `|S|`. Reason: `|S|`-reduction already collapses the most-similar
  vectors, and what's actually missing is *temporal* (forgo a merge now for a
  bigger one later) — which no instantaneous potential captures.
- **The E=1 wall is universal for n = 13–17.** Seeding from each best-known
  network, dropping one comparator, and running SA from 100+ drop-seeds across
  18 cores lands at *exactly one* unsortable input (out of `2^n`) short of a
  size-improved sorter — for **every** n from 13 to 17. No best-known size or
  depth record was beaten.

### Honest standing

These methods **match proven optima for n ≤ 12** and **reach E=1 (one input
from best-known-minus-1) but not E=0 for every n in 13–17**. They do **not**
beat any published record. The frontier is gated by specialized tooling —
[SorterHunter](https://github.com/bertdobbelaere/SorterHunter)-style C++/SIMD
evolutionary search with subnet-replacement, and SAT/CDCL optimality proofs —
not by an untried idea here. There's also a hard representation wall: the
`2^n`-bit mask is exact and cheap to ~n=18, but infeasible at n ≥ 24
(n=32 would be a 512 MB mask with `2^32` test vectors per evaluation).

## Usage

```bash
python3 greedy.py 8            # greedy construction for n=8
python3 greedy_sim.py 4 5 6 7 8 9 10 11 12   # compare scoring potentials
python3 sa.py 9 25             # SA: find a 25-comparator n=9 sorter
python3 parallel_sweep.py 18 1500   # 18-core SOTA-size sweep, n=13..17, 25 min
```

Pure Python 3 (`int.bit_count()` path uses 3.10+, with a fallback). No
third-party dependencies.

## References

- Knuth, *TAOCP* vol. 3, §5.3.4 — sorting networks, the 0/1 principle.
- Codish, Cruz-Filipe, Frank, Schneider-Kamp — *Sorting nine inputs requires 25
  comparisons* (SAT-based optimality proof).
- Bundala, Závodný — optimal-depth results via SAT with symmetry breaking.
- Ehlers, Müller — *Faster sorting networks for 17, 19 and 20 inputs*.
- Bert Dobbelaere's [best-known sorting networks](https://bertdobbelaere.github.io/sorting_networks_extended.html)
  — the canonical record table used as seeds here.
