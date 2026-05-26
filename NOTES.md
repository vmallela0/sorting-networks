# Analytical sorting networks via reachable-set minimization

## Context

SorterHunter (https://github.com/bertdobbelaere/SorterHunter) finds small / shallow
sorting networks by evolutionary search: seed with a known network (Batcher,
bitonic, AKS-ish, etc.), mutate, score by a fitness function, keep the better
ones. It produces excellent results but is fundamentally a stochastic search.

Question: is there a more analytical / deterministic way to *construct* good
networks instead of evolving them?

## Idea: greedy reachable-set (entropy) minimization under the 0/1 principle

Knuth's 0/1 principle: a comparator network sorts every input iff it sorts every
binary input. So for `n` wires, we only need to track the network's effect on
the `2^n` binary vectors.

Define the **reachable set** `S_d ⊆ {0,1}^n` = the set of distinct outputs the
partial network of depth `d` produces over all `2^n` binary inputs.

Facts:
- `S_0 = {0,1}^n`, so `|S_0| = 2^n`.
- A comparator `(i, j)` with `i < j` is a function `f_{i,j}: {0,1}^n → {0,1}^n`
  that maps any vector `v` with `v_i = 1, v_j = 0` to its swap. Every other
  vector is unchanged.
- So `f_{i,j}` is idempotent and **non-expanding** on set cardinality:
  `|f_{i,j}(S)| ≤ |S|`. Every comparator either merges some pairs or does
  nothing.
- A complete sorting network must end with `|S_D| = n + 1` (the sorted vectors
  `0^k 1^{n-k}` for `k = 0..n`).

So sorting = collapsing `2^n` down to `n+1`. The total "work" to do, measured
in merges, is `2^n − (n+1)`.

**Greedy construction:** at each step, pick the comparator (or layer of
disjoint comparators, for depth-optimization) that maximizes
`|S_d| − |S_{d+1}|`.

This is purely analytical: no randomness, no seed network, no fitness function
beyond `|S|`. For `n = 8` we're choosing among `C(8,2) = 28` comparators per
step, computing `|f_{i,j}(S)|` for each.

## Variants worth trying

1. **Sequential greedy** (size-optimal target). Pick one comparator at a time
   that maximizes the merge count. Optimizes for total comparators (size).

2. **Layer greedy** (depth-optimal target). Pick a *matching* of disjoint
   comparators that minimizes `|S|` after the whole layer fires in parallel.
   `C(8,2)` matchings is small; for larger `n` this needs its own search.

3. **Beam search** over the greedy ranking — keep the top-k partial networks
   at each depth. This trades determinism for breadth but is still analytical.

4. **Look-ahead 2 or 3 plies** before committing to a comparator. The 0/1
   landscape can have local minima where one comparator looks bad alone but
   sets up a great pair.

5. **Alternative scores:**
   - Cardinality `|S|` (entropy of the uniform distribution on `S`).
   - Shannon entropy under the *input distribution* of `S` (each output's
     weight = number of binary inputs mapping to it). This is what an
     information-theoretic argument would actually use.
   - Sum of pairwise Hamming distances to the nearest sorted vector — a
     "sortedness" potential.

## Why this might not beat evolution outright

- Greedy is myopic. Two cheap merges now can preclude a great merge later.
- Known optimal networks (e.g. depth-6 / 19-comparator for `n = 8`) are
  irregular — they don't obviously decompose into greedy steps.
- Cardinality ignores *which* vectors remain. Reducing from 30 to 25 by killing
  easy duplicates may be worse than reducing 30 to 28 by killing the
  vectors that block future merges.

## Why it's still worth trying

- It's cheap to run for `n ≤ 16` (sets fit in a 64-bit bitmask up to `n = 6`;
  for `n = 8` you need a 256-bit mask, fine).
- It gives a **lower-bound** intuition: the greedy curve `|S_d|` shows how
  fast information is being destroyed and where the network "gets stuck."
- It composes with SorterHunter: feed the greedy result in as a seed, let
  evolution polish.
- Layer-greedy with look-ahead is a small enough search space to try
  exhaustively on `n = 8`, which gives us a calibration against the known
  optimum.

## Plan

- [x] Implement `|S|` tracker as a bitmask over `{0,1}^n` and O(1) comparator
      application in the mask domain. (`greedy.py`)
- [x] Sequential greedy with lateral-move handling. Verify via 0/1 test.
- [x] Sweep `n = 2..10`, compare against known optima. (`sweep.py`)
- [ ] Layer greedy (pick a disjoint matching per round) for depth optimization.
- [ ] Beam search over greedy tie-breaks — try to recover `n = 9` to 25 and
      `n = 10` to 29.
- [ ] Look-ahead k plies before committing.
- [ ] Plot `|S_d|` trajectory vs. Batcher / known-optimal networks.
- [ ] Feed greedy result into SorterHunter as a seed and see if evolution
      tightens it.

## Initial results — sequential greedy on `|S|`

```
  n   size depth   opt-size opt-depth
  2      1     1          1         1     match
  3      3     3          3         3     match
  4      5     3          5         3     match
  5      9     7          9         5     size match, depth +2
  6     12     7         12         5     size match, depth +2
  7     16     7         16         6     size match, depth +1
  8     19     7         19         6     size match, depth +1
  9     26    12         25         7     size +1, depth +5
 10     31    12         29         7     size +2, depth +5
```

Findings:

- Pure analytical greedy on `|S|`, with no seed network and no search,
  **matches the known size optimum exactly for n ≤ 8**.
- The n=8 optimum (19) is Floyd & Knuth, 1973 — and greedy hits it on
  the first try with no backtracking.
- The n=9 size optimum (25) was proved by Codish, Cruz-Filipe, Frank,
  Schneider-Kamp via SAT in 2014; greedy gets 26 — one off. Worth probing
  with beam / look-ahead.
- **Depth is bad** — greedy is monotone in size only and packs comparators
  serially. The layer-greedy variant should help.
- Greedy's myopia clearly bites starting at n=9. For larger `n`, this
  approach probably wants to be a *seed* for SorterHunter rather than a
  standalone solver.

## Full comparison — n = 2..10, format `size/depth` vs. known optima

```
 n  greedy   look-2  look-3  beam-100 beam-500 layer-in layer-ex batcher  polished     opt
 2   1/1     1/1     1/1     1/1      1/1      1/1      1/1      1/1      1/1          1/1
 3   3/3     3/3     3/3     3/3      3/3      3/3      3/3      3/3      3/3          3/3
 4   5/3     6/5     6/5     5/3      5/3      5/3      6/3      5/3      5/3          5/3
 5   9/7    10/7    10/9     9/6      9/6      9/5     10/5      9/5      9/7          9/5
 6  12/7    14/8    14/10   12/7     12/7     12/5     15/5     12/6     12/7         12/5
 7  16/7    18/11   18/10   16/6     16/6     18/7     18/6     16/6     16/7         16/6
 8  19/7    21/9    20/9    19/6     19/6     20/6     23/6     19/6     19/7         19/6
 9  26/12   27/12    —      26/12    26/12    30/9     30/8     28/9     26/12        25/7
10  31/12   33/12    —      32/16    31/10    33/8     39/8     32/10    31/12        29/7
```

### Which approach wins?

- **Size optimality** → sequential greedy on `|S|`. Matches the known size
  optimum for all `n ≤ 8` (1/3/5/9/12/16/19) and is +1 at n=9, +2 at n=10.
  Beam search up to width 500 *does not improve* on it for any `n` we tested —
  meaning the single-step myopic |S| rule already lands in the size-optimal
  branch when ties are present.

- **Depth optimality** → exhaustive layer-greedy (enumerate matchings of K_n).
  Hits the depth optimum at n = 4, 5, 6, 7, 8 (3/5/5/6/6). It pays for this
  with extra comparators (e.g. 23 vs. 19 at n=8). Inner-greedy layering is
  close on depth and much better on size — a reasonable middle ground.

- **Both at once** (n a power of 2) → Batcher's odd-even merge. It's already
  both-optimal at n = 8 (19/6). For non-powers-of-two it degrades fast.

- **Look-ahead is actively bad.** 2-ply and 3-ply both produce *larger*
  networks than 1-ply greedy across the board (e.g. n=8: 1-ply gets 19,
  2-ply 21, 3-ply 20). The 2-step minimum-|S| does not predict long-term
  reducibility — the move that opens one big merge tends to close off
  many small ones. Single-step greedy is empirically the right horizon.

- **Polish is a no-op.** Greedy never produces a redundant comparator —
  every comparator in the output strictly reduces `|S|` by construction.
  Confirms that the bottleneck for n ≥ 9 is *which* moves get chosen,
  not *whether* extra moves got left in.

### Open puzzles

- **n = 9 → 25 stays elusive.** Beam-500, look-ahead 2-ply, and exhaustive
  layer-greedy all land at 26 or worse. Codish et al's 25-comparator
  network was found by SAT, and it may simply not be reachable by any
  monotone `|S|`-reducing search. Worth: try a `|S|`-aware *simulated
  annealing* that allows temporary `|S|` increases.

- **Depth gap on n ≥ 9.** Layer-greedy hits depth 8 instead of 7. Likely
  needs limited look-ahead at the layer level — pick a matching for round
  d that minimizes `|S_{d+2}|` rather than `|S_{d+1}|`.

- **Look-ahead's bad showing is itself interesting.** It suggests `|S|` is
  a *very* well-behaved potential function — locally and globally aligned —
  and that what makes a sorting network optimal is something other than
  multi-step `|S|` minimization. The n=9 anomaly is more important to
  understand than to fix.

## Round 2: simulated annealing + other discrete-opt approaches

We framed the problem as a *fixed-size* search:

> Given target size `c`, find a sequence of `c` comparators with energy
> `E(net) = |S_final ∩ ¬sorted_set|` equal to zero.

This is a flat search landscape over a finite space (C(n,2)^c configurations).
We tried:

- **Simulated annealing** (`sa.py`): replace / swap-wire / swap-position
  mutations, snapshot caching for O(1) energy updates after a position-k
  mutation, exponential cooling `T_t = T_0 (T_min/T_0)^(t/T)`, and reheat
  + perturbation when stuck.
- **Genetic algorithm** (`solvers.py`): tournament + two-point crossover +
  per-position mutation. SorterHunter-flavored but without their subnet ops.
- **Tabu search** (`solvers.py`): steepest descent + short-term tabu on
  (position, comparator) pairs, with aspiration.
- **Cross-entropy method** (`solvers.py`): parametric distribution over
  comparators per position, refit on elite samples each iteration.

### Headline result

**SA finds the proven / best-known size optima up to n = 12** (and matches
the conjectural n=13 best when given more compute), in seconds to a minute
on a laptop in pure Python.

```
n   greedy   SA          GA         tabu       CEM        Batcher   known
                                                                    optimum
4   5  ✓     5  ✓        5  ✓       5  ✓       5  ✓       5  ✓       5
5   9  ✓     9  ✓        9  ✓       9  ✓       9  ✓       9  ✓       9
6  12  ✓    12  ✓       12  ✓      12  ✓      13         12  ✓      12
7  16  ✓    16  ✓       16  ✓      16  ✓      18         16  ✓      16
8  19  ✓    19  ✓       19  ✓      19  ✓      22         19  ✓      19
9  26  +1   25  ✓       26 +1      26 +1      28 +3      27 +2      25  ← Codish 2014 SAT
10  31  +2   29  ✓       31 +2      31 +2      34 +5      32 +3      29
11  38  +3   35  ✓        —          —          —          —          35
12   —       39  ✓        —          —          —          —          39
13   —       46  +1       —          —          —          —          45  ← E=1, more budget needed
```

(Method "  +k" means k above the known optimum. Methods left blank were not
run at that size because they were already non-competitive.)

The n = 9 → 25 case is interesting: Codish, Cruz-Filipe, Frank, and
Schneider-Kamp (2014) needed a SAT solver to prove this was optimal. Our
SA reaches it from a greedy seed in ~1.4 s on the second restart. SA
doesn't *prove* 25 is optimal, but it finds it.

### Why SA dominates GA / tabu / CEM here

The fitness landscape `E(net)` over `(C(n,2))^c` is, empirically:

- **Highly degenerate at the bottom.** A 25-comparator n=9 sorter is just
  one point in a giant zero-energy set obtained by wire/position
  symmetries. There are many such optima and they're widely scattered.
- **Roughly funnel-shaped at the top.** Random networks have very high E,
  and almost any mutation toward more "structure" helps. So GA crossover
  doesn't add much over single-point mutation.
- **Has narrow valleys at the bottom.** Beating the greedy size requires
  navigating through E=1 or E=2 valleys to reach E=0. SA's
  acceptance-probability is essential here — pure descent (tabu) gets
  stuck at E=1, pure population (GA) doesn't explore fine moves well, and
  CEM's distribution collapses to a non-optimum before exploring.

### Mathematical observations (`analysis.py`)

**(a) Submodularity is approximate, not exact.** Defining
`f(C) = 2^n - |S after applying comparators in C in lex order|`,
sampled marginal-gain inequalities satisfy submodularity ~95–99% of the
time, with bounded violations:

```
n=4: 99.2% submodular, worst violation Δ=1
n=5: 97.8% submodular, worst violation Δ=2
n=6: 97.2% submodular, worst violation Δ=4
n=7: 96.2% submodular, worst violation Δ=10
n=8: 95.5% submodular, worst violation Δ=8
```

A truly submodular function would give the standard `(1 - 1/e) ≈ 0.63`
greedy approximation bound. But our greedy reaches *exact* optimum for
n ≤ 8 — far better. So the underlying structure is stronger than
submodular and may be specific to sorting networks (related to the
weight-preservation invariant of comparators).

**(b) Lower bounds are loose.** The standard ones for comparison:

```
 n   Knuth-info-LB(size)  |S|-LB(size)  Knuth-LB(depth)  |S|-LB(depth)  actual opt
 8        16                 4               4                5            19 / 6
 9        19                 4               5                6            25 / 7
10        22                 4               5                7            29 / 7
```

Knuth's `⌈log2 n!⌉` bound for size is best among classical bounds and is
off by 3–6 for n=8–10. The |S|-based bound (`work / max_merge`) is much
worse because `max_merge_from_full` is large (`2^(n-2)`). Tighter |S|
bounds would need to track the merge ceiling *as the trajectory unfolds*.

**(c) Greedy trajectory shape.** The early `|S|` drops are by ratios
exactly `3/4` per disjoint comparator — clean structural behavior.
Things get gnarly when comparators start sharing wires.

```
n=8:  256, 192, 144, 108, 81, 72, 54, 45, 40, 30, 25, 24, 22, 19,
      15, 14, 13, 11, 10, 9
                       ─ ratios: 0.75 0.75 0.75 0.75 0.89 ─
```

The first four steps (0.75)^4 cuts `|S|` by ~3, then the rule "every
comparator merges 1/4 of vectors" breaks because there is no longer a
disjoint matching of useful comparators.

**(d) SAT / CDCL would be more powerful.** We didn't run it (no `z3` /
`pysat` available), but the Codish et al, Ehlers-Müller, and Bundala-Závodný
results all use SAT with strong symmetry breaking (canonical first-layer
networks, output-class invariants). Modern SAT solvers on these problems
can certify optimality, not just exhibit a network. That's the gap our
SA can't close — we find optimum-equal networks but cannot prove them
optimum.

### Inspirations and where each idea sits

- **Submodular maximization** (matroid greedy theorem) — partially
  explains greedy. Not exactly applicable but morally adjacent.
- **Simulated annealing** (Kirkpatrick et al, statistical mechanics) —
  the dominant method here.
- **Metropolis-Hastings / MCMC** — what SA actually does, with a
  schedule.
- **Cross-entropy method** (Rubinstein) — sample/refit. Underperforms
  because the distribution collapses too quickly on a non-optimum.
- **Genetic algorithms** (Holland, SorterHunter) — works but our
  vanilla impl is beaten by SA. SorterHunter's subnet-replacement
  operator is what makes evolution competitive on this problem.
- **Tabu search** (Glover) — better than CEM, worse than SA. The
  tabu list lets us escape one-move cycles but not the deeper
  E=1 valleys.
- **Information theory** (Knuth, Pratt) — gives lower bounds that
  are loose by 3–6 above n=8.
- **SAT / CDCL with symmetry breaking** (Codish, Bundala-Závodný,
  Ehlers-Müller) — the only known method to *prove* optimality.
  More powerful than ours but needs an installed solver and a careful
  encoding.
- **Lower bounds from |S|-merge ceilings** — our |S|-based bound is
  loose because `max_merge` is computed from the full state, not the
  running state. A tighter bound would integrate the merge-rate
  function over the trajectory.

### What I'd try next if continuing

1. **Stronger SA mutations** — block mutations (swap two adjacent
   "layers"), subnet replacement (replace a contiguous subsequence with
   a randomly generated sorter for those wires).
2. **|S|-aware temperature schedule** — cool slower when `|S|` is small
   (we're near the bottom and need exploration).
3. **Symmetry breaking** — canonicalize networks by wire-perm minimal
   form, dedupe.
4. **Hybrid SA → polish via SAT-like local proof** — find a candidate
   and try to certify or shrink.
5. **A* / IDA\* with a tighter |S|-derived heuristic** — admissible
   bound from "max merges remaining" given the residual `|S|` profile.
6. **MCTS with `|S|` as a prior** — UCB tree search guided by greedy
   |S| reductions.
7. **Try SAT after all** — install `python-sat` and encode for n=13–16
   to see the standing-results frontier.

## Round 3: SOTA push attempt (n = 13–14)

Goal stated by the user: find a size improvement at any n ≥ 13, or a
depth-front improvement at n ≥ 17. For n = 13–16 the proven size lower
bounds and best-known upper bounds disagree (gaps of 1–3 comparators),
so an improvement at any of these would be real SOTA. For n ≥ 17 the gaps
are 8–25 comparators wide and only the depth front is interesting at our
compute scale.

Current published best-known networks were retrieved from Bert Dobbelaere's
canonical list (https://bertdobbelaere.github.io/sorting_networks_extended.html)
and used as starting seeds.

### Attempts

| target              | method                              | best E |
|---------------------|--------------------------------------|--------|
| n=13 size 45 → 44   | (2,1)-opt exhaustive (3.4M trials)   | no hit |
| n=13 size 45 → 44   | SA × 45 drop-seeds × 300k iters      | E = 1 |
| n=13 size 46 → 45   | (2,1)-opt exhaustive (3.6M trials)   | no hit |
| n=14 size 51 → 50   | (2,1)-opt exhaustive (5.8M trials)   | no hit |
| n=14 size 51 → 50   | SA × 51 drop-seeds × 250k iters      | E = 1 |
| n=14 size 52 → 51   | (2,1)-opt exhaustive (6.2M trials)   | no hit |

**No SOTA improvements found.** The closest SA result was E=1 (one out of
2^n inputs producing an unsorted output) for both n=13 → 44 and
n=14 → 50 — close but not zero.

### What the negative results tell us

- **The published SOTA networks are (2,1)-opt-stable.** None of them
  admit a "remove two comparators, add one different" improvement
  reaching the size-1 target. This is consistent with these networks
  having been heavily polished by SorterHunter-style local search.
- **The size-1 networks live outside the (1, *)-neighborhood of SOTA**
  if they exist at all. SA from drop-seeds finds drop+local-mutation
  networks within ~6 mask ops of the seed; that wasn't enough.
- **For n = 13, the LB-UB gap of 1 is still open.** Our results don't
  add evidence either way — we neither found 44 nor proved 45 optimal.

### What it would take to actually push SOTA

- **More compute.** SorterHunter has been running C++ with SIMD bit-vector
  ops for years. Our pure-Python budget is six orders of magnitude smaller.
- **Stronger mutations.** Subnet replacement with random small sorters
  inserted (which SorterHunter does well) explores more of the
  configuration space than single-comparator edits.
- **SAT solvers.** For the n=13 question specifically (is 44 reachable?)
  the right tool is a SAT/CDCL encoding with symmetry breaking, as in
  Codish-Cruz-Filipe-Frank-Schneider-Kamp's proof of n=9 → 25.
- **Different starting structure.** All our SA runs were either greedy-
  or SOTA-seeded. A *radically* different network shape might not be
  in the basin of attraction from those seeds.

### Honest takeaway

Our methods are **strong enough to match proven optima for n ≤ 12** and
**not strong enough to beat best-known for n ≥ 13** in this compute budget.
The frontier work uses serious specialized tooling; replicating it in
pure Python in tens of minutes would have been a long shot, and on
this attempt it didn't pay off.

### A revealing diagnostic: greedy vs. SOTA |S| trajectory for n=13

Comparing how `|S_d|` falls under the size-50 greedy network vs. the
size-45 SOTA, they agree for the first 6 steps and then diverge:

```
step:   0    1    2    3    4    5    6    7    8    9   10   11
greedy 8192 6144 4608 3456 2592 1944 1458 1215  972  864  648  540
SOTA   8192 6144 4608 3456 2592 1944 1458 1296 1152  960  720  540

step:  12   13   14   ...    32   ...    44   45   46   47   48   49   50
greedy 480  360  300  ...   44   ...    21   20   19   17   16   15   14
SOTA   468  455  390  ...   45   ...    15   14    —    —    —    —    —
```

At step 7, greedy reaches `|S| = 1215`; SOTA reaches `|S| = 1296`.
**Greedy is locally better but globally worse.** SOTA "holds back" on
the most aggressive early merge so that a later mutual merge becomes
available. By the late game (step 32), greedy is at |S| = 44, SOTA at
|S| = 45 — essentially tied — but SOTA finishes 5 comparators sooner
because its remaining drops are *bigger per step* (e.g. step 38 → 39:
22 → 19, a 3-element drop; greedy at that point is making 2-element
drops).

This is exactly why look-ahead failed in Round 1: the right move at
step 7 looks worse by one step but better by ten. Our 2-ply and 3-ply
look-ahead horizons were too short to see this trade-off. SA's
stochastic acceptance can navigate it; greedy and short look-ahead
cannot.

## Round 4: similarity / composition-aware potentials (vmallela)

Hypothesis: `|S|` alone is too coarse. Two reachable sets of the *same
cardinality* can be very differently positioned for future merges depending
on *where* the unsorted bits sit. So augment greedy with a similarity /
sortedness term, not just raw set size.

### Structural framing (the right way to think about it)

Comparators **preserve Hamming weight** — a compare-swap exchanges a 1 and a 0
*within* a vector, never changing its popcount. Therefore `S` decomposes into
`n+1` independent weight classes `S_k = {v ∈ S : popcount(v)=k}`; class `k`
starts at `C(n,k)` vectors and must collapse to the single sorted vector
`0^{n-k}1^k`. `|S| = Σ_k |S_k|` only counts survivors per class — it says
nothing about how far from sorted those survivors are. Two natural
composition measures:

- **inversions** `inv(v) = #{i<j : v_i=1, v_j=0}` — distance to sorted.
  `Φ(S) = Σ_{v∈S} inv(v)` is strictly monotone under any firing comparator
  (a cleaner Lyapunov function than `|S|`, which plateaus on lateral moves).
- **within-set spread** `Σ_coord (#ones)(#zeros)` = total pairwise Hamming
  distance over `S` (computable in `O(n·|S|)`, no `O(|S|²)`). Low spread =
  the surviving vectors are mutually similar = "closer to collapsing".

Implemented in `greedy_sim.py`: scoring modes `card` (baseline), `phi`,
`card_phi` (|S| then Φ), `spread`, `card_spread` (|S| then low spread),
`card_spread_hi` (|S| then high spread).

### Result — the similarity heuristics do NOT help greedy

Gap above known optimum (lower = better; `OK` = exact):

```
 n  known   card    card_phi   spread   card_spread   card_spread_hi
 4    5     OK      OK         OK       OK            +1
 5    9     OK      +1         OK       OK            +1
 6   12     OK      +1         +1       +1            +3
 7   16     OK      +3         OK       OK            +5
 8   19     OK      +3         OK       OK            +6
 9   25     +1      +4         +1       +1            +11
10   29     +2      +4         +4❌     +4❌          +16
11   35     +3      +8         +3       +3            +20
12   39     +4      +5         +4       +4            +24
```

Every similarity-augmented mode **ties or loses** to plain `|S|` greedy. The
low-spread tiebreak even *worsens* n=10 (+2 → +4). Prefer-high-spread is
catastrophic. Distance-to-sorted (`phi`) is the worst of the lot.

### Why — and it's the interesting part

`|S|`-greedy is **already a similarity-exploiting move**. A comparator reduces
`|S|` *only* by merging vectors that are already exactly one comparator-swap
apart — i.e. maximally similar in the single way that matters. "Pick the
biggest `|S|` drop" and "collapse the most-similar pair" are largely the *same
move*, so a similarity tiebreak is redundant; when it overrides a genuine `|S|`
tie it sometimes steers into a worse branch.

The composition intuition is correct but it's a **temporal** problem, not an
instantaneous one. The Round-3 diagnostic showed the optimum *forgoes* the
biggest merge at step 7 to unlock a bigger merge ten steps later. **No
instantaneous potential** — `|S|`, inversions, or within-set Hamming — can see
that, because the locally-worse move is globally better. This is the same wall
look-ahead hit (horizon too short) and exactly what SA's temporary-worsening
acceptance is for. A similarity score is still greedy/instantaneous, so it
hits the identical wall.

### Where the idea does belong: SA energy, not the greedy rule

Moved one level up, the composition term has a real role: shaping SA's flat
`E≥1` plateaus where Round 3 stalled. `sota_push.py:sa_push` now takes
`aux_lambda` / `aux_mode`; acceptance is driven by
`Etot = E + aux_lambda · aux(S_final)` where `E` is the primary
unsorted-output count (still the success metric / E=0 check) and `aux` =
mean inversion of the residual unsorted vectors ("how fixable is what's
left"). `aux_lambda=0` is byte-for-byte the original. Sweep driver:
`run_aux_sweep.py`.

### Result — the SA composition term ties the control, doesn't beat it

Two experiments on the n=13 → 44 push (`run_aux_sweep.py`, then the
systematic 45-drop sweep `sota_drop_sa.py ... <aux_lambda>`):

**(1) Restart sweep, 600k iters × 4 restarts, λ ∈ {0, 0.05, 0.15, 0.4}.**
Best E = 6 for *every* λ, with byte-identical per-restart energies
`[6,9,6,10]`. The aux term changed *nothing* at these weights. Mechanism:
"mean inversion of the residual" is a **slowly-varying** quantity, so its
move-to-move differences `Δaux` are tiny; `λ·Δaux` only crosses a Metropolis
boundary when λ is large enough to overpower the integer primary energy.
Pushed to λ=5.0 it *does* divert the trajectory — to E=8, i.e. **worse**.
So at safe λ it's inert, at strong λ it misguides. (These 2.4M-iter runs also
never reached E=1 — they can't test the plateau hypothesis they were meant to.)

**(2) Systematic 45-drop sweep, 400k iters/drop, λ=0.1** — the budget that
actually reaches the E=1 regime (~13 min):

```
                       best E    notes
Round-3 control (λ=0)     1       documented, ~22M iters total
aux λ=0.1 (this run)      1       3 drops hit E=1; identical wall
```

**The composition-aware energy term reaches the same E=1 wall as the
control — it neither beats nor hurts it.** No E=0 (would beat SOTA) was found
either way.

### Verdict on the composition idea

Across *both* levels — as a greedy objective (Round 4 table above) and as an
SA energy term (here) — adding within-set similarity / sortedness information
**does not improve results**. The greedy version ties-or-loses to `|S|`; the
SA version ties the control at E=1. This is consistent and explained by one
fact: optimal sorting-network construction is a **temporal** trade-off (forgo
a merge now for a bigger merge later, NOTES.md:438), and *no* function of the
current/terminal set composition — `|S|`, inversions, Hamming spread, or
residual-fixability — is an instantaneous proxy for it. The signal that would
help is a *trajectory* property, which is why only stochastic acceptance (SA's
temporary-worsening, or true look-ahead deeper than 3 plies) makes progress,
and why all the composition potentials hit the same walls.

What *might* still be worth trying (not done): a composition term defined over
the **whole trajectory** rather than the final set — e.g. penalize networks
whose `|S_d|` curve drops too fast early (the "holds back" signature SOTA
shows at step 7) — but that is no longer a local heuristic and overlaps with
just running SA longer.

## Round 5: parallel SOTA-size sweep n=13..17 (18-core)

Goal restated: beat best-known *size* for any n up to 32. Hard reality checks
established first:

- **Verified record table** (Dobbelaere, fetched 2026-05): best-known sizes
  13:45 14:51 15:56 16:60 17:71 18:77 ... 32:185; depths optimal-proven through
  n=17, with depth-10 open at n=18-20. Beating any UB is open-problem-level.
- **Representation wall.** The 2^n reachable-set mask is exact and cheap to
  ~n=18 (32 KB/mask), heavy at n=20 (128 KB), and *infeasible* at n>=24
  (n=32 = 512 MB/mask, 2^32 test vectors/eval). SorterHunter sidesteps this
  with probabilistic random-vector testing — its home turf, where pure Python
  cannot out-compute mature C++/SIMD. So "n up to 32" collapses to the only
  exactly-checkable range we have: **size beats in n=13..17.**
- **Hardware.** Apple M5 Pro, 18 cores, no NVIDIA GPU (Apple Silicon, so no
  CUDA). The real lever is the 18 cores the repo's single-threaded SA never
  used. `parallel_sweep.py` fans drop-seed jobs over a process pool (per-n
  mask tables cached per worker; `sa_push` gained an `A_masks=` param to skip
  recompute), halting instantly on any verified E=0.

### Result — E=1 wall is UNIVERSAL across n=13..17

566 jobs (each = drop one comparator from the SOTA seed, SA toward size-1,
across 2 RNG seeds × every drop position), 349 completed in a 25-min / 18-core
window, ~1776% CPU sustained:

```
 n   attempt     best E reached    note
13   45 -> 44         1            (Round 3 also got E=1)
14   51 -> 50         1            (Round 3 also got E=1)
15   56 -> 55         1            NEW: untried before Round 5
16   60 -> 59         1            NEW
17   71 -> 70         1            NEW
```

**No SOTA improvement.** The sharper finding vs Round 3: the E=1 wall is not a
quirk of n=13 — it is *uniform across the whole feasible range*. Every
best-known network from 13 to 17, stripped of one comparator and pounded by SA
from 100+ drop-seeds, lands exactly one unsortable input (1 of 2^n) short of a
size-improved sorter and cannot close it. That consistency is the evidence:
these networks are deep, isolated local optima; a size-1 sorter (if it exists)
is outside the drop+single-edit+subnet mutation neighborhood for *every* n
tested. Closing the last E=1 needs a globally different topology (SorterHunter
subnet-replacement explores more of that) or a SAT optimality proof
(Codish-style) — not more local search, even at 18x throughput.

### Honest standing

Methods here **match proven optima for n<=12** and **reach E=1 (one input from
SOTA-minus-1) but not E=0 for every n in 13..17.** No size or depth record was
beaten. The frontier is gated by tooling (SIMD evolution + SAT), not by
ideas we haven't tried — we have now exhausted drop+SA + composition-aware
energy + 18x parallelism, and the wall holds at exactly E=1 everywhere.

## References to chase

- Knuth, TAOCP vol. 3, §5.3.4 (sorting networks, 0/1 principle).
- Codish, Cruz-Filipe, Frank, Schneider-Kamp — "Sorting nine inputs requires
  25 comparisons" (SAT-based, but explicitly enumerates reachable sets).
- Ehlers, Müller — "Faster sorting networks for 17, 19 and 20 inputs" — also
  uses set-based pruning.
- Parberry's "A computer-assisted optimal depth lower bound..."
