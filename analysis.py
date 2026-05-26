"""Mathematical / discrete-optimization analysis of the |S|-greedy problem.

We probe four questions:

1. Is the reduction function submodular? If so, the (1 − 1/e) matroid-greedy
   bound explains why greedy works at all — but greedy hits *exact* optimum
   on n ≤ 8, much better than 1 − 1/e ≈ 0.63. So there is more structure.

2. What are the canonical lower bounds on size and depth, and how loose are
   they vs. the known optima we're hitting?
     - Knuth info-theoretic:    size ≥ ⌈log2 n!⌉,  depth ≥ ⌈log2 n!⌉ / ⌊n/2⌋
     - |S|-based per-step:      depth ≥ ⌈log2(2^n / (n+1))⌉
                                size  ≥ ⌈(2^n − n − 1) / max_merge⌉
   where max_merge is the largest single-comparator merge from the full
   state.

3. How many distinct reachable sets S are there at each depth d under
   greedy? At each d we record |{S}| up to wire permutations — the
   "orbit count." Small orbit counts at small d suggest aggressive
   symmetry-breaking would shrink any exhaustive search.

4. Compare |S_d| trajectories across methods (greedy, Batcher, optimal).
"""

from __future__ import annotations
import itertools
import math
from typing import Iterable

from greedy import (
    _popcount,
    apply_comparator,
    greedy,
    precompute_A_masks,
    sorted_set_mask,
)


# --------------------------------------------------------------------------
# (1) Submodularity check
# --------------------------------------------------------------------------


def submodularity_check(n: int, samples: int = 200, rng_seed: int = 7
                        ) -> dict:
    """For random pairs of comparator-sets A ⊆ B and a comparator x ∉ B,
    test whether marginal gain f(A ∪ {x}) − f(A) ≥ f(B ∪ {x}) − f(B), where
    f(C) = 2^n − |S after applying comparators in C in arbitrary fixed order|.

    Important caveat: f is *not* a set function in general — sorting networks
    are sequences, not sets. We canonicalize by applying comparators in a
    fixed lex order; results below are for that canonical f.

    Returns counts of (submodular_satisfied, violations, magnitude of biggest
    violation).
    """
    import random
    random.seed(rng_seed)

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    A_masks = precompute_A_masks(n)
    full = (1 << (1 << n)) - 1

    def f(C: tuple[tuple[int, int], ...]) -> int:
        S = full
        for pair in sorted(C):  # canonical lex order
            S = apply_comparator(S, *pair, A_masks[pair])
        return (1 << n) - _popcount(S)

    satisfied = 0
    violations = 0
    worst_violation = 0
    for _ in range(samples):
        # Pick A as random subset, B as A plus extra
        size_A = random.randint(0, len(pairs) // 2)
        size_extra = random.randint(0, len(pairs) // 4)
        A_set = tuple(sorted(random.sample(pairs, size_A)))
        remaining = [p for p in pairs if p not in A_set]
        if not remaining:
            continue
        extra = random.sample(remaining, min(size_extra, len(remaining)))
        B_set = tuple(sorted(set(A_set) | set(extra)))
        # pick x not in B
        not_in_B = [p for p in pairs if p not in B_set]
        if not not_in_B:
            continue
        x = random.choice(not_in_B)
        A_x = tuple(sorted(set(A_set) | {x}))
        B_x = tuple(sorted(set(B_set) | {x}))
        marg_A = f(A_x) - f(A_set)
        marg_B = f(B_x) - f(B_set)
        if marg_A >= marg_B:
            satisfied += 1
        else:
            violations += 1
            worst_violation = max(worst_violation, marg_B - marg_A)
    return {
        "n": n,
        "samples": samples,
        "satisfied": satisfied,
        "violations": violations,
        "worst_violation": worst_violation,
        "submodular_fraction": satisfied / max(1, samples),
    }


# --------------------------------------------------------------------------
# (2) Lower bounds
# --------------------------------------------------------------------------


def lower_bounds(n: int) -> dict:
    """Compute several lower bounds on size and depth of a sorting network."""
    # Knuth (information-theoretic): each comparator yields at most 1 bit, so
    # to distinguish n! permutations we need at least ⌈log2 n!⌉ comparators.
    log2_fact = math.log2(math.factorial(n))
    knuth_size = math.ceil(log2_fact)
    # Per layer we can do at most ⌊n/2⌋ comparators, so depth ≥ size / (n/2).
    knuth_depth = math.ceil(log2_fact / (n // 2)) if n >= 2 else 1

    # |S|-based: at most max_merge merges per step from state S.
    A_masks = precompute_A_masks(n)
    full = (1 << (1 << n)) - 1
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    # max single-comparator merge from the FULL initial state
    max_merge_from_full = 0
    for pair in pairs:
        S2 = apply_comparator(full, *pair, A_masks[pair])
        max_merge_from_full = max(max_merge_from_full,
                                  _popcount(full) - _popcount(S2))
    work = (1 << n) - (n + 1)
    s_size_bound = math.ceil(work / max(1, max_merge_from_full))

    # depth bound: each step at most halves |S| (a single comparator can pair
    # up at most ⌊|S|/2⌋ vectors), so depth ≥ ⌈log2((1<<n)/(n+1))⌉
    s_depth_bound = math.ceil(math.log2((1 << n) / (n + 1))) if n >= 2 else 1

    return {
        "n": n,
        "knuth_size_LB": knuth_size,
        "knuth_depth_LB": knuth_depth,
        "S_size_LB": s_size_bound,
        "S_depth_LB": s_depth_bound,
        "max_merge_from_full": max_merge_from_full,
    }


# --------------------------------------------------------------------------
# (3) Greedy trajectory + symmetry orbit count
# --------------------------------------------------------------------------


def canonicalize_S(S: int, n: int) -> int:
    """Wire-permutation-invariant canonical form of S: minimum mask under all
    n! wire permutations."""
    best = S
    for perm in itertools.permutations(range(n)):
        permuted = 0
        v = S
        bit = 0
        while v:
            if v & 1:
                # remap vector `bit` under wire perm
                new_v = 0
                for w in range(n):
                    if (bit >> w) & 1:
                        new_v |= 1 << perm[w]
                permuted |= 1 << new_v
            v >>= 1
            bit += 1
        if permuted < best:
            best = permuted
    return best


def greedy_trajectory(n: int) -> list[int]:
    """|S_d| over the greedy run."""
    A_masks = precompute_A_masks(n)
    full = (1 << (1 << n)) - 1
    S = full
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    sorted_mask = sorted_set_mask(n)
    traj = [_popcount(S)]
    while S != sorted_mask:
        best_S = S
        best_card = _popcount(S)
        best_pair = None
        for pair in pairs:
            S2 = apply_comparator(S, *pair, A_masks[pair])
            c = _popcount(S2)
            if c < best_card:
                best_card = c
                best_S = S2
                best_pair = pair
        if best_pair is None:
            for pair in pairs:
                S2 = apply_comparator(S, *pair, A_masks[pair])
                if S2 != S:
                    best_S = S2
                    break
            if best_S == S:
                break
        S = best_S
        traj.append(_popcount(S))
    return traj


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    print("=== Lower bounds vs. known optima ===")
    KNOWN = {2: (1, 1), 3: (3, 3), 4: (5, 3), 5: (9, 5), 6: (12, 5),
             7: (16, 6), 8: (19, 6), 9: (25, 7), 10: (29, 7)}
    print(f"{'n':>2}  {'Knuth size':>10}  {'|S| size':>9}  "
          f"{'Knuth depth':>11}  {'|S| depth':>10}    opt(size/depth)")
    for n in range(2, 11):
        lb = lower_bounds(n)
        o_s, o_d = KNOWN[n]
        print(f"{n:>2}  {lb['knuth_size_LB']:>10}  {lb['S_size_LB']:>9}  "
              f"{lb['knuth_depth_LB']:>11}  {lb['S_depth_LB']:>10}    {o_s}/{o_d}")

    print("\n=== Submodularity of f(C) = 2^n - |S(C)| (canonical lex order) ===")
    for n in [4, 5, 6, 7, 8]:
        r = submodularity_check(n, samples=400)
        print(f"  n={n}: {r['satisfied']}/{r['samples']} samples submodular "
              f"({100 * r['submodular_fraction']:.1f}%); "
              f"worst violation Δ={r['worst_violation']}")

    print("\n=== Greedy |S_d| trajectory ===")
    for n in [4, 6, 8, 9]:
        t = greedy_trajectory(n)
        print(f"  n={n} (steps={len(t) - 1}): {t}")


if __name__ == "__main__":
    main()
