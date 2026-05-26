"""Exhaustive (2,1)-opt: from a known size-c sorter, remove 2 comparators
and insert 1 at any position. If any produces a sorter, we have size c-1.

Cost for n=13, c=45: C(45,2) × (c-1) × C(13,2) ≈ 990 × 44 × 78 ≈ 3.4M trials.
Each trial = O(c-1) mask ops. With n=13 (8192-bit mask), this is ~1 minute.
"""

from __future__ import annotations
import sys
import time

from greedy import (
    apply_comparator,
    precompute_A_masks,
    sorted_set_mask,
    verify,
)
from sota_seeds import ALL_SEEDS


def two_one_opt(n: int, net: list[tuple[int, int]],
                early_stop: bool = True,
                verbose: bool = True) -> list[tuple[int, int]] | None:
    A_masks = precompute_A_masks(n)
    sorted_mask = sorted_set_mask(n)
    full = (1 << (1 << n)) - 1
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    started = time.time()
    tried = 0
    c = len(net)

    # outer: pair (i, j) of positions to remove (i < j)
    for i in range(c):
        for j in range(i + 1, c):
            base = net[:i] + net[i+1:j] + net[j+1:]
            assert len(base) == c - 2
            # build snapshots of base
            snaps = [full]
            S = full
            for pair in base:
                S = apply_comparator(S, *pair, A_masks[pair])
                snaps.append(S)
            # try insertion at any position with any comparator
            for p in range(c - 1):
                S_p = snaps[p]
                for new_pair in pairs:
                    S_after = apply_comparator(S_p, *new_pair, A_masks[new_pair])
                    # replay suffix
                    S_test = S_after
                    for pair in base[p:]:
                        S_test = apply_comparator(S_test, *pair, A_masks[pair])
                    tried += 1
                    if S_test == sorted_mask:
                        if verbose:
                            print(f"  HIT: removed positions {i},{j}, "
                                  f"inserted {new_pair} at {p}  "
                                  f"after {tried} trials, {time.time()-started:.1f}s")
                        cand = base[:p] + [new_pair] + base[p:]
                        if verify(n, cand):
                            return cand
        if verbose and (i % 5) == 0:
            elapsed = time.time() - started
            print(f"  i={i}/{c}  tried={tried}  elapsed={elapsed:.1f}s")
    if verbose:
        print(f"  no hit. tried {tried} trials in {time.time()-started:.1f}s")
    return None


if __name__ == "__main__":
    n = int(sys.argv[1])
    sz = int(sys.argv[2])
    net = ALL_SEEDS[(n, sz)]
    assert verify(n, net), "seed doesn't sort"
    print(f"(2,1)-opt search: n={n}, seed_size={sz} -> target {sz-1}")
    found = two_one_opt(n, list(net))
    if found is not None:
        print(f"\n*** SOTA BEATEN: n={n}, size={len(found)} ***")
        print(f"network: {found}")
    else:
        print(f"\nno (2,1)-opt improvement found for n={n}, size {sz} -> {sz-1}")
