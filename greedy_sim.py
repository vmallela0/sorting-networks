"""
Greedy sorting-network construction with similarity / sortedness potentials,
not just raw |S|.

Motivation (vmallela's idea): two reachable sets of the *same cardinality* can
be very differently positioned for future merges depending on where the
unsorted bits sit. Comparators preserve Hamming weight, so S decomposes into
n+1 weight classes, each of which must collapse to its single sorted vector.
Within a class, distance-to-sorted is measured by inversions
  inv(v) = #{ i<j : v_i = 1, v_j = 0 }.
Phi(S) = sum_{v in S} inv(v) is a strictly-monotone "sortedness" potential.

We compare scoring modes for the next-comparator choice:
  card      : minimize |S2|                       (the original greedy)
  phi       : minimize Phi(S2)
  card_phi  : lexicographic (|S2|, Phi(S2))        -- |S| first, Phi tiebreak
  phi_card  : lexicographic (Phi(S2), |S2|)        -- Phi first, |S| tiebreak
  weighted  : minimize |S2| + alpha * Phi(S2)
"""
from __future__ import annotations
import sys

from greedy import (
    _popcount, precompute_A_masks, apply_comparator, sorted_set_mask, verify,
)


def inv_table(n: int) -> list[int]:
    """inv_table[v] = number of out-of-order pairs (i<j with bit_i=1,bit_j=0)."""
    size = 1 << n
    tbl = [0] * size
    for v in range(size):
        c = 0
        for i in range(n):
            if (v >> i) & 1:
                # count zeros at higher index j>i  -> these are inversions
                for j in range(i + 1, n):
                    if not ((v >> j) & 1):
                        c += 1
        tbl[v] = c
    return tbl


def phi_of(S: int, tbl: list[int]) -> int:
    """Sum of inv over the vectors present in mask S."""
    total = 0
    x = S
    while x:
        b = x & (-x)
        total += tbl[b.bit_length() - 1]
        x ^= b
    return total


def spread_of(S: int, n: int) -> int:
    """Total pairwise Hamming distance over vectors in S.

    Equals sum_c (#ones at coord c)*(#zeros at coord c). Low = the surviving
    vectors are mutually similar (vmallela's within-set similarity idea).
    O(n * |S|).
    """
    ones = [0] * n
    cnt = 0
    x = S
    while x:
        b = x & (-x)
        v = b.bit_length() - 1
        cnt += 1
        for c in range(n):
            if (v >> c) & 1:
                ones[c] += 1
        x ^= b
    total = 0
    for c in range(n):
        total += ones[c] * (cnt - ones[c])
    return total


def greedy_sim(n: int, mode: str = "card_phi", alpha: float = 0.01,
               max_steps: int | None = None, verbose: bool = False):
    size = 1 << n
    S = (1 << size) - 1
    target = sorted_set_mask(n)
    A_masks = precompute_A_masks(n)
    tbl = inv_table(n)
    if max_steps is None:
        max_steps = n * n * 4
    network: list[tuple[int, int]] = []
    last_used: dict[tuple[int, int], int] = {}

    def score(S2: int) -> tuple:
        c = _popcount(S2)
        if mode == "card":
            return (c,)
        if mode == "phi":
            return (phi_of(S2, tbl),)
        if mode == "card_phi":
            return (c, phi_of(S2, tbl))
        if mode == "phi_card":
            return (phi_of(S2, tbl), c)
        if mode == "weighted":
            return (c + alpha * phi_of(S2, tbl),)
        if mode == "spread":
            return (spread_of(S2, n),)
        if mode == "card_spread":          # |S| first, low spread tiebreak
            return (c, spread_of(S2, n))
        if mode == "card_spread_hi":       # |S| first, HIGH spread tiebreak
            return (c, -spread_of(S2, n))
        raise ValueError(mode)

    while S != target and len(network) < max_steps:
        cur = score(S)
        best = None
        best_S = S
        best_score = cur
        for pair, A in A_masks.items():
            S2 = apply_comparator(S, *pair, A)
            if S2 == S:
                continue
            sc = score(S2)
            if sc < best_score or best is None:
                best_score = sc
                best_S = S2
                best = pair
        # best_score may not be < cur for card/weighted on a lateral; that's
        # fine -- we still take the best S-changing move (which always exists
        # while S != target). Tie-break ambiguity is resolved by iteration
        # order, matching the original greedy's determinism.
        if best is None:
            break
        network.append(best)
        last_used[best] = len(network)
        S = best_S
        if verbose:
            print(f"step {len(network):3d}: {best}  |S|={_popcount(S)} "
                  f"Phi={phi_of(S, tbl)}")

    return network, S


MODES = ["card", "card_phi", "spread", "card_spread", "card_spread_hi"]
KNOWN = {2: 1, 3: 3, 4: 5, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29,
         11: 35, 12: 39, 13: 45, 14: 51, 15: 56, 16: 60}


def main() -> None:
    ns = [int(a) for a in sys.argv[1:]] or list(range(4, 13))
    print(f"{'n':>3} {'known':>6} " + " ".join(f"{m:>9}" for m in MODES))
    for n in ns:
        target = sorted_set_mask(n)
        row = []
        for m in MODES:
            net, S = greedy_sim(n, mode=m)
            ok = (S == target) and verify(n, net)
            sz = len(net) if ok else -1
            opt = KNOWN.get(n)
            tag = ""
            if ok and opt is not None:
                d = sz - opt
                tag = "+%d" % d if d > 0 else ("OK" if d == 0 else "?%d" % d)
            cell = f"{sz}{tag}" if ok else "FAIL"
            row.append(cell)
        print(f"{n:>3} {KNOWN.get(n, '?'):>6} " + " ".join(f"{c:>9}" for c in row))


if __name__ == "__main__":
    main()
