"""
Greedy sorting network construction via reachable-set minimization.

Knuth's 0/1 principle: track S = set of distinct outputs the partial network
produces over all 2^n binary inputs. S starts as {0,1}^n (|S| = 2^n) and a
correct sorting network ends at exactly the n+1 sorted vectors.

Representation: S is a single Python int used as a bitmask of length 2^n.
Bit position v of the mask is set iff the binary vector v is in S.

A comparator (i, j) with i < j sorts wires i and j (min -> i, max -> j).
It moves any vector with bit_i = 1, bit_j = 0 to its swap, leaves others
alone. As a bitmask operation:

    A_{ij}   = mask of vectors v with bit_i(v)=1, bit_j(v)=0
    moved    = S & A_{ij}
    stay     = S & ~A_{ij}
    new_S    = stay | (moved << (2^j - 2^i))

So one comparator application is O(1) bitwise ops in the mask domain.
"""

from __future__ import annotations
import sys


def _popcount(x: int) -> int:
    # int.bit_count() is 3.10+; fall back to bin().count for older interpreters.
    try:
        return x.bit_count()
    except AttributeError:
        return bin(x).count("1")


def precompute_A_masks(n: int) -> dict[tuple[int, int], int]:
    """A_{ij} = bitmask of vectors with bit_i=1, bit_j=0, for i < j."""
    size = 1 << n
    out: dict[tuple[int, int], int] = {}
    for i in range(n):
        for j in range(i + 1, n):
            A = 0
            for v in range(size):
                if ((v >> i) & 1) == 1 and ((v >> j) & 1) == 0:
                    A |= 1 << v
            out[(i, j)] = A
    return out


def apply_comparator(S: int, i: int, j: int, A_mask: int) -> int:
    moved = S & A_mask
    stay = S & ~A_mask
    return stay | (moved << ((1 << j) - (1 << i)))


def sorted_set_mask(n: int) -> int:
    """Mask of the n+1 sorted vectors 0^k 1^{n-k} (wire 0 = lowest)."""
    full = (1 << n) - 1
    m = 0
    for k in range(n + 1):
        v = full ^ ((1 << k) - 1)  # k low wires = 0, rest = 1
        m |= 1 << v
    return m


def greedy(n: int, allow_lateral: bool = True, max_steps: int | None = None,
           verbose: bool = True) -> tuple[list[tuple[int, int]], int]:
    """Sequential greedy: pick the comparator that maximally reduces |S|.

    With allow_lateral, ties are broken by recency-of-pair to avoid cycling
    on no-op comparators; if no strict reduction exists we accept the first
    lateral move. Returns (network, final_S).
    """
    size = 1 << n
    S = (1 << size) - 1
    target = sorted_set_mask(n)
    A_masks = precompute_A_masks(n)
    if max_steps is None:
        max_steps = n * n * 4
    network: list[tuple[int, int]] = []
    last_used: dict[tuple[int, int], int] = {}

    while S != target and len(network) < max_steps:
        cur = _popcount(S)
        best: tuple[int, int] | None = None
        best_S = S
        best_card = cur
        for pair, A in A_masks.items():
            S2 = apply_comparator(S, *pair, A)
            c = _popcount(S2)
            if c < best_card:
                best_card = c
                best_S = S2
                best = pair
        if best is None:
            if not allow_lateral:
                break
            # lateral: pick any comparator that changes S, least-recently used
            candidates: list[tuple[int, tuple[int, int], int]] = []
            for pair, A in A_masks.items():
                S2 = apply_comparator(S, *pair, A)
                if S2 != S:
                    candidates.append((last_used.get(pair, -1), pair, S2))
            if not candidates:
                break
            candidates.sort()
            _, best, best_S = candidates[0]
            best_card = _popcount(best_S)
        network.append(best)
        last_used[best] = len(network)
        S = best_S
        if verbose:
            print(f"step {len(network):3d}: {best}  |S|={best_card}")

    return network, S


def verify(n: int, network: list[tuple[int, int]]) -> bool:
    """Apply the network to every binary input and check the output is sorted."""
    for v in range(1 << n):
        x = v
        for i, j in network:
            bi = (x >> i) & 1
            bj = (x >> j) & 1
            if bi == 1 and bj == 0:
                x ^= (1 << i) | (1 << j)
        # check sorted: bits non-decreasing from wire 0 upward, i.e. 0^k 1^{n-k}
        prev = 0
        for w in range(n):
            b = (x >> w) & 1
            if b < prev:
                return False
            prev = b
    return True


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"=== greedy sorting network for n = {n} ===")
    network, S = greedy(n)
    target = sorted_set_mask(n)
    print()
    print(f"comparators used: {len(network)}")
    print(f"|S_final|        : {_popcount(S)}  (target n+1 = {n + 1})")
    print(f"S == sorted set  : {S == target}")
    print(f"verify (0/1 test): {verify(n, network)}")
    print(f"network: {network}")


if __name__ == "__main__":
    main()
