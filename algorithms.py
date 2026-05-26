"""All sorting-network construction algorithms, plus Batcher's baseline."""

from __future__ import annotations
from itertools import combinations
from typing import Iterable, Iterator

from greedy import (
    _popcount,
    apply_comparator,
    precompute_A_masks,
    sorted_set_mask,
    verify,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def network_depth(network: list[tuple[int, int]], n: int) -> int:
    wire_depth = [0] * n
    total = 0
    for i, j in network:
        d = max(wire_depth[i], wire_depth[j]) + 1
        wire_depth[i] = wire_depth[j] = d
        total = max(total, d)
    return total


def apply_layer(S: int, layer: Iterable[tuple[int, int]],
                A_masks: dict[tuple[int, int], int]) -> int:
    for pair in layer:
        S = apply_comparator(S, *pair, A_masks[pair])
    return S


# --------------------------------------------------------------------------
# Variant 1: sequential greedy with k-ply look-ahead (k=1 == base greedy)
# --------------------------------------------------------------------------


def lookahead_greedy(n: int, plies: int = 2, max_steps: int | None = None
                     ) -> tuple[list[tuple[int, int]], int]:
    size = 1 << n
    full_S = (1 << size) - 1
    target = sorted_set_mask(n)
    A_masks = precompute_A_masks(n)
    if max_steps is None:
        max_steps = n * n * 4

    def best_card_within(S: int, depth: int) -> int:
        if depth == 0 or S == target:
            return _popcount(S)
        best = _popcount(S)
        for pair, A in A_masks.items():
            S2 = apply_comparator(S, *pair, A)
            if S2 == S:
                continue
            c = best_card_within(S2, depth - 1)
            if c < best:
                best = c
        return best

    S = full_S
    network: list[tuple[int, int]] = []
    while S != target and len(network) < max_steps:
        best_pair = None
        best_S = S
        best_score = None
        for pair, A in A_masks.items():
            S2 = apply_comparator(S, *pair, A)
            if S2 == S:
                continue
            score = best_card_within(S2, plies - 1)
            if best_score is None or score < best_score:
                best_score = score
                best_pair = pair
                best_S = S2
        if best_pair is None:
            # lateral fallback
            for pair, A in A_masks.items():
                S2 = apply_comparator(S, *pair, A)
                if S2 != S:
                    best_pair = pair
                    best_S = S2
                    break
        if best_pair is None:
            break
        network.append(best_pair)
        S = best_S
    return network, S


# --------------------------------------------------------------------------
# Variant 2: beam search over sequential comparator choices
# --------------------------------------------------------------------------


def beam_search(n: int, beam_width: int = 100,
                max_steps: int | None = None) -> tuple[list[tuple[int, int]], int]:
    size = 1 << n
    full_S = (1 << size) - 1
    target = sorted_set_mask(n)
    A_masks = precompute_A_masks(n)
    if max_steps is None:
        max_steps = n * n * 4

    beams: list[tuple[int, tuple[tuple[int, int], ...]]] = [(full_S, ())]
    for _ in range(max_steps):
        # check for termination
        for S, net in beams:
            if S == target:
                return list(net), S
        # expand
        seen: dict[int, tuple[tuple[int, int], ...]] = {}
        for S, net in beams:
            for pair, A in A_masks.items():
                S2 = apply_comparator(S, *pair, A)
                if S2 == S:
                    continue
                if S2 not in seen or len(seen[S2]) > len(net) + 1:
                    seen[S2] = net + (pair,)
        if not seen:
            break
        ranked = sorted(seen.items(), key=lambda kv: (_popcount(kv[0]), len(kv[1])))
        beams = [(S, net) for S, net in ranked[:beam_width]]

    beams.sort(key=lambda x: (_popcount(x[0]), len(x[1])))
    return list(beams[0][1]), beams[0][0]


# --------------------------------------------------------------------------
# Variant 3: layer-greedy (inner-greedy within each round)
# --------------------------------------------------------------------------


def layer_greedy_inner(n: int, max_layers: int | None = None
                       ) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]], int]:
    size = 1 << n
    full_S = (1 << size) - 1
    target = sorted_set_mask(n)
    A_masks = precompute_A_masks(n)
    if max_layers is None:
        max_layers = n * n

    S = full_S
    network: list[tuple[int, int]] = []
    layers: list[list[tuple[int, int]]] = []
    while S != target and len(layers) < max_layers:
        used: set[int] = set()
        layer: list[tuple[int, int]] = []
        cur_S = S
        while True:
            best = None
            best_S = cur_S
            best_card = _popcount(cur_S)
            for pair, A in A_masks.items():
                i, j = pair
                if i in used or j in used:
                    continue
                S2 = apply_comparator(cur_S, *pair, A)
                c = _popcount(S2)
                if c < best_card:
                    best_card = c
                    best_S = S2
                    best = pair
            if best is None:
                break
            used.add(best[0])
            used.add(best[1])
            layer.append(best)
            cur_S = best_S
        if not layer:
            # no disjoint reduction — lateral seq fallback
            for pair, A in A_masks.items():
                S2 = apply_comparator(S, *pair, A)
                if S2 != S:
                    layer = [pair]
                    cur_S = S2
                    break
        if not layer:
            break
        layers.append(layer)
        network.extend(layer)
        S = cur_S
    return network, layers, S


# --------------------------------------------------------------------------
# Variant 4: layer-greedy (exhaustive over matchings of K_n)
# --------------------------------------------------------------------------


def all_matchings(n: int) -> list[tuple[tuple[int, int], ...]]:
    """All non-empty matchings (sets of disjoint pairs) of K_n."""
    out: list[tuple[tuple[int, int], ...]] = []

    def rec(start: int, used: int, current: list[tuple[int, int]]) -> None:
        if current:
            out.append(tuple(current))
        for i in range(start, n):
            if used & (1 << i):
                continue
            for j in range(i + 1, n):
                if used & (1 << j):
                    continue
                current.append((i, j))
                rec(i + 1, used | (1 << i) | (1 << j), current)
                current.pop()

    rec(0, 0, [])
    return out


def layer_greedy_exhaustive(n: int, max_layers: int | None = None
                            ) -> tuple[list[tuple[int, int]], list[list[tuple[int, int]]], int]:
    size = 1 << n
    full_S = (1 << size) - 1
    target = sorted_set_mask(n)
    A_masks = precompute_A_masks(n)
    matchings = all_matchings(n)
    if max_layers is None:
        max_layers = n * n

    S = full_S
    network: list[tuple[int, int]] = []
    layers: list[list[tuple[int, int]]] = []
    while S != target and len(layers) < max_layers:
        best_S = S
        best_layer = None
        best_card = _popcount(S)
        for layer in matchings:
            S2 = apply_layer(S, layer, A_masks)
            c = _popcount(S2)
            if c < best_card or (c == best_card and best_layer is None):
                if c < best_card:
                    best_card = c
                    best_layer = list(layer)
                    best_S = S2
        if best_layer is None:
            # lateral: any matching that changes S
            for layer in matchings:
                S2 = apply_layer(S, layer, A_masks)
                if S2 != S:
                    best_layer = list(layer)
                    best_S = S2
                    break
        if best_layer is None:
            break
        layers.append(best_layer)
        network.extend(best_layer)
        S = best_S
    return network, layers, S


# --------------------------------------------------------------------------
# Variant 5: local-search polish (delete-if-redundant)
# --------------------------------------------------------------------------


def is_sorter(network: Iterable[tuple[int, int]], n: int) -> bool:
    for v in range(1 << n):
        x = v
        for i, j in network:
            bi = (x >> i) & 1
            bj = (x >> j) & 1
            if bi == 1 and bj == 0:
                x ^= (1 << i) | (1 << j)
        prev = 0
        for w in range(n):
            b = (x >> w) & 1
            if b < prev:
                return False
            prev = b
    return True


def polish(network: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    cur = list(network)
    changed = True
    while changed:
        changed = False
        for idx in range(len(cur)):
            cand = cur[:idx] + cur[idx + 1:]
            if is_sorter(cand, n):
                cur = cand
                changed = True
                break
    return cur


# --------------------------------------------------------------------------
# Variant 6: Batcher's odd-even merge sort (baseline)
# --------------------------------------------------------------------------


def batcher_oem(n: int) -> list[tuple[int, int]]:
    """Batcher's odd-even merge sort. Works for any n; reduces to identity on
    the unused wires when n is not a power of 2."""
    network: list[tuple[int, int]] = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        a, b = i + j, i + j + k
                        if a < b:
                            network.append((a, b))
            k //= 2
        p *= 2
    return network


# --------------------------------------------------------------------------
# Trajectory of |S| over the network for plotting / inspection
# --------------------------------------------------------------------------


def trajectory(network: Iterable[tuple[int, int]], n: int) -> list[int]:
    A_masks = precompute_A_masks(n)
    size = 1 << n
    S = (1 << size) - 1
    out = [_popcount(S)]
    for pair in network:
        S = apply_comparator(S, *pair, A_masks[pair])
        out.append(_popcount(S))
    return out
