"""Simulated annealing for fixed-size sorting networks.

State: list of c comparators. Energy: |S_final ∩ ¬sorted_set|, i.e., the number
of binary inputs whose output is *not* sorted after the network. E = 0 iff the
network sorts.

Snapshot caching: keep S_0, S_1, ..., S_c so a mutation at position k only
requires recomputing S_{k+1}..S_c.

Mutation operators:
  - replace[k]:     net[k] := random comparator
  - swap-wire[k]:   replace one wire of net[k]
  - swap-pos[k]:    swap net[k] with a neighbor (or distant) position
  - smart-replace:  same as replace but biased toward "useless" positions
                    (positions k where |S_{k+1}| == |S_k|)

Cooling: exponential, T_t = T0 * (T_min / T0)^(t / max_iters).
Restart: when no improvement for a while, perturb heavily.
"""

from __future__ import annotations
import math
import random
import time

from greedy import (
    _popcount,
    apply_comparator,
    greedy,
    precompute_A_masks,
    sorted_set_mask,
    verify,
)


def make_pairs_list(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def random_initial_net(n: int, c: int, pairs: list[tuple[int, int]]
                       ) -> list[tuple[int, int]]:
    return [random.choice(pairs) for _ in range(c)]


def build_snapshots(net: list[tuple[int, int]], n: int,
                    A_masks: dict[tuple[int, int], int]) -> list[int]:
    full = (1 << (1 << n)) - 1
    out = [full]
    S = full
    for pair in net:
        S = apply_comparator(S, *pair, A_masks[pair])
        out.append(S)
    return out


def sa(n: int, target_size: int,
       max_iters: int = 500_000,
       T0: float = 3.0,
       T_min: float = 1e-3,
       seed_net: list[tuple[int, int]] | None = None,
       seed_kind: str = "greedy",
       smart_bias: float = 0.4,
       restart_after: int = 30_000,
       verbose: bool = False,
       rng_seed: int | None = None,
       ) -> tuple[list[tuple[int, int]], int, dict]:
    """Run SA targeting a sorting network of size `target_size`.

    Returns (best_net, best_energy, stats). best_energy == 0 means we found
    a true sorting network of size `target_size`.
    """
    if rng_seed is not None:
        random.seed(rng_seed)

    A_masks = precompute_A_masks(n)
    sorted_mask = sorted_set_mask(n)
    pairs = make_pairs_list(n)
    not_sorted_mask = ((1 << (1 << n)) - 1) ^ sorted_mask

    def energy(S: int) -> int:
        return _popcount(S & not_sorted_mask)

    # Initial network
    if seed_net is not None:
        base = list(seed_net)
    elif seed_kind == "greedy":
        base, _ = greedy(n, verbose=False)
    elif seed_kind == "random":
        base = []
    else:
        base = []
    if len(base) >= target_size:
        net = list(base[:target_size])
    else:
        net = list(base) + [random.choice(pairs)
                            for _ in range(target_size - len(base))]

    snapshots = build_snapshots(net, n, A_masks)
    E = energy(snapshots[-1])
    best_E = E
    best_net = list(net)

    T = T0
    alpha = (T_min / T0) ** (1.0 / max_iters)

    iters_since_improvement = 0
    accepts = 0
    proposed = 0
    started = time.time()

    def useless_positions() -> list[int]:
        return [k for k in range(len(net))
                if _popcount(snapshots[k]) == _popcount(snapshots[k + 1])]

    for it in range(max_iters):
        # Choose mutation kind
        r = random.random()
        biased_useless = useless_positions() if (smart_bias > 0 and r < smart_bias) else None

        if biased_useless:
            k = random.choice(biased_useless)
        else:
            k = random.randint(0, len(net) - 1)
        old_pair = net[k]

        m = random.random()
        if m < 0.55:
            new_pair = random.choice(pairs)
            if new_pair == old_pair:
                continue
            new_net_segment = (new_pair,)
            k_start = k
            net[k] = new_pair
        elif m < 0.80:
            # swap one wire
            i, j = old_pair
            other = random.randint(0, n - 1)
            tries = 0
            while (other == i or other == j) and tries < 5:
                other = random.randint(0, n - 1)
                tries += 1
            if other == i or other == j:
                continue
            if random.random() < 0.5:
                a, b = sorted([other, j])
            else:
                a, b = sorted([i, other])
            new_pair = (a, b)
            if new_pair == old_pair:
                continue
            new_net_segment = (new_pair,)
            k_start = k
            net[k] = new_pair
        else:
            # swap with random other position
            k2 = random.randint(0, len(net) - 1)
            if k2 == k:
                continue
            net[k], net[k2] = net[k2], net[k]
            k_start = min(k, k2)
            new_pair = net[k_start]

        # Recompute snapshots from k_start
        new_snapshots = snapshots[:k_start + 1]
        S = snapshots[k_start]
        for pair in net[k_start:]:
            S = apply_comparator(S, *pair, A_masks[pair])
            new_snapshots.append(S)
        new_E = energy(new_snapshots[-1])
        proposed += 1

        dE = new_E - E
        accept = dE <= 0 or random.random() < math.exp(-dE / T)
        if accept:
            snapshots = new_snapshots
            E = new_E
            accepts += 1
            if E < best_E:
                best_E = E
                best_net = list(net)
                iters_since_improvement = 0
                if verbose:
                    print(f"  iter {it:>7d}  T={T:.4f}  E={E}  best={best_E}")
                if best_E == 0:
                    break
            else:
                iters_since_improvement += 1
        else:
            # revert
            if m < 0.80:
                net[k] = old_pair
            else:
                net[k], net[k2] = net[k2], net[k]
            iters_since_improvement += 1

        # restart-style perturbation when stuck
        if iters_since_improvement >= restart_after:
            for _ in range(max(2, target_size // 5)):
                kk = random.randint(0, len(net) - 1)
                net[kk] = random.choice(pairs)
            snapshots = build_snapshots(net, n, A_masks)
            E = energy(snapshots[-1])
            iters_since_improvement = 0
            T = max(T, T0 * 0.5)  # reheat

        T *= alpha

    stats = {
        "iters": it + 1,
        "elapsed": time.time() - started,
        "accept_rate": accepts / max(1, proposed),
        "final_T": T,
    }
    return best_net, best_E, stats


def multi_restart_sa(n: int, target_size: int,
                     restarts: int = 4,
                     max_iters: int = 250_000,
                     **kwargs) -> tuple[list[tuple[int, int]], int, list[dict]]:
    """Run SA multiple times with different seeds and starting points."""
    best_net = None
    best_E = float("inf")
    all_stats = []
    for r in range(restarts):
        seed_kind = "greedy" if r == 0 else "random"
        net, E, stats = sa(n, target_size, max_iters=max_iters,
                           seed_kind=seed_kind, rng_seed=1000 + r, **kwargs)
        stats["restart"] = r
        stats["E"] = E
        all_stats.append(stats)
        if E < best_E:
            best_E = E
            best_net = net
            if E == 0:
                break
    return best_net, best_E, all_stats


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    print(f"SA: n={n}, target_size={target}")
    net, E, stats = multi_restart_sa(n, target, restarts=4, verbose=True,
                                     max_iters=200_000)
    print(f"\nbest E = {E}  (E=0 means we found a {target}-comparator sorter)")
    if E == 0:
        print(f"verified sorter: {verify(n, net)}")
        print("network:", net)
    print("stats:", stats[-1])
