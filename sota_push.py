"""Aggressive SA push to beat SOTA size on n=13..17.

Seeds the search from the current best-known network and targets size-1.
Uses extended budget, multiple restarts, and stronger mutation operators
(subnet replacement + block swap) on top of the regular SA mutations.
"""

from __future__ import annotations
import math
import random
import sys
import time

from greedy import (
    _popcount,
    apply_comparator,
    precompute_A_masks,
    sorted_set_mask,
    verify,
)
from greedy_sim import inv_table
from sota_seeds import ALL_SEEDS


def make_pairs_list(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def build_snapshots(net, n, A_masks):
    full = (1 << (1 << n)) - 1
    out = [full]
    S = full
    for pair in net:
        S = apply_comparator(S, *pair, A_masks[pair])
        out.append(S)
    return out


def sa_push(n: int, target_size: int, seed_net: list[tuple[int, int]],
            max_iters: int = 3_000_000,
            T0: float = 4.0,
            T_min: float = 5e-4,
            restart_after: int = 60_000,
            rng_seed: int | None = None,
            verbose: bool = True,
            log_interval: int = 50_000,
            subnet_prob: float = 0.10,
            aux_lambda: float = 0.0,
            aux_mode: str = "phi",
            A_masks: dict | None = None) -> tuple[list[tuple[int, int]], int, dict]:
    """SA from seed_net, dropping one comparator to length target_size.

    Special mutations on top of the base set:
      - subnet replacement: pick a contiguous slice of length L (2..6), replace
        with L random comparators on a random subset of wires

    Auxiliary energy term (vmallela's within-set composition idea):
      acceptance is driven by  Etot = E + aux_lambda * aux(S_final), where E is
      the primary unsorted-output count (still the success metric) and aux is a
      "how fixable is the residual" potential that gives SA a gradient inside
      the flat E>=1 plateaus that stalled Round 3:
        aux_mode="phi":    mean inversion count of the residual (unsorted)
                           vectors  -- low = each bad output is near-sorted.
        aux_mode="none":   disables the term (original behaviour).
    With aux_lambda=0 this is byte-for-byte the original sa_push.
    """
    if rng_seed is not None:
        random.seed(rng_seed)

    if A_masks is None:
        A_masks = precompute_A_masks(n)
    sorted_mask = sorted_set_mask(n)
    pairs = make_pairs_list(n)
    full = (1 << (1 << n)) - 1
    not_sorted = full ^ sorted_mask
    tbl = inv_table(n) if (aux_lambda > 0.0 and aux_mode != "none") else None

    def energy(S):
        return _popcount(S & not_sorted)

    def aux(S):
        if tbl is None:
            return 0.0
        residual = S & not_sorted
        if residual == 0:
            return 0.0
        cnt = 0
        tot = 0
        x = residual
        while x:
            b = x & (-x)
            tot += tbl[b.bit_length() - 1]
            cnt += 1
            x ^= b
        return tot / cnt  # mean inversion of unsorted outputs

    def total(S):
        return energy(S) + aux_lambda * aux(S)

    # Seed: drop one comparator from seed_net so length matches target_size
    base = list(seed_net)
    if len(base) > target_size:
        drop_pos = random.randint(0, len(base) - 1)
        base = base[:drop_pos] + base[drop_pos + 1:]
    while len(base) > target_size:
        drop_pos = random.randint(0, len(base) - 1)
        base = base[:drop_pos] + base[drop_pos + 1:]
    while len(base) < target_size:
        base.append(random.choice(pairs))

    net = base
    snapshots = build_snapshots(net, n, A_masks)
    E = energy(snapshots[-1])
    Etot = total(snapshots[-1])
    best_E = E
    best_net = list(net)
    if verbose:
        print(f"  init E={E}, target_size={target_size}, n={n}")

    T = T0
    alpha = (T_min / T0) ** (1.0 / max_iters)

    iters_since_improvement = 0
    started = time.time()
    accepts = 0
    proposed = 0

    for it in range(max_iters):
        old_net = None
        k_start = None
        r = random.random()

        if r < subnet_prob and len(net) >= 8:
            # subnet replacement
            L = random.randint(2, min(6, len(net) - 1))
            start = random.randint(0, len(net) - L)
            old_net = list(net)
            for kk in range(start, start + L):
                net[kk] = random.choice(pairs)
            k_start = start
        else:
            # standard single-position mutation
            k = random.randint(0, len(net) - 1)
            old_pair = net[k]
            m = random.random()
            if m < 0.5:
                new_pair = random.choice(pairs)
            elif m < 0.78:
                i, j = old_pair
                other = random.randint(0, n - 1)
                tries = 0
                while (other == i or other == j) and tries < 8:
                    other = random.randint(0, n - 1)
                    tries += 1
                if other == i or other == j:
                    continue
                if random.random() < 0.5:
                    a, b = sorted([other, j])
                else:
                    a, b = sorted([i, other])
                new_pair = (a, b)
            else:
                # block swap with neighbor
                k2 = random.randint(max(0, k - 4), min(len(net) - 1, k + 4))
                if k2 == k:
                    continue
                net[k], net[k2] = net[k2], net[k]
                old_net = list(net)  # for revert
                old_net[k], old_net[k2] = old_net[k2], old_net[k]  # this is the original
                k_start = min(k, k2)
                new_snapshots = snapshots[:k_start + 1]
                S = snapshots[k_start]
                for pair in net[k_start:]:
                    S = apply_comparator(S, *pair, A_masks[pair])
                    new_snapshots.append(S)
                new_E = energy(new_snapshots[-1])
                new_Etot = total(new_snapshots[-1])
                dE = new_Etot - Etot
                proposed += 1
                if dE <= 0 or random.random() < math.exp(-dE / T):
                    snapshots = new_snapshots
                    E = new_E
                    Etot = new_Etot
                    accepts += 1
                    if E < best_E:
                        best_E = E
                        best_net = list(net)
                        iters_since_improvement = 0
                        if verbose:
                            print(f"  iter {it:>8d}  T={T:.4f}  E={E}")
                        if E == 0:
                            return best_net, best_E, {
                                "iters": it + 1, "elapsed": time.time() - started}
                    else:
                        iters_since_improvement += 1
                else:
                    net[k], net[k2] = net[k2], net[k]
                    iters_since_improvement += 1
                T *= alpha
                continue
            if new_pair == old_pair:
                continue
            old_net = list(net)
            net[k] = new_pair
            k_start = k

        # Recompute snapshots
        new_snapshots = snapshots[:k_start + 1]
        S = snapshots[k_start]
        for pair in net[k_start:]:
            S = apply_comparator(S, *pair, A_masks[pair])
            new_snapshots.append(S)
        new_E = energy(new_snapshots[-1])
        new_Etot = total(new_snapshots[-1])
        proposed += 1

        dE = new_Etot - Etot
        accept = dE <= 0 or random.random() < math.exp(-dE / T)
        if accept:
            snapshots = new_snapshots
            E = new_E
            Etot = new_Etot
            accepts += 1
            if E < best_E:
                best_E = E
                best_net = list(net)
                iters_since_improvement = 0
                if verbose:
                    print(f"  iter {it:>8d}  T={T:.4f}  E={E}")
                if E == 0:
                    break
            else:
                iters_since_improvement += 1
        else:
            net = old_net
            iters_since_improvement += 1

        if iters_since_improvement >= restart_after:
            # heavy perturbation
            perturb_count = max(3, target_size // 4)
            for _ in range(perturb_count):
                kk = random.randint(0, len(net) - 1)
                net[kk] = random.choice(pairs)
            snapshots = build_snapshots(net, n, A_masks)
            E = energy(snapshots[-1])
            Etot = total(snapshots[-1])
            T = max(T, T0 * 0.6)
            iters_since_improvement = 0
            if verbose and (it % log_interval) == 0:
                print(f"  iter {it:>8d}  perturb -> E={E}  best={best_E}")

        T *= alpha

    return best_net, best_E, {
        "iters": it + 1,
        "elapsed": time.time() - started,
        "accept_rate": accepts / max(1, proposed),
    }


def push(n: int, sota_size: int, restarts: int = 6, iters_per: int = 1_500_000,
         aux_lambda: float = 0.0, aux_mode: str = "phi"):
    """Try to find an n-input sorter of size sota_size - 1."""
    target = sota_size - 1
    seed = ALL_SEEDS.get((n, sota_size))
    if seed is None:
        print(f"no seed for ({n}, {sota_size}); skipping")
        return None
    assert verify(n, seed), f"seed network ({n},{sota_size}) doesn't sort!"
    print(f"\n=== n={n} pushing {sota_size} -> {target}  ({restarts} restarts × {iters_per} iters,"
          f" aux_lambda={aux_lambda} mode={aux_mode}) ===")
    overall_best_E = float("inf")
    overall_best_net = None
    for r in range(restarts):
        print(f"-- restart {r}")
        net, E, st = sa_push(n, target, list(seed),
                             max_iters=iters_per,
                             rng_seed=10_000 + r * 137,
                             verbose=True,
                             T0=3.5 + 0.1 * r,
                             T_min=4e-4,
                             aux_lambda=aux_lambda,
                             aux_mode=aux_mode)
        print(f"  end of restart {r}: E={E}, t={st.get('elapsed', 0):.1f}s")
        if E < overall_best_E:
            overall_best_E = E
            overall_best_net = net
        if E == 0:
            print(f"  *** FOUND n={n} target={target} -- SOTA BEATEN ***")
            break
    print(f"== best E for n={n}->{target}: {overall_best_E}")
    if overall_best_E == 0:
        print(f"network: {overall_best_net}")
        assert verify(n, overall_best_net)
    return overall_best_net, overall_best_E


if __name__ == "__main__":
    n = int(sys.argv[1])
    sota = int(sys.argv[2])
    restarts = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 1_500_000
    aux_lambda = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    push(n, sota, restarts=restarts, iters_per=iters, aux_lambda=aux_lambda)
