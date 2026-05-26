"""Parallel tempering for fixed-size sorting network search.

Maintains K chains at geometrically-spaced temperatures, each doing its
own SA-style mutation steps. Every `swap_interval` iterations, attempts
to swap adjacent chains with Metropolis acceptance.

Theoretical advantage over single-chain SA: high-T chains explore
across deep barriers, low-T chains refine near optima, and the swaps
ferry good states between them. This often crosses the narrow E=1
"valleys" that single-chain SA can't escape.
"""

from __future__ import annotations
import math
import random
import time

from greedy import (
    _popcount,
    apply_comparator,
    precompute_A_masks,
    sorted_set_mask,
)
from sa import build_snapshots, make_pairs_list


def parallel_tempering(n: int, target_size: int, seed_net: list,
                       K: int = 6,
                       T_low: float = 0.08,
                       T_high: float = 4.0,
                       max_iters: int = 500_000,
                       swap_interval: int = 800,
                       restart_after: int = 80_000,
                       rng_seed: int | None = None,
                       verbose: bool = True):
    if rng_seed is not None:
        random.seed(rng_seed)
    A_masks = precompute_A_masks(n)
    sorted_mask = sorted_set_mask(n)
    pairs = make_pairs_list(n)
    full = (1 << (1 << n)) - 1
    not_sorted = full ^ sorted_mask

    def energy(S):
        return _popcount(S & not_sorted)

    # geometric temperature ladder
    temps = [T_low * (T_high / T_low) ** (k / (K - 1)) for k in range(K)]

    chains = []
    for k in range(K):
        # diversify initial nets: hottest chains start randomized,
        # coldest chain starts from a clean drop of the seed
        if k == 0:
            net = list(seed_net[:target_size]) if len(seed_net) >= target_size \
                  else list(seed_net) + [random.choice(pairs)
                                         for _ in range(target_size - len(seed_net))]
        else:
            net = list(seed_net[:target_size]) if len(seed_net) >= target_size \
                  else list(seed_net) + [random.choice(pairs)
                                         for _ in range(target_size - len(seed_net))]
            # add some randomness for hotter chains
            for _ in range(2 * k):
                kk = random.randint(0, len(net) - 1)
                net[kk] = random.choice(pairs)
        snaps = build_snapshots(net, n, A_masks)
        chains.append({
            'net': net, 'snaps': snaps, 'E': energy(snaps[-1]),
            'T': temps[k], 'iters_stale': 0,
        })

    best_E = min(c['E'] for c in chains)
    best_net = list(chains[0]['net'])
    if verbose:
        print(f"PT: K={K} chains, T={[f'{t:.3f}' for t in temps]}")
        print(f"   initial Es: {[c['E'] for c in chains]}")

    started = time.time()
    swaps_attempted = 0
    swaps_accepted = 0
    inner_iters = max_iters // (K + 1)  # roughly distribute

    for it in range(inner_iters):
        # one mutation step per chain
        for c in chains:
            k = random.randint(0, len(c['net']) - 1)
            old_pair = c['net'][k]
            r = random.random()
            if r < 0.55:
                new_pair = random.choice(pairs)
            elif r < 0.85:
                i, j = old_pair
                other = random.randint(0, n - 1)
                t = 0
                while (other == i or other == j) and t < 6:
                    other = random.randint(0, n - 1)
                    t += 1
                if other == i or other == j:
                    continue
                if random.random() < 0.5:
                    a, b = sorted([other, j])
                else:
                    a, b = sorted([i, other])
                new_pair = (a, b)
            else:
                # subnet replacement
                L = random.randint(2, min(5, len(c['net'])))
                start = random.randint(0, len(c['net']) - L)
                old_segment = list(c['net'][start:start + L])
                for kk in range(start, start + L):
                    c['net'][kk] = random.choice(pairs)
                new_snaps = c['snaps'][:start + 1]
                S = c['snaps'][start]
                for pair in c['net'][start:]:
                    S = apply_comparator(S, *pair, A_masks[pair])
                    new_snaps.append(S)
                new_E = energy(new_snaps[-1])
                dE = new_E - c['E']
                if dE <= 0 or random.random() < math.exp(-dE / c['T']):
                    c['snaps'] = new_snaps
                    c['E'] = new_E
                    if new_E < best_E:
                        best_E = new_E
                        best_net = list(c['net'])
                        if verbose:
                            print(f"  iter {it:>7d}  chain{chains.index(c)}  E={new_E}  (subnet)")
                        if best_E == 0:
                            return best_net, 0, {"iters": it, "elapsed": time.time() - started}
                    c['iters_stale'] = 0
                else:
                    for kk, p in enumerate(old_segment):
                        c['net'][start + kk] = p
                    c['iters_stale'] += 1
                continue

            if new_pair == old_pair:
                continue
            c['net'][k] = new_pair
            new_snaps = c['snaps'][:k + 1]
            S = c['snaps'][k]
            for pair in c['net'][k:]:
                S = apply_comparator(S, *pair, A_masks[pair])
                new_snaps.append(S)
            new_E = energy(new_snaps[-1])
            dE = new_E - c['E']
            if dE <= 0 or random.random() < math.exp(-dE / c['T']):
                c['snaps'] = new_snaps
                c['E'] = new_E
                if new_E < best_E:
                    best_E = new_E
                    best_net = list(c['net'])
                    if verbose:
                        ci = chains.index(c)
                        print(f"  iter {it:>7d}  chain{ci}  E={new_E}")
                    if best_E == 0:
                        return best_net, 0, {"iters": it, "elapsed": time.time() - started}
                c['iters_stale'] = 0
            else:
                c['net'][k] = old_pair
                c['iters_stale'] += 1

        # restart any chain that's been stale too long (only hot chains)
        for ci, c in enumerate(chains):
            if c['iters_stale'] >= restart_after and ci >= K // 2:
                # heavy reshuffle
                for _ in range(max(3, target_size // 3)):
                    kk = random.randint(0, len(c['net']) - 1)
                    c['net'][kk] = random.choice(pairs)
                c['snaps'] = build_snapshots(c['net'], n, A_masks)
                c['E'] = energy(c['snaps'][-1])
                c['iters_stale'] = 0

        # swap attempt
        if it > 0 and it % swap_interval == 0:
            for k in range(K - 1):
                Ea, Eb = chains[k]['E'], chains[k + 1]['E']
                Ta, Tb = chains[k]['T'], chains[k + 1]['T']
                delta = (1.0 / Ta - 1.0 / Tb) * (Ea - Eb)
                swaps_attempted += 1
                # delta > 0 => coldest with higher energy is unfavorable;
                # accept w/ prob exp(-delta) if delta > 0
                # standard PT acceptance:
                p = math.exp(min(0.0, delta))
                if random.random() < p:
                    chains[k], chains[k + 1] = chains[k + 1], chains[k]
                    # temps stay attached to indices, so we swap T back
                    chains[k]['T'], chains[k + 1]['T'] = \
                        chains[k + 1]['T'], chains[k]['T']
                    swaps_accepted += 1

    return best_net, best_E, {
        "iters": inner_iters, "elapsed": time.time() - started,
        "swaps_attempted": swaps_attempted, "swaps_accepted": swaps_accepted,
    }


if __name__ == "__main__":
    import sys
    from greedy import verify
    from sota_seeds import ALL_SEEDS

    n = int(sys.argv[1])
    sota = int(sys.argv[2])
    target = sota - 1
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 800_000
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 8

    seed = list(ALL_SEEDS[(n, sota)])
    # drop one comparator (random position)
    random.seed(11)
    drop = random.randint(0, len(seed) - 1)
    seed_minus = seed[:drop] + seed[drop+1:]
    print(f"PT push: n={n}, target={target}, K={K}, iters={iters}")
    best_net, best_E, stats = parallel_tempering(
        n, target, seed_minus, K=K, max_iters=iters, rng_seed=2026)
    print(f"\nbest E = {best_E}, t = {stats['elapsed']:.1f}s")
    if best_E == 0:
        print(f"VERIFIED: {verify(n, best_net)}")
        print(f"*** SOTA BEATEN ***")
        print(f"network: {best_net}")
    else:
        print(f"swap accept rate: {stats.get('swaps_accepted', 0)}/{stats.get('swaps_attempted', 1)} = "
              f"{100*stats.get('swaps_accepted', 0)/max(1, stats.get('swaps_attempted', 1)):.1f}%")
