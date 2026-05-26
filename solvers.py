"""Discrete-optimization solvers for fixed-size sorting networks.

All solvers share the same problem framing: a network is a list of `target`
comparators, energy = |S_final ∩ ¬sorted_set| ≥ 0 with equality iff the
network sorts. We minimize energy. Implementations included:

  - genetic_algorithm: tournament selection + single-point crossover + mutation
                       (SorterHunter-style, but without the clever subnet ops)
  - tabu_search:       steepest descent + short-term tabu list on moves
  - cross_entropy:     parametric distribution over comparators per position,
                       refit on elite samples
"""

from __future__ import annotations
import collections
import random
from typing import Callable

from greedy import (
    _popcount,
    apply_comparator,
    greedy,
    precompute_A_masks,
    sorted_set_mask,
)


def _pairs(n: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _energy_fn(n: int) -> tuple[Callable[[list[tuple[int, int]]], int], dict]:
    A_masks = precompute_A_masks(n)
    sorted_mask = sorted_set_mask(n)
    not_sorted = ((1 << (1 << n)) - 1) ^ sorted_mask
    full = (1 << (1 << n)) - 1

    def energy(net: list[tuple[int, int]]) -> int:
        S = full
        for pair in net:
            S = apply_comparator(S, *pair, A_masks[pair])
        return _popcount(S & not_sorted)

    return energy, A_masks


# --------------------------------------------------------------------------
# Genetic algorithm
# --------------------------------------------------------------------------


def genetic_algorithm(n: int, target: int,
                      pop_size: int = 80,
                      generations: int = 4000,
                      elite_frac: float = 0.15,
                      tournament_k: int = 4,
                      mutation_prob: float = 0.06,
                      seed_with_greedy: bool = True,
                      rng_seed: int | None = None,
                      verbose: bool = False) -> tuple[list[tuple[int, int]], int]:
    if rng_seed is not None:
        random.seed(rng_seed)
    pairs = _pairs(n)
    energy, _ = _energy_fn(n)

    def random_net() -> list[tuple[int, int]]:
        return [random.choice(pairs) for _ in range(target)]

    if seed_with_greedy:
        greedy_net, _ = greedy(n, verbose=False)
        seed = greedy_net[:target] if len(greedy_net) >= target else \
               greedy_net + [random.choice(pairs) for _ in range(target - len(greedy_net))]
        population = [list(seed)] + [random_net() for _ in range(pop_size - 1)]
    else:
        population = [random_net() for _ in range(pop_size)]

    scored = sorted([(energy(net), net) for net in population], key=lambda x: x[0])
    best_E, best_net = scored[0][0], list(scored[0][1])

    elite_n = max(2, int(elite_frac * pop_size))

    for gen in range(generations):
        if best_E == 0:
            break
        # tournament selection for parents
        def pick():
            cand = random.sample(scored, tournament_k)
            return min(cand, key=lambda x: x[0])[1]

        new_pop = [list(net) for _, net in scored[:elite_n]]
        while len(new_pop) < pop_size:
            p1, p2 = pick(), pick()
            cut1 = random.randint(0, target)
            cut2 = random.randint(cut1, target)
            child = list(p1[:cut1]) + list(p2[cut1:cut2]) + list(p1[cut2:])
            for i in range(target):
                if random.random() < mutation_prob:
                    child[i] = random.choice(pairs)
            new_pop.append(child)

        scored = sorted([(energy(net), net) for net in new_pop], key=lambda x: x[0])
        if scored[0][0] < best_E:
            best_E, best_net = scored[0][0], list(scored[0][1])
            if verbose:
                print(f"  gen {gen:4d}  best_E={best_E}")
    return best_net, best_E


# --------------------------------------------------------------------------
# Tabu search
# --------------------------------------------------------------------------


def tabu_search(n: int, target: int,
                max_iters: int = 100_000,
                tabu_size: int = 80,
                neighborhood_sample: int = 60,
                rng_seed: int | None = None,
                verbose: bool = False) -> tuple[list[tuple[int, int]], int]:
    if rng_seed is not None:
        random.seed(rng_seed)
    pairs = _pairs(n)
    energy, A_masks = _energy_fn(n)

    seed_net, _ = greedy(n, verbose=False)
    if len(seed_net) >= target:
        net = list(seed_net[:target])
    else:
        net = list(seed_net) + [random.choice(pairs)
                                for _ in range(target - len(seed_net))]
    E = energy(net)
    best_E, best_net = E, list(net)

    tabu: collections.deque[tuple[int, tuple[int, int]]] = collections.deque(maxlen=tabu_size)

    for it in range(max_iters):
        # sample neighborhood: (k, new_pair) replacements
        best_move = None
        best_neighbor_E = float("inf")
        best_neighbor_net = None
        # sample some moves
        for _ in range(neighborhood_sample):
            k = random.randint(0, len(net) - 1)
            new_pair = random.choice(pairs)
            if new_pair == net[k]:
                continue
            cand = list(net)
            cand[k] = new_pair
            ce = energy(cand)
            # aspiration: tabu move ok if it strictly beats best ever
            is_tabu = (k, new_pair) in tabu
            if is_tabu and ce >= best_E:
                continue
            if ce < best_neighbor_E:
                best_neighbor_E = ce
                best_move = (k, new_pair)
                best_neighbor_net = cand
        if best_move is None:
            continue
        net = best_neighbor_net
        E = best_neighbor_E
        tabu.append(best_move)
        if E < best_E:
            best_E, best_net = E, list(net)
            if verbose:
                print(f"  iter {it:>7d}  best_E={best_E}")
            if best_E == 0:
                break
    return best_net, best_E


# --------------------------------------------------------------------------
# Cross-entropy method
# --------------------------------------------------------------------------


def cross_entropy_method(n: int, target: int,
                         n_samples: int = 200,
                         n_elite: int = 30,
                         max_iters: int = 300,
                         smoothing: float = 0.7,
                         seed_with_greedy: bool = True,
                         rng_seed: int | None = None,
                         verbose: bool = False) -> tuple[list[tuple[int, int]], int]:
    if rng_seed is not None:
        random.seed(rng_seed)
    pairs = _pairs(n)
    n_pairs = len(pairs)
    pair_idx = {p: i for i, p in enumerate(pairs)}
    energy, _ = _energy_fn(n)

    # initial distribution per position
    if seed_with_greedy:
        seed_net, _ = greedy(n, verbose=False)
        seed_net = seed_net[:target] if len(seed_net) >= target else \
                   seed_net + [random.choice(pairs)
                               for _ in range(target - len(seed_net))]
        probs: list[list[float]] = []
        for k in range(target):
            row = [1.0] * n_pairs
            row[pair_idx[seed_net[k]]] = 3.0  # bias initial sample toward greedy
            s = sum(row)
            probs.append([r / s for r in row])
    else:
        probs = [[1.0 / n_pairs] * n_pairs for _ in range(target)]

    best_E = float("inf")
    best_net: list[tuple[int, int]] | None = None

    for it in range(max_iters):
        samples: list[tuple[int, list[tuple[int, int]]]] = []
        for _ in range(n_samples):
            net = [pairs[random.choices(range(n_pairs), weights=probs[k])[0]]
                   for k in range(target)]
            e = energy(net)
            samples.append((e, net))
        samples.sort(key=lambda x: x[0])
        if samples[0][0] < best_E:
            best_E = samples[0][0]
            best_net = list(samples[0][1])
            if verbose:
                print(f"  iter {it:>4d}  best_E={best_E}  "
                      f"elite_avg={sum(s[0] for s in samples[:n_elite]) / n_elite:.2f}")
            if best_E == 0:
                break
        elite = [net for _, net in samples[:n_elite]]
        for k in range(target):
            counts = [0.0] * n_pairs
            for net in elite:
                counts[pair_idx[net[k]]] += 1
            tot = sum(counts)
            if tot == 0:
                continue
            new_probs = [c / tot for c in counts]
            probs[k] = [smoothing * new + (1 - smoothing) * old
                        for new, old in zip(new_probs, probs[k])]
            # tiny floor to keep exploration alive
            for i in range(n_pairs):
                if probs[k][i] < 1e-4:
                    probs[k][i] = 1e-4
            s = sum(probs[k])
            probs[k] = [p / s for p in probs[k]]
    return (best_net or []), int(best_E)
