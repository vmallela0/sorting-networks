"""Benchmark SA / GA / tabu / CEM on a few (n, target) pairs."""

from __future__ import annotations
import time

from greedy import verify
from sa import multi_restart_sa
from solvers import (
    cross_entropy_method,
    genetic_algorithm,
    tabu_search,
)


def run(name, fn, n, target, time_budget):
    t0 = time.time()
    try:
        net, E = fn()
    except Exception as e:
        return name, None, None, str(e), time.time() - t0
    ok = verify(n, net) if E == 0 else False
    return name, E, ok, None, time.time() - t0


def bench(n: int, target: int, label: str) -> None:
    print(f"\n== {label}: n={n}, target_size={target} ==")
    print(f"{'method':<12} {'E':>3}  {'verified':>9}  {'sec':>6}")

    results = []
    results.append(run("SA", lambda: (multi_restart_sa(
        n, target, restarts=3, max_iters=200_000, verbose=False)[:2]),
                       n, target, 60))
    results.append(run("GA", lambda: genetic_algorithm(
        n, target, pop_size=80, generations=2000, rng_seed=42), n, target, 60))
    results.append(run("tabu", lambda: tabu_search(
        n, target, max_iters=20_000, rng_seed=42), n, target, 60))
    results.append(run("CEM", lambda: cross_entropy_method(
        n, target, n_samples=200, n_elite=30, max_iters=200, rng_seed=42),
                       n, target, 60))

    for name, E, ok, err, dt in results:
        if err:
            print(f"{name:<12} ERROR: {err}")
        else:
            print(f"{name:<12} {E:>3}  {str(ok):>9}  {dt:>6.1f}")


if __name__ == "__main__":
    # Easy: n=8 target=19 (greedy already does it). All should find it.
    bench(8, 19, "easy")
    # Below optimum: n=8 target=18. All should get stuck at E>=1.
    bench(8, 18, "infeasible")
    # The hard one: n=9 target=25. Codish et al's SAT-proved optimum.
    bench(9, 25, "hard")
    # n=10 target=29
    bench(10, 29, "v.hard")
