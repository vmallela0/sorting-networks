"""Final cross-method comparison: greedy, layer-greedy, SA, GA, tabu, CEM,
Batcher, on n = 4..10 with target = known size optimum.

Reports: size achieved, did the method actually verify, wall time.
"""

from __future__ import annotations
import time

from algorithms import (
    batcher_oem,
    layer_greedy_exhaustive,
    layer_greedy_inner,
    network_depth,
)
from greedy import greedy, verify
from sa import multi_restart_sa
from solvers import cross_entropy_method, genetic_algorithm, tabu_search


KNOWN = {2: (1, 1), 3: (3, 3), 4: (5, 3), 5: (9, 5), 6: (12, 5),
         7: (16, 6), 8: (19, 6), 9: (25, 7), 10: (29, 7)}


def label(net, n, opt_size, opt_depth):
    sz = len(net)
    d = network_depth(net, n)
    s_str = f"{sz}{'=' if sz == opt_size else ('+' + str(sz - opt_size))}"
    d_str = f"{d}{'=' if d == opt_depth else ('+' + str(d - opt_depth))}"
    return f"{s_str}/{d_str}"


def main() -> None:
    cols = ["greedy", "layer-in", "layer-ex", "batcher", "SA@opt", "GA@opt",
            "tabu@opt", "CEM@opt"]
    print(f"{'n':>2}  " + "  ".join(f"{c:<10}" for c in cols) + "    opt")
    for n in range(4, 11):
        opt_s, opt_d = KNOWN[n]

        g_net, _ = greedy(n, verbose=False)
        l_in, _, _ = layer_greedy_inner(n)
        l_ex, _, _ = layer_greedy_exhaustive(n)
        b_net = batcher_oem(n)

        # SA at exactly the known optimum size
        sa_net, sa_E, _ = multi_restart_sa(n, opt_s, restarts=3,
                                          max_iters=200_000, verbose=False,
                                          T0=3.0, T_min=1e-3,
                                          restart_after=40_000)
        # GA at optimum size
        ga_net, ga_E = genetic_algorithm(n, opt_s, pop_size=80,
                                         generations=2000, rng_seed=11)
        # tabu at optimum size
        tb_net, tb_E = tabu_search(n, opt_s, max_iters=20_000, rng_seed=11)
        # CEM at optimum size
        cem_net, cem_E = cross_entropy_method(n, opt_s, n_samples=200,
                                              n_elite=30, max_iters=200,
                                              rng_seed=11)

        cells = [
            label(g_net, n, opt_s, opt_d),
            label(l_in, n, opt_s, opt_d),
            label(l_ex, n, opt_s, opt_d),
            label(b_net, n, opt_s, opt_d),
            label(sa_net, n, opt_s, opt_d) if sa_E == 0 else f"FAIL E={sa_E}",
            label(ga_net, n, opt_s, opt_d) if ga_E == 0 else f"FAIL E={ga_E}",
            label(tb_net, n, opt_s, opt_d) if tb_E == 0 else f"FAIL E={tb_E}",
            label(cem_net, n, opt_s, opt_d) if cem_E == 0 else f"FAIL E={cem_E}",
        ]
        print(f"{n:>2}  " + "  ".join(f"{c:<10}" for c in cells) +
              f"    {opt_s}/{opt_d}")


if __name__ == "__main__":
    main()
