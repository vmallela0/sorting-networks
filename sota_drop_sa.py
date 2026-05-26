"""Systematic SOTA-push: try dropping each single comparator from the SOTA
network and run SA from that 44-comparator starting point. If ANY drop
leads to E=0, we've beaten SOTA.

This is more principled than random drops: it covers all 45 starting points.
"""

from __future__ import annotations
import random
import sys
import time

from greedy import verify
from sota_push import sa_push
from sota_seeds import ALL_SEEDS


def systematic_drop_push(n: int, sota_size: int,
                         iters_per_drop: int = 500_000,
                         drop_order: str = "uniform",
                         T0: float = 3.5,
                         T_min: float = 5e-4,
                         restart_after: int = 40_000,
                         max_total_time: float = 600.0,
                         aux_lambda: float = 0.0) -> tuple[list, int]:
    target = sota_size - 1
    seed = list(ALL_SEEDS[(n, sota_size)])
    assert verify(n, seed)
    drops = list(range(len(seed)))
    if drop_order == "random":
        random.shuffle(drops)
    print(f"=== systematic n={n} push {sota_size} -> {target}, "
          f"{len(drops)} drop positions × {iters_per_drop} iters each ===")
    best_E = float("inf")
    best_net = None
    t_start = time.time()
    for idx, k in enumerate(drops):
        if time.time() - t_start > max_total_time:
            print(f"  time budget exhausted after {idx} drops")
            break
        seed_minus_k = seed[:k] + seed[k+1:]
        assert len(seed_minus_k) == target
        net, E, st = sa_push(n, target, seed_minus_k,
                             max_iters=iters_per_drop,
                             rng_seed=999 + idx,
                             verbose=False,
                             T0=T0, T_min=T_min,
                             restart_after=restart_after,
                             aux_lambda=aux_lambda)
        elapsed_total = time.time() - t_start
        marker = "  ***" if E == 0 else ""
        print(f"  drop k={k:2d} (was {seed[k]})  E={E}  t_drop={st['elapsed']:.1f}s  "
              f"t_total={elapsed_total:.1f}s{marker}")
        if E < best_E:
            best_E = E
            best_net = net
        if E == 0:
            print(f"  *** SOTA BEATEN: n={n} target={target} found ***")
            return best_net, 0
    return best_net, best_E


if __name__ == "__main__":
    n = int(sys.argv[1])
    sota = int(sys.argv[2])
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 500_000
    max_time = float(sys.argv[4]) if len(sys.argv) > 4 else 1200.0
    aux_lambda = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    net, E = systematic_drop_push(n, sota, iters_per_drop=iters,
                                  max_total_time=max_time,
                                  aux_lambda=aux_lambda)
    print(f"\nfinal best E = {E}")
    if E == 0:
        print(f"VERIFIED: {verify(n, net)}")
        print(f"network: {net}")
