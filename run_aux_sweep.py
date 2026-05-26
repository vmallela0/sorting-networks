"""Sweep the auxiliary (within-set composition) energy weight on the
n=13 -> 44 SOTA push and compare against the Round-3 control (aux_lambda=0).

For each lambda we run several restarts and a systematic single-drop pass,
reporting the best primary energy reached (E=0 would beat SOTA) and how often
we hit the E=1 wall.
"""
from __future__ import annotations
import sys
import time

from greedy import verify
from sota_seeds import ALL_SEEDS
from sota_push import sa_push


def run(n: int, sota: int, lambdas, restarts: int, iters: int):
    seed = list(ALL_SEEDS[(n, sota)])
    assert verify(n, seed)
    target = sota - 1
    print(f"### n={n}  {sota}->{target}   restarts={restarts}  iters={iters}")
    print(f"### each restart starts from the SOTA seed (sa_push drops 1 comparator)\n")
    results = {}
    for lam in lambdas:
        best_E = 10**9
        best_net = None
        es = []
        t0 = time.time()
        for r in range(restarts):
            net, E, st = sa_push(n, target, list(seed),
                                 max_iters=iters,
                                 rng_seed=20_000 + r * 911,
                                 verbose=False,
                                 T0=3.5 + 0.1 * r,
                                 T_min=4e-4,
                                 aux_lambda=lam,
                                 aux_mode="phi")
            es.append(E)
            if E < best_E:
                best_E = E
                best_net = net
            print(f"  lam={lam:<5}  restart {r}: E={E}  ({st['elapsed']:.1f}s)")
            if E == 0:
                break
        elapsed = time.time() - t0
        hit1 = sum(1 for e in es if e <= 1)
        results[lam] = (best_E, es, elapsed)
        ok = (best_E == 0 and verify(n, best_net))
        print(f"  => lam={lam:<5}  best_E={best_E}  per-restart={es}  "
              f"<=1: {hit1}/{len(es)}  total={elapsed:.1f}s"
              f"{'   *** SOTA BEATEN ***' if ok else ''}\n")
    print("### summary (best primary E per lambda; 0 would beat SOTA):")
    for lam, (be, es, el) in results.items():
        print(f"   lambda={lam:<6}  best_E={be}   restarts={es}")
    return results


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 13
    sota = int(sys.argv[2]) if len(sys.argv) > 2 else 45
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 600_000
    restarts = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    lambdas = [0.0, 0.05, 0.15, 0.4]
    run(n, sota, lambdas, restarts, iters)
