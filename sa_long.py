"""Longer SA runs with more aggressive restart + cooling for hard targets."""

from sa import multi_restart_sa
from greedy import verify

if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 29
    restarts = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 600_000

    print(f"long SA: n={n}, target={target}, restarts={restarts}, iters/restart={iters}")
    net, E, stats = multi_restart_sa(n, target, restarts=restarts,
                                     max_iters=iters, verbose=True,
                                     T0=3.5, T_min=5e-4,
                                     restart_after=50_000)
    print(f"\nbest E = {E}")
    if E == 0:
        ok = verify(n, net)
        print(f"verified: {ok}")
        print(f"network ({len(net)}): {net}")
    print("per-restart Es:", [s.get("E") for s in stats])
