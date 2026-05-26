"""Parallel SOTA-size sweep across n=13..17 using all CPU cores.

Goal: find ANY sorting network beating best-known size for some n in 13..17,
i.e. a verified sorter of size best_known-1. This is the only n-range we can
both *represent* (2^n-bit reachable-set mask) and *verify exactly* (full 0/1
principle), so it's where a real SOTA beat is even checkable.

Strategy: for each target (n, best_known), drop each single comparator from the
published SOTA seed and run SA toward size-1 from that start, across several
RNG seeds. Jobs are fanned out over a process pool; per-n mask tables are
cached once per worker. The instant any job returns a verified E=0 network we
record it and stop submitting (a genuine SOTA improvement).

Honest expectation: these networks are heavily polished by SorterHunter; the
likely outcome is the E=1 wall everywhere. The value is (a) covering n=15,16,17
which Round 3 never tried, and (b) doing it at 18x throughput.
"""
from __future__ import annotations
import multiprocessing as mp
import sys
import time

from greedy import precompute_A_masks, verify
from sota_seeds import ALL_SEEDS
from sota_push import sa_push

# (n, best_known_size, iters_per_job) -- iters tuned down for larger n because
# each mask op costs ~2^n; keeps per-job wall time roughly balanced.
TARGETS = [
    (13, 45, 500_000),
    (14, 51, 400_000),
    (15, 56, 300_000),
    (16, 60, 220_000),
    (17, 71, 150_000),
]

_MASKS: dict[int, dict] = {}


def get_masks(n: int) -> dict:
    m = _MASKS.get(n)
    if m is None:
        m = precompute_A_masks(n)
        _MASKS[n] = m
    return m


def worker(job):
    n, sota, k, rng_seed, iters = job
    seed = list(ALL_SEEDS[(n, sota)])
    target = sota - 1
    minus = seed[:k] + seed[k + 1:]
    A = get_masks(n)
    t0 = time.time()
    net, E, st = sa_push(n, target, minus,
                         max_iters=iters,
                         rng_seed=rng_seed,
                         verbose=False,
                         T0=3.6, T_min=4e-4,
                         restart_after=45_000,
                         subnet_prob=0.12,
                         A_masks=A)
    dt = time.time() - t0
    ok = (E == 0 and verify(n, net))
    return (n, sota, k, rng_seed, E, dt, net if ok else None)


def build_jobs(seeds_per_drop: int = 2):
    """Interleave jobs across targets so every n gets early coverage."""
    per_target = []
    for (n, sota, iters) in TARGETS:
        jl = []
        for s in range(seeds_per_drop):
            for k in range(sota):  # drop each comparator
                jl.append((n, sota, k, 30_000 + s * 7919 + k, iters))
        per_target.append(jl)
    # round-robin interleave
    jobs = []
    i = 0
    while any(i < len(jl) for jl in per_target):
        for jl in per_target:
            if i < len(jl):
                jobs.append(jl[i])
        i += 1
    return jobs


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, mp.cpu_count() - 1)
    deadline = float(sys.argv[2]) if len(sys.argv) > 2 else 1500.0
    jobs = build_jobs(seeds_per_drop=2)
    print(f"=== parallel SOTA-size sweep n=13..17 ===", flush=True)
    print(f"procs={procs}  deadline={deadline}s  total_jobs={len(jobs)}", flush=True)
    for (n, sota, iters) in TARGETS:
        print(f"  target n={n}: {sota} -> {sota-1}  ({iters} iters/job)", flush=True)
    print(flush=True)

    best_per_n: dict[int, int] = {}
    done = 0
    t_start = time.time()
    winners = []
    with mp.Pool(procs) as pool:
        it = pool.imap_unordered(worker, jobs)
        for res in it:
            n, sota, k, rng_seed, E, dt, net = res
            done += 1
            prev = best_per_n.get(n, 10**9)
            if E < prev:
                best_per_n[n] = E
                print(f"[{time.time()-t_start:6.0f}s] n={n} {sota}->{sota-1}  "
                      f"NEW BEST E={E}  (drop k={k}, {dt:.0f}s/job, {done}/{len(jobs)} done)",
                      flush=True)
            if net is not None:
                winners.append((n, sota, net))
                print(f"\n*** SOTA BEATEN: n={n} size {sota-1} FOUND (was {sota}) ***", flush=True)
                print(f"network: {net}", flush=True)
                break
            if time.time() - t_start > deadline:
                print(f"[{time.time()-t_start:6.0f}s] deadline reached after {done} jobs", flush=True)
                break
        pool.terminate()

    print("\n=== summary: best primary energy reached per n (0 = SOTA beaten) ===", flush=True)
    for (n, sota, _) in TARGETS:
        be = best_per_n.get(n, None)
        tag = "  *** BEATEN ***" if be == 0 else ""
        print(f"  n={n:2d}  {sota}->{sota-1}:  best_E={be}{tag}", flush=True)
    if not winners:
        print("\nNo SOTA improvement found (expected). Closest = min best_E above.", flush=True)


if __name__ == "__main__":
    main()
