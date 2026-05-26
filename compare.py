"""Run every variant on n = 2..10 and report size / depth vs. known optima."""

from __future__ import annotations
import time

from greedy import greedy, verify
from algorithms import (
    beam_search,
    batcher_oem,
    layer_greedy_exhaustive,
    layer_greedy_inner,
    lookahead_greedy,
    network_depth,
    polish,
)


# Known size / depth optima.
KNOWN = {
    2: (1, 1),
    3: (3, 3),
    4: (5, 3),
    5: (9, 5),
    6: (12, 5),
    7: (16, 6),
    8: (19, 6),
    9: (25, 7),
    10: (29, 7),
    12: (39, 8),  # for reference, not run
}


def fmt(size: int, depth: int, opt_size: int, opt_depth: int) -> str:
    s = f"{size:>2}" + ("=" if size == opt_size else f"{size - opt_size:+d}")
    d = f"{depth:>1}" + ("=" if depth == opt_depth else f"{depth - opt_depth:+d}")
    return f"{s}/{d}"


def run(name: str, fn, n: int, opt_size: int, opt_depth: int):
    t0 = time.time()
    result = fn()
    dt = time.time() - t0
    if isinstance(result, tuple) and len(result) == 3:
        net, _layers, _S = result
    else:
        net, _S = result
    assert verify(n, net), f"{name} failed to sort for n={n}"
    d = network_depth(net, n)
    return net, d, dt


def main() -> None:
    print(f"{'n':>2}  " +
          "  ".join(f"{c:<10}" for c in
                    ["greedy", "look-2", "look-3", "beam-100", "beam-500",
                     "layer-in", "layer-ex", "batcher", "polished"]) +
          "    opt")
    for n in range(2, 11):
        opt_s, opt_d = KNOWN[n]

        seq_net, _ = greedy(n, verbose=False)
        seq_d = network_depth(seq_net, n)

        la2_net, la2_d, _ = run("la2", lambda: lookahead_greedy(n, plies=2), n, opt_s, opt_d)
        la3_net = None
        la3_d = 0
        # 3-ply gets expensive for n>=9, skip there
        if n <= 8:
            la3_net, la3_d, _ = run("la3", lambda: lookahead_greedy(n, plies=3), n, opt_s, opt_d)

        beam100_net, beam100_d, _ = run("beam100",
                                        lambda: beam_search(n, beam_width=100), n, opt_s, opt_d)
        beam500_net, beam500_d, _ = None, 0, 0
        if n <= 10:
            beam500_net, beam500_d, _ = run("beam500",
                                            lambda: beam_search(n, beam_width=500),
                                            n, opt_s, opt_d)

        lyin_net, lyin_d, _ = run("layer-in", lambda: layer_greedy_inner(n), n, opt_s, opt_d)
        lyex_net, lyex_d, _ = run("layer-ex", lambda: layer_greedy_exhaustive(n), n, opt_s, opt_d)
        batch_net = batcher_oem(n)
        assert verify(n, batch_net)
        batch_d = network_depth(batch_net, n)

        # polish the best size we have so far
        candidates = [seq_net, la2_net, beam100_net, lyin_net, lyex_net, batch_net]
        if la3_net is not None:
            candidates.append(la3_net)
        if beam500_net is not None:
            candidates.append(beam500_net)
        best = min(candidates, key=len)
        polished = polish(list(best), n)
        polished_d = network_depth(polished, n)

        cells = [
            fmt(len(seq_net), seq_d, opt_s, opt_d),
            fmt(len(la2_net), la2_d, opt_s, opt_d),
            fmt(len(la3_net), la3_d, opt_s, opt_d) if la3_net is not None else "skip",
            fmt(len(beam100_net), beam100_d, opt_s, opt_d),
            fmt(len(beam500_net), beam500_d, opt_s, opt_d) if beam500_net is not None else "skip",
            fmt(len(lyin_net), lyin_d, opt_s, opt_d),
            fmt(len(lyex_net), lyex_d, opt_s, opt_d),
            fmt(len(batch_net), batch_d, opt_s, opt_d),
            fmt(len(polished), polished_d, opt_s, opt_d),
        ]
        print(f"{n:>2}  " + "  ".join(f"{c:<10}" for c in cells) +
              f"    {opt_s}/{opt_d}")


if __name__ == "__main__":
    main()
