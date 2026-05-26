"""Run greedy across n = 2..10 and report size + depth vs. known optima."""

from greedy import greedy, verify


def network_depth(network: list[tuple[int, int]], n: int) -> int:
    """Earliest-fit parallel layering: depth of wire w after k comparators
    is the max layer any comparator touching w has been placed in."""
    wire_depth = [0] * n
    total = 0
    for i, j in network:
        d = max(wire_depth[i], wire_depth[j]) + 1
        wire_depth[i] = wire_depth[j] = d
        total = max(total, d)
    return total


# Known optima (size, depth). Sources: Knuth TAOCP v3, Codish et al, Ehlers-Müller.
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
}


def main() -> None:
    print(f"{'n':>3}  {'size':>5} {'depth':>5}   {'opt-size':>8} {'opt-depth':>9}   verify")
    for n in range(2, 11):
        net, _ = greedy(n, verbose=False)
        ok = verify(n, net)
        d = network_depth(net, n)
        opt_s, opt_d = KNOWN[n]
        s_mark = "=" if len(net) == opt_s else f"+{len(net) - opt_s}"
        d_mark = "=" if d == opt_d else f"+{d - opt_d}"
        print(f"{n:>3}  {len(net):>5} {d:>5}   {opt_s:>8} {opt_d:>9}   "
              f"{ok}  size {s_mark}  depth {d_mark}")


if __name__ == "__main__":
    main()
