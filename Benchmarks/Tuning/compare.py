#!/usr/bin/env python3
"""The summaries of the tuning data of `Benchmarks/Tuning/machines/` (`Benchmarks/Tuning/README.md`).

  python3 -I Benchmarks/Tuning/compare.py summary DIR     # one machine: markdown on stdout (collect.sh writes summary.md)
  python3 -I Benchmarks/Tuning/compare.py machines [ROOT] # every machine: the tuned breakpoints side by side
  python3 -I Benchmarks/Tuning/compare.py rules RAW       # the breakpoint rules on the raw measurements of a tuner run

`summary` reads `DIR/table-default.txt` (`generic`, `compiled`, `auto` with the default tables), `DIR/table-tuned.txt`
(`auto` with the tuned tables) and `DIR/table-openblas.txt` when it exists: lines `op layout prec n impl ns` of
`Benchmarks/Kernel/Host/TableBench.lean` and `TableOpenBLAS.c`. For every row the **best** is the faster of `generic`
and `compiled`, what a perfect table would choose; the **loss** of a table is `auto / best`. Standard library only.
"""
import math
import os
import sys
from collections import defaultdict

VEC = ["sum", "dot", "axpy", "axpySelf", "scal", "mul"]
MAT2 = ["gemv", "gemvNew", "ger"]
MAT3 = ["gemm", "gemmNew"]
OPS = VEC + MAT2 + MAT3
LAYOUTS = ["contig", "strided", "colmajor"]
LOSS = 1.10  # a row whose table is more than 10% slower than the best is listed


def read(path, rename=None):
    data = {}
    if not os.path.exists(path):
        return data
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 6 or p[0] not in OPS or p[5] == "-":
                continue
            try:
                n, t = int(p[3]), float(p[5])
            except ValueError:
                continue
            impl = rename.get(p[4], p[4]) if rename else p[4]
            data[(p[0], p[1], p[2], n, impl)] = t
    return data


def fmt(t):
    if t is None:
        return "-"
    for unit, scale in (("ns", 1.0), ("us", 1e3), ("ms", 1e6), ("s", 1e9)):
        if t < 1000 * scale or unit == "s":
            x = t / scale
            return f"{x:.2f} {unit}" if x < 10 else f"{x:.1f} {unit}" if x < 100 else f"{x:.0f} {unit}"


def ratio(r):
    return "-" if r is None else f"{r:.2f}"


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def work(op, n):
    return n if op in VEC else n * n if op in MAT2 else n ** 3


def summary(d):
    data = {}
    data.update(read(os.path.join(d, "table-default.txt")))
    data.update(read(os.path.join(d, "table-tuned.txt"), {"auto": "tuned"}))
    data.update(read(os.path.join(d, "table-openblas.txt")))
    rows = sorted({k[:4] for k in data}, key=lambda k: (k[2], LAYOUTS.index(k[1]), OPS.index(k[0]), k[3]))
    get = lambda k, impl: data.get(k + (impl,))
    out = []
    w = out.append

    # the choice of each table: the implementation whose time `auto` is closer to (in ratio); a choice is wrong
    # when that implementation is more than LOSS slower than the other. The rest of `auto / chosen` is the cost
    # of the dispatch itself (the look-up of the table and the class of the layouts), which no table removes.
    def judge(k, impl):
        g, c, a = get(k, "generic"), get(k, "compiled"), get(k, impl)
        if g is None or c is None or a is None:
            return None
        chosen = "compiled" if abs(math.log(a / c)) < abs(math.log(a / g)) else "generic"
        ct = c if chosen == "compiled" else g
        return chosen, ct / min(g, c), a / ct, a / min(g, c)

    w("## The tables against the best of the two implementations\n")
    w("For every row, `best` is the faster of `generic` and `compiled`. A table's **choice** is the implementation")
    w("whose time its `auto` is closer to; the choice is **wrong** when it is more than "
      f"{int(round((LOSS - 1) * 100))}% slower than the other one")
    w("(what a better table fixes). **Choice loss** is `chosen / best`, **dispatch** is `auto / chosen` (the cost")
    w("of the dispatch itself, which no table removes), **total** is `auto / best`. Geometric means.\n")
    w("| precision | layout | rows | default: wrong | default: choice loss | default: dispatch | default: total | "
      "tuned: wrong | tuned: choice loss | tuned: dispatch | tuned: total |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    groups = defaultdict(lambda: {"auto": [], "tuned": []})
    for k in rows:
        for impl in ("auto", "tuned"):
            j = judge(k, impl)
            if j:
                groups[(k[2], k[1])][impl].append(j)
                groups[("all", "all")][impl].append(j)
    for (p, l), v in sorted(groups.items(), key=lambda kv: (kv[0][0] == "all", kv[0])):
        cells = []
        for impl in ("auto", "tuned"):
            js = v[impl]
            if not js:
                cells += ["-"] * 4
                continue
            cells += [str(sum(j[1] > LOSS for j in js)), ratio(gmean([j[1] for j in js])),
                      ratio(gmean([j[2] for j in js])), ratio(gmean([j[3] for j in js]))]
        w(f"| {p} | {l} | {max(len(v['auto']), len(v['tuned']))} | " + " | ".join(cells) + " |")
    w("")

    w(f"### Wrong choices (the chosen implementation more than {int(round((LOSS - 1) * 100))}% slower than the other)\n")
    w("`work` is the unit of the tuning tables: `n` for vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for")
    w("`gemm`, `gemmNew`.\n")
    w("| op | layout | prec | n | work | generic | compiled | default | tuned | default chose | tuned chose |")
    w("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    for k in rows:
        jd, jt = judge(k, "auto"), judge(k, "tuned")
        if (jd and jd[1] > LOSS) or (jt and jt[1] > LOSS):
            mark = lambda j: "-" if not j else (f"**{j[0]}** ({j[1]:.2f}x)" if j[1] > LOSS else j[0])
            w(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {work(k[0], k[3])} | {fmt(get(k, 'generic'))} | "
              f"{fmt(get(k, 'compiled'))} | {fmt(get(k, 'auto'))} | {fmt(get(k, 'tuned'))} | {mark(jd)} | {mark(jt)} |")
    w("")

    # OpenBLAS
    if any(k[4] == "openblas" for k in data):
        w("## Against OpenBLAS (one thread)\n")
        w("`ours` is the tuned `auto` (the default `auto` where there is no tuned row); `ours / blas` above 1 means")
        w("OpenBLAS is faster. The largest two sizes of every operation, and `gemm` at every size.\n")
        w("| op | layout | prec | n | ours | openblas | ours / blas |")
        w("|---|---|---|---:|---:|---:|---:|")
        sizes = defaultdict(list)
        for k in rows:
            sizes[(k[0], k[1], k[2])].append(k[3])
        for k in rows:
            b = get(k, "openblas")
            ours = get(k, "tuned") or get(k, "auto")
            if b is None or ours is None:
                continue
            ns = sorted(sizes[k[:3]])
            if k[0] not in MAT3 and k[3] not in ns[-2:]:
                continue
            w(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {fmt(ours)} | {fmt(b)} | {ratio(ours / b)} |")
        w("")

    # kernel problems: what no table fixes
    w("## Kernel problems (what no table fixes)\n")
    w("Found automatically; `Benchmarks/Tuning/README.md` says what each kind means for the kernels. `ours` is the")
    w("faster of `generic` and `compiled`.\n")
    big = lambda k: k[3] >= (10000 if k[0] in VEC else 288 if k[0] in MAT2 else 64)
    w("### Far from OpenBLAS (ours more than 1.5 times its time)\n")
    w("For the vector operations of `colmajor` OpenBLAS runs the contiguous vector (to BLAS the shape `(n/4, 4)`")
    w("read column-major is the same entries in another order): the gap is what reading the layout costs.\n")
    w("| op | layout | prec | n | ours | openblas | ours / blas |")
    w("|---|---|---|---:|---:|---:|---:|")
    for k in rows:
        g, c, b = get(k, "generic"), get(k, "compiled"), get(k, "openblas")
        if g is None or c is None or b is None or not big(k):
            continue
        o = min(g, c)
        if o / b > 1.5:
            note = " (BLAS: contiguous)" if k[1] == "colmajor" and k[0] in VEC else ""
            w(f"| {k[0]} | {k[1]}{note} | {k[2]} | {k[3]} | {fmt(o)} | {fmt(b)} | {o / b:.2f} |")
    w("")
    w("### Matrix products: GFLOP/s by size (a drop at the large sizes: no blocking for the caches)\n")
    w("`2 n^3 / time`; `gemm` with `beta`, `gemmNew` fresh. ours = the faster of the two implementations.\n")
    ns3 = sorted({k[3] for k in rows if k[0] in MAT3})
    w("| op | layout | prec | " + " | ".join(f"n={n}" for n in ns3) + " |")
    w("|---|---|---|" + "---:|" * len(ns3))
    for op in MAT3:
        for lay in LAYOUTS:
            for prec in ("f32", "f64"):
                cells, cellsb, any_ = [], [], False
                for n in ns3:
                    k = (op, lay, prec, n)
                    g, c, b = get(k, "generic"), get(k, "compiled"), get(k, "openblas")
                    o = min(x for x in (g, c) if x is not None) if (g or c) else None
                    cells.append(f"{2 * n ** 3 / o:.1f}" if o else "-")
                    cellsb.append(f"{2 * n ** 3 / b:.1f}" if b else "-")
                    any_ = any_ or o is not None
                if any_:
                    w(f"| {op} | {lay} | {prec} | " + " | ".join(cells) + " |")
                    if any(x != "-" for x in cellsb):
                        w(f"| {op} (openblas) | {lay} | {prec} | " + " | ".join(cellsb) + " |")
    w("")
    w("### The compiled kernel slower than the generic loop at a large size\n")
    w("A kernel that loses to NumLean's own loops where the work is large: a problem of the kernel or of its")
    w("launch (a gather, a walk by strides), not of a threshold.\n")
    w("| op | layout | prec | n | generic | compiled | compiled / generic |")
    w("|---|---|---|---:|---:|---:|---:|")
    for k in rows:
        g, c = get(k, "generic"), get(k, "compiled")
        if g and c and big(k) and c / g > 1.10:
            w(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {fmt(g)} | {fmt(c)} | {c / g:.2f} |")
    w("")
    w("### Dispatch overhead at a large size\n")
    w("`auto` more than 25% slower than the implementation it chose where the call is large: the cost of the")
    w("dispatch (the class of the layouts, the look-up) should vanish there. `auto` is measured in another pass")
    w("than `generic` and `compiled`, so differences up to the run-to-run noise of the machine (10-20% on a laptop)")
    w("are not findings. Tuned table where measured.\n")
    w("| op | layout | prec | n | chosen | auto | auto / chosen |")
    w("|---|---|---|---:|---|---:|---:|")
    for k in rows:
        j = judge(k, "tuned") or judge(k, "auto")
        a = get(k, "tuned") or get(k, "auto")
        if j and big(k) and j[2] > 1.25:
            w(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {j[0]} | {fmt(a)} | {j[2]:.2f} |")
    w("")

    # the full table
    w("## Every row\n")
    w("| op | layout | prec | n | generic | compiled | auto (default) | auto (tuned) | openblas |")
    w("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for k in rows:
        w("| " + " | ".join([k[0], k[1], k[2], str(k[3])] +
                            [fmt(get(k, x)) for x in ("generic", "compiled", "auto", "tuned", "openblas")]) + " |")
    return "\n".join(out) + "\n"


def machines(root):
    tabs = {}
    for m in sorted(os.listdir(root)):
        f = os.path.join(root, m, "tuning-v1.txt")
        if not os.path.exists(f):
            continue
        t = {}
        for line in open(f):
            p = line.split()
            if len(p) >= 3 and p[0] in ("f32", "f64", "c32", "c64"):
                t[tuple(p[:3])] = " ".join(p[3:]) or "never"
        tabs[m] = t
    keys = []
    for t in tabs.values():
        for k in t:
            if k not in keys:
                keys.append(k)
    names = list(tabs)
    out = ["The breakpoints of the tuned tables (`work:1`: the compiled kernel from that work on; `never`: always the",
           "generic loop; `-`: not in the file, the default).\n",
           "| scalar | op | class | " + " | ".join(names) + " |",
           "|---|---|---|" + "---:|" * len(names)]
    for k in keys:
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(tabs[m].get(k, "-") for m in names) + " |")
    return "\n".join(out) + "\n"


def rule_every_larger(ms):
    """The rule of the tuner before 2026-11-22: the smallest work from which compiled wins at every larger work."""
    b = None
    for w, g, c in sorted(ms, reverse=True):
        if c < g:
            b = w
        else:
            break
    return b


def loss(ms, b):
    return sum(math.log((c if b is not None and w >= b else g) / min(g, c)) for w, g, c in ms)


def rule_least_loss(ms):
    """The rule of `Tools/Tune/Host.lean` (`breaks`): the breakpoint of least summed log-loss; ties to the larger."""
    best, bl = None, loss(ms, None)
    for w, _, _ in sorted(ms, reverse=True):
        l = loss(ms, w)
        if l < bl - 1e-3:
            best, bl = w, l
    return best


def rules(raw):
    groups = defaultdict(list)
    for line in open(raw):
        p = line.split()
        if len(p) != 6 or line.startswith("#"):
            continue
        groups[tuple(p[:3])].append((int(p[3]), float(p[4]), float(p[5])))
    out = ["The breakpoints of two rules on the same measurements (`never`: always the generic loop). **Loss** is the",
           "mean over the measured sizes of `log(chosen / best)` as a percentage (0: the rule chose the faster one at",
           "every size).\n",
           "| scalar | op | class | every larger (old) | loss | least loss (new) | loss |",
           "|---|---|---|---:|---:|---:|---:|"]
    tot = [0.0, 0.0, 0]
    for k, ms in groups.items():
        a, b = rule_every_larger(ms), rule_least_loss(ms)
        la, lb = loss(ms, a) / len(ms), loss(ms, b) / len(ms)
        tot[0] += la; tot[1] += lb; tot[2] += 1
        mark = lambda x: "never" if x is None else str(x)
        out.append(f"| {k[0]} | {k[1]} | {k[2]} | {mark(a)} | {100 * la:.1f}% | {mark(b)} | {100 * lb:.1f}% |")
    if tot[2]:
        out.append(f"| all | | | | {100 * tot[0] / tot[2]:.2f}% | | {100 * tot[1] / tot[2]:.2f}% |")
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) >= 2 and argv[0] == "summary":
        sys.stdout.write(summary(argv[1]))
    elif len(argv) >= 2 and argv[0] == "rules":
        sys.stdout.write(rules(argv[1]))
    elif argv and argv[0] == "machines":
        root = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "machines")
        sys.stdout.write(machines(root))
    else:
        sys.stderr.write(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
