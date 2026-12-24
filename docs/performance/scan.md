# Performance of the prefix sums and of the threaded sum and dot product

The scan `Tensor.scan` (`NumLean/Kernel/Scan.lean`) and the blocked `Tensor.sum`, `Tensor.dot` of the host
(`NumLean/Kernel/Ops/ReduceBlocks.lean`), `Float64`, measured by `Benchmarks/Kernel/Host/ScanBench.lean`. The design is
`docs/design/scan.md`.

**All numbers here are indicative**: they were taken on a machine of 20 threads (AMD Ryzen, 2026-12-19) whose load
average was between 11 and 38 from other jobs, more than half of the cores. The same binary varied by up to 3×
between two runs a minute apart. Ratios taken in one run (scan against copy, blocks against one group) are more
stable than the times.

## How to re-run

```
lake build hostScanBench
.lake/build/bin/hostScanBench test            # the checks of Scan.run and Counts.run (with the thread children)
.lake/build/bin/hostScanBench 3 24            # scan of 2^24 (excl, incl) against a copy; rows, columns; 2^10
.lake/build/bin/hostScanBench budget 5        # Tensor.sum, Tensor.dot at 2^10, 2^24 against one group
.lake/build/bin/hostScanBench sums 3 [LG]     # the blocked sum and dot against one group at 2^10 … 2^24
.lake/build/bin/hostScanBench parts [LG]      # the launches of the scan of one row, one by one
NUMLEAN_THREADS=1 taskset -c 7 .lake/build/bin/hostScanBench parts 22
```

## The scan

The budget: the exclusive scan of 2^24 entries at default threads within 2× of a copy of the same vector (the compiled
launch `Ops.copySlice` into a fresh output, as the scan writes a fresh output).

| block, form | scan excl / copy kernel, default threads, every run (load) |
|---|---|
| 16, fold of the `i % 16` entries | 1.67 (12), 3.12 (11.5), 2.04 (23), 4.72 (24), 2.76 (22), 4.31 (25), 4.76 (38) |
| 4, fold of the `i % 4` entries | 9.10 (23), 1.91 (24) |
| 4, four fixed steps (taken) | 2.20, inclusive 1.94 (22); 9.91 (32); 5.92 (38) |

So under this load the budget is met in some runs and not in others, for every form; the one run of the form taken at
a load comparable to the best runs of the others is 2.2× (exclusive) and 1.94× (inclusive). The budget is **not
shown to be met**; a run on an idle machine decides it. On one core
(`parts 22`, best of three, pinned): blocks of 16 283 to 376 ms for `scanRows`, the variable fold over blocks of 4
124 to 236 ms, four fixed steps 124 to 144 ms. The entry pass dominates (four steps per entry); the block sums and the
levels below are a quarter of the time.

## The sum and the dot product

The budget: at default threads faster than one group (`sumByChunksDense`, `dotByChunksDense`) at 2^24, not slower at
2^10. `budget 5` at load 11 to 14:

| threads | sum 2^24: Tensor.sum / one group | dot 2^24 | sum 2^10: sumByBlocksDense / one group |
|---|---|---|---|
| 1 | 44.9 / 19.0 ms (slower: one chain per block) | 58.1 / 32.5 ms | 352 / 284 ns |
| 1, four lanes | 23.3 / 18.2 ms (1.27× slower) | 35.2 / 32.1 ms (1.10× slower) | 352 / 333 ns |
| 3, four lanes | 8.1 / 18.6 ms | 14.8 / 35.6 ms | 390 / 413 ns |
| default, four lanes | 4.1 / 17.5 ms (4.30×) | 10.6 / 33.5 ms (3.15×) | 584 / 364 ns (noise: the same path) |
| 3 | 14.1 / 15.7 ms | 15.0 / 31.5 ms | 360 / 337 ns |
| default | 7.5 / 16.8 ms (2.24×) | 12.2 / 35.4 ms (2.90×) | 399 / 366 ns |

At 2^10 the host takes the old path (`Blocks.min = 2^18`); the difference is the size test plus noise. After that run the
size test was moved before the layout test (one comparison for a small call). The threshold: at 2^17 the blocked sum
was 0.63× one group, at 2^18 1.46× (`sums`, load 12). Below 3 threads the blocked sum is slower than one group: a block
was one dependent chain, one group is 16 lanes. The rows "four lanes" (load 14, after the review) cut a block into four
lanes of 1024 entries folded at once: one thread is then 1.27× (sum) and 1.10× (dot) slower than one group at 2^24,
not 2.4×. The thread count is a property of the process, the order must not depend on it, so the threshold is a size
and the cost at one thread stays.

## Same bits at every thread count

`Scan.run` compares the bits of the scans (a vector of 70001, the columns of 300×301, both kinds) and of `Tensor.sum`,
`Tensor.dot` (2^18, 2^18 + 12345, 2^20 + 1) in child processes at `NUMLEAN_THREADS = 1`, `3` and `8` (each child prints the count it ran at, at most the
allowed CPUs) with the default:
equal.
