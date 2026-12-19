# Prefix sums: `Tensor.scan`, and the blocked sums

`Tensor.scan k L hL x` is the prefix sum of a tensor over the axes that a layout selects, inclusive or exclusive
(`k : Tensor.ScanKind`). This note says what it computes, in which order, why, and what is left open. The code is
`NumLean/Kernel/Scan.lean` (the API), `Kernel/ScanLemmas.lean` (the laws), `Kernel/Internal/Scan.lean` (the proofs).

## The axes: a layout

A tensor `x : Tensor R I` of shape `shape` is read as **batch axes × summed axes** through a bijective layout
`L : Layout (b.prod s) shape`: the entry `(β, i)` of the logical tensor is `x` at `L (β, i)`. The sum runs over the
summed index `i` in the row-major order of `s`, independently for every batch index `β`, and the result has the shape
(and the index type) of `x`:

```
out[L (β, i)] = ∑ j < i, x[L (β, j)]      (exclusive; ≤ for the inclusive scan)
```

One operation covers the prefix sums of the rows of a matrix (`L = Layout.id h(m, n)`, read as `b = h(m)`,
`s = h(n)`), of its columns (`L = Layout.swap h(n) h(m)`), of a vector (`b = h()`), and of any tensor over any
selection of its axes. Any permutation of the axes is a composite of the swap `Layout.swap`, the associators
`FinHTupleMap.assoc`, `assocInv` (`Index/FinHTuple/Permute.lean`, added after the review), the products of maps
`pair` and `comp`, and its bijectivity follows from those of the parts (`grind`, the `grind ←` lemmas of
`Index/Internal/LayoutInjective.lean` and `LayoutPermute.lean`). For example the middle axis `b` of `h(a, b, c)`:
`((id h(a)).pair (Layout.swap h(c) h(b))).comp (assoc h(a) h(c) h(b))`, bijective by `unfold; grind`.

## The order is the definition

Over the floats a prefix sum is not one number: every grouping of the additions gives other bits. A threaded scan
cannot add left to right, so the grouping is fixed by the sizes alone, and is part of the definition:

1. the summed index is cut into **blocks of `B = 4`** entries (the last one shorter);
2. the **block sums** `P[β, c]` are the left folds `((0 + x₀) + x₁) + … + x₃` of the entries of the block `c`
   (`0` past the end of the row);
3. the **offsets** `O[β, c]` are the **exclusive scan of `P` by this same algorithm**, one level down (the summed
   axis has `⌈S / 4⌉ < S` entries; a summed axis of at most `4` entries is one block and needs no offsets);
4. the entry `i = 4 c + t` is the fold from `O[β, c]` of four steps `u = 0, …, 3`, the step `u` adding `x_{4c+u}`
   for `u < t + 1` (inclusive) or `u < t` (exclusive) and `0` otherwise, **starting from the offset**. A summed axis of
   one block folds from `0`.

The number of blocks, the number of levels and every grouping depend on `S` and on the batch size only, so the bits
are the same at any number of threads (each work item is one `(β, c)`, any thread may run it).

**What is proved.** Over `ℝ` the law above (`Tensor.Lemmas.getElem_scan_inclusive_real`,
`getElem_scan_exclusive_real`). Over the floats nothing that pins the evaluation beyond the definition: the
definition is the specification, and any rounding bound would be stated for it (none yet).

## The kernels

Every level is `Tensor.ofFnK` (`Kernel/OfFn.lean`): `compile_ofFn` translates the Lean function and proves the launch
equal to it, so the law is a proof about Lean folds, not about a work-group program (there is no value lemma for a
work-group launch yet). Per level, two launches:

* the block sums `Scan.blockSums`: one work item per `(β, c)`, a fold of 4 loads (`0` past the end of the row);
* the entries `Scan.blocks`: one work item per entry `(β, i)`, four steps from the offset of its block, each adding an
  entry of the block or `0` (`Scan.blocks0` from `0`, for a row of one block).

`Tensor.scanRows` is the recursion on the length of the rows (`⌈S / 4⌉` block sums, then the exclusive scan of those,
then the entries): `⌈log₄ S⌉` levels, `2 ⌈log₄ S⌉ - 1` launches.

**Why blocks of 4, and four steps.** A first form stored each block of 16 as one small-tensor element `R^⟦16⟧` (one
work item per block): it does not elaborate (the code generator of the 16 unrolled chains hits its recursion limit,
and every literal offset becomes a kernel parameter), and it needs a copy out of the padded blocks when `16 ∤ S`. The
second form folded the `i % 16 (+ 1)` entries of the block of `16`: 8.5 additions per entry on average, and the trip
count of the inner loop changes with every entry. Measured on one core (`hostScanBench parts 22`, best of three, under
load): blocks of 16 283 to 376 ms, the variable fold over blocks of 4 124 to 236 ms, four fixed steps over blocks of 4
124 to 144 ms (`docs/performance/scan.md`). The `+ 0` steps are part of the definition (over the floats `-0 + 0` is
`+0`); over `ℝ` they change nothing.

No launch reads a value on the host: the numbers of the launches are functions of the sizes. The entries are read in
row-major `(β, i)` order: when the layout is the plain row-major one (`Layout.plain` of `L` linearised: the rows of a
row-major tensor, a vector) the storage of `x` is used as it is; otherwise one gather (`Layout.gather`) before and one
scatter (`Ops.scatterSet`) after, both launches.

## The blocked sum and dot product

`Tensor.sum` and `Tensor.dot` of the host ran one group: one thread adds every entry (`Ops.sumByChunks`: 16 lanes and
their tree). For a **row-major layout** (`Layout.isRowMajor`: the entries `offset, …, offset + N - 1`) of at least
`Blocks.min = 2^18` entries the host now takes `Ops.sumByBlocksDense`, `Ops.dotByBlocksDense`
(`Kernel/Ops/ReduceBlocks.lean`):

1. `Ops.blockSums`, `Ops.blockDots`: one `ofFnK` work item per block of `4096` consecutive entries, cut into four
   **lanes** of `1024` consecutive entries. The work item folds the four from `0` at once (an accumulator `R^⟦4⟧`):
   four independent chains, so one thread is not bound by the latency of one chain. The partial `v = 4 c + k` is the
   left fold from `0` of the entries `1024 v, …` (of the rounded products: the translator has no `fma`), `0` past `N`;
2. `Ops.foldSums`: one work item, the left fold from `0` of the `4 ⌈N / 4096⌉` partials, in their order.

The order depends on `N` only, so the bits are the same at every thread count. Every other layout, and every
smaller one, keeps `sumByChunksDense`, `dotByChunksDense` (2^10 is not changed). The threshold is measured: at 2^17
the blocked sum is slower than one group (0.63×), at 2^18 faster (1.46×) (`docs/performance/scan.md`).

**What is proved** (`Ops/ReduceBlocksLemmas.lean`): over `ℝ` they are NumLean's `tensorSum`, `tensorDot`; on floats the
bounds of `LawfulRoundingTensorRingOps`, which do not depend on the order: two loops are at most
`4 ⌈N / 4096⌉ - 1 + 1023 ≤ N - 1` additions deep (`two_loops_error_le`), so `γ (N - 1)` for the sum and `γ N`,
`loopUnderflow u η N` for the dot product, as for one loop. `Host.tensorRingOpsSpec` and `Host.tensorRingOps` take them,
and the host keeps its `LawfulRoundingTensorRingOps`.

## Integers: offsets from counts, compaction

On the host, with what exists (no integer launch output; `IndexArray`, `LookupMap` unchanged), `Tensor/Counts.lean`:

* `Offsets.ofCounts counts : Offsets n (countsTotal counts)`: the row starts of segments of the given lengths, the
  exclusive prefix sum (`start_ofCounts`: the sum of the counts before; `segmentLength_ofCounts`:
  `counts[i]`). Its table is built by the prefix loop of `Tensor.countOffsets` (`prefixLoop`, generic over the
  store of its counters): one pass for the total, which chooses the entry type of the table, then `prefixLoop` on
  the store of the counts, unboxed (`prefixTableK`). `hostScanBench counts` (load 10 to 16), at 10^6 and 10^7
  counts below 8: the boxed form (an `Array Nat`, then the copy), which is the cold formula `prefixTable` now, takes
  about 2× the time of `prefixTableK` (ratio 0.4 to 0.6, in the same run); `prefixTableK` takes 1.1 to 1.5× the
  time of `countOffsets` of the same values as keys (its second pass is the total);
* `Offsets.ofMask mask`: the offsets of the `0`/`1` counts of a mask, the **rank table** that `Offsets/Select` and
  the submatrix read a selection as (a position is kept iff its segment is not empty, `segmentLength_ofMask`; its rank
  is its start, `start_ofMask`);
* `keptPositions mask : LookupMap _ n` and `compact x mask = gather x (keptPositions mask)`: the compaction, **built
  on the rank table**: `keptVector` writes every kept `j` at its rank `start j`, one pass (`mask_keptPositions`,
  `start_keptPositions`: the kept position number `r` is kept and has rank `r`; `keptPositions_start`: every kept
  position is the one numbered by its rank; `keptPositions_lt`: they increase; `getElem_compact`).

**amr-134 (counting sort).** `Tensor.bucket?` already is a counting sort: `Tensor.countOffsets` counts the keys and
takes the same exclusive prefix sum (`Tensor/Internal/CountOffsets.lean`, `countLoop`, `prefixLoop`), and the bucket
kernel places every key at its offset, stable. Nothing more is needed in NumLean for amr-134 than this note; the
offsets of a counting sort of given counts are also `Offsets.ofCounts`.

## Open

* Every entry adds four values (some `0`) to its offset: the translator has no small-tensor accumulator with a
  component at a run-time index, and a work item of a per-element kernel has one output, so a block cannot share its
  chain. A work-group program with stores would compute each chain once, at the cost of its value proof (there is no
  value lemma of a work-group launch).
* The scan of 2^24 entries takes about 2.2 copies of the vector at default threads (measured under load): above the
  2× of the budget. Fewer passes need a kernel that writes several entries per work item.
* **Small scans are slow**: an exclusive scan of 1024 entries takes about 13 µs (9 launches at blocks of 4: `blockSums`,
  `blocks` at 1024, 256, 64 and 16 entries, then `blocks0` at 4), a serial loop about 1 µs. Measured after the review (`hostScanBench parts`, load 9): a
  launch costs about 0.2 µs, and what grows is the entry pass `Scan.blocks`, about 6 to 7 ns per entry at every size
  (0.33 µs at 4 entries, 7.6 µs at 1024, 25 µs at 4096), against 0.64 ns per entry for the copy kernel. A one-launch
  form for short rows (every entry the left fold of its row, rows of at most 64 entries) was tried and measured: 13.0
  against 13.4 µs at 1024, 3.7 against 3.6 µs at 64, so it was not kept. The lever is the code of the entry pass, the same
  one as for the budget at 2^24: a work item that writes the entries of a block (several outputs per work item) instead
  of an entry that rereads its block.
* The integer prefix sums run on the host in one thread: integer launch outputs are out of scope here.
* The blocked dot product rounds each product: `compile_ofFn` has no `fma` (a gap of the kernel language). So from
  `2^18` entries on a row-major `Tensor.dot` has other bits than the one group (which fuses), and a typical error
  of the products rounded: within the same class bound, but a change of the bits and of the typical accuracy.
* A sum of a matrix stored by columns (`Layout.isColDense`) is a contiguous range too, but still takes one group.
* A layout other than the row-major one costs a gather and a scatter; a kernel that reads through the layout would
  save both passes, but `compile_ofFn` reads a tensor at the flat position of an index of a literal rank only.
