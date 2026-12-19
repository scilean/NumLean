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
selection of its axes (any permutation of the axes is a `FinHTupleMap`: `fst`, `snd`, `prod`, `comp`,
`Index/FinHTuple/Map.lean`). No layout constructor was added: the swap and the products of projections are the
selections.

## The order is the definition

Over the floats a prefix sum is not one number: every grouping of the additions gives other bits. A threaded scan
cannot add left to right, so the grouping is fixed by the sizes alone, and is part of the definition:

1. the summed index is cut into **blocks of `B = 16`** entries (the last one shorter);
2. the **block sums** `P[β, c]` are the left chains `x₀ + x₁ + … + x₁₅` of the entries of the block `c`;
3. the **offsets** `O[β, c]` are the **exclusive scan of `P` by this same algorithm**, one level down (the summed
   axis has `⌈S / 16⌉ < S` entries; a summed axis of at most `16` entries is one block and needs no offsets);
4. the entry `i = 16 c + t` is the left fold `((O[β, c] + x_{16c}) + x_{16c+1}) + … ` of the first `t + 1` entries of
   its block (inclusive), or of the first `t` (exclusive: `O[β, c]` alone at `t = 0`), **starting from the offset**.
   A summed axis of one block folds from `0`.

The number of blocks, the number of levels and every grouping depend on `S` and on the batch size only, so the bits
are the same at any number of threads (each work item is one `(β, c)`, any thread may run it).

**What is proved.** Over `ℝ` the law above (`Tensor.Lemmas.getElem_scan_inclusive_real`,
`getElem_scan_exclusive_real`). Over the floats nothing that pins the evaluation beyond the definition: the
definition is the specification, and any rounding bound would be stated for it (none yet).

## The kernels

Every level is `Tensor.ofFnK` (`Kernel/OfFn.lean`): `compile_ofFn` translates the Lean function and proves the launch
equal to it, so the law is a proof about Lean folds, not about a work-group program (there is no value lemma for a
work-group launch yet). Per level, two launches:

* the block sums `Scan.blockSums`: one work item per `(β, c)`, a fold of 16 loads (`0` past the end of the row);
* the entries `Scan.blocks`: one work item per entry `(β, i)`, the fold of the `i % 16 (+ 1)` entries of its block
  from the offset of the block (`Scan.blocks0` from `0`, for a row of one block).

`Tensor.scanRows` is the recursion on the length of the rows (`⌈S / 16⌉` block sums, then the exclusive scan of those,
then the entries): `⌈log₁₆ S⌉` levels, `2 ⌈log₁₆ S⌉ - 1` launches. Writing every entry from its own fold costs up to
16 additions per entry (8.5 on average) instead of 1, but all the work items of a launch are independent and the
output is written once, in place, in row-major order.

A first form stored each block as one small-tensor element `R^⟦16⟧` (one work item per block, the 16 entries of the
chain): it does not elaborate (the code generator of the 16 unrolled chains hits its recursion limit, and every
literal offset becomes a kernel parameter), and when `16 ∤ S` it needs a copy out of the padded blocks.

No launch reads a value on the host: the numbers of the launches are functions of the sizes. The entries are read in
row-major `(β, i)` order: when the layout is the plain row-major one (`Layout.plain` of `L` linearised: the rows of a
row-major tensor, a vector) the storage of `x` is used as it is; otherwise one gather (`Layout.gather`) before and one
scatter (`Ops.scatterSet`) after, both launches.

## The blocked sum and dot product

The same blocking threads `Tensor.sum` and `Tensor.dot` of the host (gap amr-135: they ran one group on one thread):
see "Threaded sums" below, written with step 4.

## Open

* The in-block chain is computed once per entry (16 chains of length up to 16 per block, 136 additions, not 16): the
  translator has no small-tensor accumulator with a component at a run-time index, and a work item of a per-element
  kernel has one output. A work-group program with stores would compute each chain once, at the cost of its value
  proof.
* A layout other than the row-major one costs a gather and a scatter; a kernel that reads through the layout would
  save both passes, but `compile_ofFn` reads a tensor at the flat position of an index of a literal rank only.
