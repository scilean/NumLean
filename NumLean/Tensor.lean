/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Algebra.Equiv
public import NumLean.Tensor.Algebra.EquivLemmas
public import NumLean.Tensor.Algebra.Module
public import NumLean.Tensor.Algebra.ModuleLemmas
public import NumLean.Tensor.Algebra.Normed
public import NumLean.Tensor.Algebra.NormedLemmas
public import NumLean.Tensor.Algebra.NormedRCLike
public import NumLean.Tensor.Algebra.Ops
public import NumLean.Tensor.Algebra.OpsLemmas
public import NumLean.Tensor.Algebra.ToRn
public import NumLean.Tensor.Algebra.ToRnLemmas
public import NumLean.Tensor.Basic
public import NumLean.Tensor.BasicLemmas
public import NumLean.Tensor.Compressed
public import NumLean.Tensor.CompressedLemmas
public import NumLean.Tensor.Counts
public import NumLean.Tensor.CountsLemmas
public import NumLean.Tensor.HasFlatRepr
public import NumLean.Tensor.HasFlatReprLemmas
public import NumLean.Tensor.Indirect
public import NumLean.Tensor.IndirectLemmas
public import NumLean.Tensor.Internal.Bucket.Certificate
public import NumLean.Tensor.Internal.Bucket.Dispatch
public import NumLean.Tensor.Internal.Bucket.Formula
public import NumLean.Tensor.Internal.Bucket.Kernels
public import NumLean.Tensor.Internal.Bucket.KernelsSpec
public import NumLean.Tensor.Internal.Compressed.Entry
public import NumLean.Tensor.Internal.Compressed.Get
public import NumLean.Tensor.Internal.CountOffsets
public import NumLean.Tensor.Internal.CountOffsetsDispatch
public import NumLean.Tensor.Internal.CountOffsetsSpec
public import NumLean.Tensor.Internal.Counts
public import NumLean.Tensor.Internal.CountsKept
public import NumLean.Tensor.Internal.Flat
public import NumLean.Tensor.Internal.Gather.Dispatch
public import NumLean.Tensor.Internal.Gather.Kernels
public import NumLean.Tensor.Internal.Gather.KernelsSpec
public import NumLean.Tensor.Internal.Gather.TensorGather
public import NumLean.Tensor.Internal.EntryLoop
public import NumLean.Tensor.Internal.LookupMap.CompDispatch
public import NumLean.Tensor.Internal.LookupMap.CompKernels
public import NumLean.Tensor.Internal.LookupMap.CompKernelsSpec
public import NumLean.Tensor.Internal.LookupMap.Read
public import NumLean.Tensor.Internal.Notation.Elab
public import NumLean.Tensor.Internal.Notation.Meta
public import NumLean.Tensor.Internal.Notation.Slice
public import NumLean.Tensor.Internal.Offsets.Positions.Dispatch
public import NumLean.Tensor.Internal.Offsets.Positions.Kernels
public import NumLean.Tensor.Internal.Offsets.Positions.KernelsSpec
public import NumLean.Tensor.Internal.Offsets.SearchSegment
public import NumLean.Tensor.Internal.Offsets.Walk
public import NumLean.Tensor.Internal.Offsets.Select.Formula
public import NumLean.Tensor.Internal.Offsets.Select.Kernels
public import NumLean.Tensor.Internal.Offsets.Select.KernelsSpec
public import NumLean.Tensor.Internal.ProductEntries
public import NumLean.Tensor.Internal.RadixSort
public import NumLean.Tensor.Internal.RadixSortDispatch
public import NumLean.Tensor.Internal.RadixSortSpec
public import NumLean.Tensor.Internal.Ragged.DotDispatch
public import NumLean.Tensor.Internal.Ragged.DotKernels
public import NumLean.Tensor.Internal.Ragged.DotKernelsSpec
public import NumLean.Tensor.Internal.Ragged.RowsDispatch
public import NumLean.Tensor.Internal.Ragged.RowsKernels
public import NumLean.Tensor.Internal.Ragged.RowsKernelsSpec
public import NumLean.Tensor.Internal.Ragged.ScatterDispatch
public import NumLean.Tensor.Internal.Ragged.ScatterKernels
public import NumLean.Tensor.Internal.Ragged.ScatterKernelsSpec
public import NumLean.Tensor.Internal.ReadBlock
public import NumLean.Tensor.Internal.RealAction
public import NumLean.Tensor.Internal.Runs.Kernels
public import NumLean.Tensor.Internal.Runs.KernelsSpec
public import NumLean.Tensor.Internal.ScatterAdd.Dispatch
public import NumLean.Tensor.Internal.ScatterAdd.Kernels
public import NumLean.Tensor.Internal.ScatterAdd.KernelsSpec
public import NumLean.Tensor.LinAlg
public import NumLean.Tensor.LinAlgLemmas
public import NumLean.Tensor.Lookup
public import NumLean.Tensor.LookupLemmas
public import NumLean.Tensor.NDArray
public import NumLean.Tensor.NDArrayLemmas
public import NumLean.Tensor.Notation
public import NumLean.Tensor.Operations
public import NumLean.Tensor.OperationsLemmas
public import NumLean.Tensor.RadixSort
public import NumLean.Tensor.RadixSortLemmas
public import NumLean.Tensor.View
public import NumLean.Tensor.ViewLemmas

/-!
# Tensor: tensors of static shape over packed storage

`Tensor X I`, a tensor of scalars `X` indexed by `I`, over a storage. The files to read are the
function APIs; every theorem is in the namespace `Tensor.Lemmas` (so `x.` completion offers the
functions only), in the `…Lemmas` file next to its API file.

* `Basic.lean`: the structure, access (`xs[i]`, `set`), construction (`ofFn`, `replicate`), conversion
  (`ofVector`/`toVector`, `ofArray`/`toArray`, `atLayout`), `reindex` and `reshape`.
* `Operations.lean`: `curry`/`uncurry`, `push`/`append`/`appendRows`, `transpose`/`transposeBlocks`, `linearInterp`.
  The element-wise maps and their reductions (`map`, `zipWith`, `mapMax`, `mapSum`) are in `Kernel/Map.lean`, `maxEntry`, `minEntry`
  and `softmax` in `Kernel/Softmax.lean`, `ofReal`, `re`, `im` (real and complex tensors) in `Kernel/Model.lean`.
* `Counts.lean`: `Offsets.ofCounts` (the row starts of segments of given lengths: the exclusive prefix sum of an
  `IndexArray`), `Offsets.ofMask` (the rank table of a mask), `compact` (the entries a mask keeps).
* `Indirect.lean`: `gather` and `scatterAdd` (through a `LookupMap`), `View.scatterAdd` (through the layouts of two
  views), `countOffsets`, ragged tensors `Ragged X nSegments nValues` (on `Offsets`) and their segmented reductions
  (`segmentFold`, `segmentGatherDot`, `scatterAddScaled` and their row-block forms), `Offsets.positions` (the segment of each value), stable bucketing
  `bucket?`/`Bucketed` on `IndexArray` keys.
* `LinAlg.lean`: `dot`, `sum`, the products `vecMatMul`, `matVecMul`, `matMul`, `outer`, the batched and
  conjugated products, and the same for views.
* `View.lean`: views of tensors. `Lookup.lean`: checked index tables (lookup maps and `Offsets`, with `segment`, `segmentOf`), and `StableSortOf`, the specification of a stable sort. `NDArray.lean`: tensors of runtime
  rank and shape. `HasFlatRepr.lean`: tensors as elements of tensors, `equivFun`, `flatEquiv`.
  `Notation.lean`: the tensor notation.
* `Compressed.lean`: `CompressedPattern` and `CompressedLayout`, the layout of CSR and CSC, and its folds.
  `RadixSort.lean`: `radixSort?`, the stable radix sort of `IndexArray` keys below a bound, giving a `LookupMap`.
* `Algebra/`: the entry-wise operations (`+`, `•`, …) as instances, the module and normed structures,
  the real image `toRn`, the entry-coordinate equivalences.


`Internal/` has the flat access (`flat`, `uget`, `uset`), the notation elaborators, the kernel and
product entry proofs, and the kernels, their specifications and their width dispatch: the compressed access and
the search in a segment, gather, scatter-add (`Internal/ScatterAdd/`), lookup-map composition, count-offsets, the
counting sort (`Internal/Bucket/`), the radix sort, the offsets (`Internal/Offsets/`: the segment of each value, the
search in a segment, the segment walk over the offsets and a lookup map, the segmented selection), the segmented
reduction with a gathered operand, the scaled scatter-add and their row-block forms (`Internal/Ragged/`) and the runs of equal keys (`Internal/Runs/`).
-/

@[expose] public section
