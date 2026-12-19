/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Compressed
public import NumLean.Tensor.Internal.CountOffsetsSpec
public import NumLean.Storage.Internal.IndexArray.Raw
public import NumLean.Sparse.SparseVector.Pattern

/-!
# The submatrix kernel: the selection tables and the rank table

The submatrix of a compressed layout by a selection `outerSel` of its segments and a selection `innerSel`
of its inner indices (both patterns, `Formula.lean`) keeps, in the segment `outerSel[o']`, the stored
entries whose inner index is in `innerSel` (`Tensor.Offsets.Internal.keptInSegment`, `Segments.lean`).
Once per call, outside the loops:

* the selections as 64-bit tables (`selectionTable`): the words of `p.indices`, without a copy for a 64-bit
  storage, one widening pass otherwise (`IndexArray.toBuffer64Wrapping`). They do not depend on the storages
  of the layout, so the caller builds them before the dispatch (`Dispatch.lean`) and the kernel takes them;
* the rank table of `innerSel` (`rankTable`), the partial inverse of the column selection: `nInner + 1`
  entries, entry `j` the number of positions of `innerSel` below `j`, so the inner index `j` is selected
  exactly when `ranks[j] < ranks[j + 1]`, and then `ranks[j]` is its new index. It is
  `countOffsetsKernel` (`countLoop` and `prefixLoop`, `Tensor/Internal/CountOffsets.lean`) on the words of
  `innerSel` at `μ := UInt64`, run without its size tests, which the size test of the call gives.

Then the loops of the segmented selection run (`Tensor/Internal/Offsets/Select/Kernels.lean`, which mentions no layout:
`selectCountLoop`, `selectPointers`, `selectFillLoop`, `selectSources`, `selectInner`, in `Tensor.Offsets.Internal`) on the
stores of the layout: one pass over the selected segments counts the kept entries of each, the exclusive prefix sum of the
counters is the pointers of the submatrix, a second pass pushes each kept stored position, in stored order, to the buffer of
the source positions, and the new inner indices and the values are gathers through it. This file keeps what builds their
inputs from a selection.

The loops run on `USize` counters, with no `Nat` arithmetic. The segment `o := rows[o']` is read from the
table and its pointers `sp[o]`, `sp[o + 1]`, the end clamped to `nnz` as in the other segment loops; an
inner index `j := sx[k]` is below `nInner` by a hypothesis on the store of the indices (as in
`mirrorFoldKernel`), so `ranks[j]` and `ranks[j + 1]` are read without a check. Nothing panics. The
specification is `KernelsSpec.lean`.
-/

@[expose] public section

namespace NumLean

namespace CompressedPattern.Internal

open IndexInteger IndexArray.Internal Tensor.Internal
open NumLean.Tensor.Lemmas

variable {ι κ μ : Type} [IndexInteger ι] [IndexInteger κ] [IndexInteger μ]

/-! ### The selection tables -/

/-- The positions of a selection as 64-bit words: the words of `p.indices`, without a copy for a 64-bit
storage. A word is the position where the positions are below `2 ^ 64`. -/
@[inline] def selectionTable {n : Nat} (p : SparseVector.Pattern n) : Buffer UInt64 :=
  p.indices.table.toBuffer64Wrapping

/-- The rank table of the selection `p`: `n + 1` words, word `j` the number of positions of `p` below `j`
(`SparseVector.Pattern.Internal.rank p`). The two passes of `countOffsetsKernel` on the words `words` of `p`
(`selectionTable p`, built once by the caller, outside the dispatch), at the
output entry type `UInt64`: `countLoop`, then `prefixLoop` from `0`. Its size tests are the facts `hfit`
(`CountFit`, which `SelectFit` gives), so it runs no test. -/
@[inline] def rankTable {n : Nat} (p : SparseVector.Pattern n) (words : Buffer UInt64)
    (hwords : words = selectionTable p) (hfit : CountFit n p.nnz) : { t : Buffer UInt64 // t.size = n + 1 } :=
  have hn : (p.nnz.toUSize).toNat ≤ size (ι := UInt64) words := by
    rw [USize.toNat_toUSize_of_lt _ hfit.2, hwords]; exact Nat.le_of_eq (IndexArray.Lemmas.size_toBuffer64Wrapping p.indices.table).symm
  let counts := countLoop (ι := UInt64) words p.nnz.toUSize hn n n.toUSize
    (USize.toNat_toUSize_of_lt _ hfit.1) (Buffer.replicate n (0 : UInt64)) (Buffer.Lemmas.size_replicate _ _) 0
  have hm : (n.toUSize).toNat ≤ counts.1.size := by rw [USize.toNat_toUSize_of_lt _ hfit.1, counts.2]
  have h1 : size (push (emptyWithCapacity (ι := UInt64) (n + 1)) (ofNatUSize 0 0)) = (0 : USize).toNat + 1 := by
    rw [size_push, size_emptyWithCapacity]; rfl
  ⟨prefixLoop (κ := UInt64) counts.1 n.toUSize hm 0 0 (push (emptyWithCapacity (ι := UInt64) (n + 1)) (ofNatUSize 0 0)) h1, by
    have := congrArg List.length (toList_prefixLoop (μ := UInt64) (κ := UInt64) counts.1 n.toUSize hm 0
      (push (emptyWithCapacity (ι := UInt64) (n + 1)) (ofNatUSize 0 0)) h1)
    rw [length_toList, List.length_append, length_toList, List.length_map, List.length_range, size_push,
      size_emptyWithCapacity, USize.toNat_toUSize_of_lt _ hfit.1] at this
    change size (ι := UInt64) _ = n + 1
    omega⟩

end CompressedPattern.Internal

end NumLean
