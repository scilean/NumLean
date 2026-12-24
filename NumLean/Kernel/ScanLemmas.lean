/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Internal.Scan

/-!
# The prefix sums: the laws over `ℝ`

The theorems about `Tensor.scanRows` and `Tensor.scan` (`Kernel/Scan.lean`), in the namespace `Tensor.Lemmas`, proved
in `Kernel/Internal/Scan.lean`. Over `ℝ` the blocked launches are the prefix sums:

* `getElem_scanRows_exclusive_real`, `getElem_scanRows_inclusive_real`: the entry `(β, i)` of the scan of the rows is
  the sum of the entries `(β, j)`, `j < i` (exclusive) or `j ≤ i` (inclusive);
* `getElem_scan_exclusive_real`, `getElem_scan_inclusive_real`: through a bijective layout `L : Layout (b.prod s)
  shape`, the entry at `Scan.index I L β i` (where `L` puts `(β, i)`) is the sum of the entries at `Scan.index I L β j`,
  `j` before `i` (or `i` itself) in the row-major order of `s`.

Over the floats only what does not depend on the order of the additions is stated: none yet (the order is fixed, the
same at every thread count, `docs/design/scan.md`).
-/

@[expose] public section

namespace NumLean.Tensor.Lemmas

open NumLean.KernelLang Scan.Internal

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

/-- **The exclusive scan of the rows over `ℝ`**: the entry `(β, i)` is the sum of the entries of the row `β` before `i`. -/
theorem getElem_scanRows_exclusive_real {nb S : Nat} (x : ℝ^[nb, S]) (β : Fin nb) (i : Fin S) :
    (scanRows .exclusive x)[β, i] = ∑ j : Fin S with j < i, x[β, j] := by
  rw [scanRows_real]
  unfold G
  rw [sum_range_row (x := fun j => x[β, j]) _ (by simp only [ScanKind.extra]; omega)]
  exact Finset.sum_congr (by ext j; simp only [ScanKind.extra, Finset.mem_filter, Finset.mem_univ, true_and,
    add_zero, Fin.lt_def]) fun _ _ => rfl

/-- **The inclusive scan of the rows over `ℝ`**: the entry `(β, i)` is the sum of the entries of the row `β` up to `i`. -/
theorem getElem_scanRows_inclusive_real {nb S : Nat} (x : ℝ^[nb, S]) (β : Fin nb) (i : Fin S) :
    (scanRows .inclusive x)[β, i] = ∑ j : Fin S with j ≤ i, x[β, j] := by
  rw [scanRows_real]
  unfold G
  rw [sum_range_row (x := fun j => x[β, j]) _ (by simp only [ScanKind.extra]; omega)]
  exact Finset.sum_congr (by ext j; simp only [ScanKind.extra, Finset.mem_filter, Finset.mem_univ, true_and,
    Fin.le_def, Nat.lt_succ_iff]) fun _ _ => rfl

variable {pb ps q : Rank} {b : Shape pb} {s : Shape ps} {shape : Shape q} {nI : Nat} {I : Type} [IndexType I nI]
  [TensorIndexType I nI q shape] [TensorIndexType.RowMajor I nI q shape]

/-- **The exclusive scan over `ℝ`**: the entry where `L` puts `(β, i)` is the sum of the entries where it puts
`(β, j)`, for the `j` before `i` in the row-major order of `s`. -/
theorem getElem_scan_exclusive_real (L : Layout (b.prod s) shape) (hL : L.Bijective) (x : Tensor ℝ I)
    (β : FinHTuple b) (i : FinHTuple s) :
    (scan .exclusive L hL x)[Scan.index I L β i]
      = ∑ j : FinHTuple s with IndexType.toFin j < IndexType.toFin i, x[Scan.index I L β j] := by
  rw [Scan.Internal.getElem_scan]
  exact Finset.sum_congr (by ext j; simp only [ScanKind.extra, Finset.mem_filter, Finset.mem_univ, true_and,
    add_zero, Fin.lt_def]) fun _ _ => rfl

/-- **The inclusive scan over `ℝ`**: the entry where `L` puts `(β, i)` is the sum of the entries where it puts
`(β, j)`, for `j` up to `i` in the row-major order of `s`. -/
theorem getElem_scan_inclusive_real (L : Layout (b.prod s) shape) (hL : L.Bijective) (x : Tensor ℝ I)
    (β : FinHTuple b) (i : FinHTuple s) :
    (scan .inclusive L hL x)[Scan.index I L β i]
      = ∑ j : FinHTuple s with IndexType.toFin j ≤ IndexType.toFin i, x[Scan.index I L β j] := by
  rw [Scan.Internal.getElem_scan]
  exact Finset.sum_congr (by ext j; simp only [ScanKind.extra, Finset.mem_filter, Finset.mem_univ, true_and,
    Fin.le_def, Nat.lt_succ_iff]) fun _ _ => rfl

end NumLean.Tensor.Lemmas
