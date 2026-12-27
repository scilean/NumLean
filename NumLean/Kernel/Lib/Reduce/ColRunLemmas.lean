/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Reduce.ColRun

/-!
# The rows of a matrix stored by columns: the entries of the launch

* **`Gemv.Lemmas.getElem_colNew`**: in every model, for `0 < tr ≤ I`, the row `i` of `Gemv.colNew` is `alpha` times `Gemv.colRow`, the fused sum
  of the row, column after column.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The rows of `Gemv.colNew`, in every model**: for `0 < tr ≤ I`, the row `i` is `alpha` times the sum of the row. -/
theorem Gemv.Lemmas.getElem_colNew (tr I K : Nat) (htr : 0 < tr) (hI : tr ≤ I) (ao ac xo xs : Int) (alpha : R)
    (A x : AnyBuf R .real) (i : Fin I) :
    (Gemv.colNew tr I K ao ac xo xs alpha A x)[i] = alpha * Gemv.colRow A.view x.view (K : Int) ao ac xo xs ((i.val : Nat) : Int) := by
  refine Kernel.Lemmas.getElem_run_of_store (gemvCol tr) _ (A, (x, ())) _ _ _ i.val _ i.isLt ?_
  have h := Gemv.Lemmas.mem_colStores htr hI 0 (fun i => alpha * Gemv.colRow A.view x.view (K : Int) ao ac xo xs i) i.val i.isLt
  rw [Int.zero_add] at h
  exact (Gemv.Lemmas.outStores_col tr I K ao ac xo xs alpha A.view x.view _).symm ▸ h

end NumLean.KernelLang
