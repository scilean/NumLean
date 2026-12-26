/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Reduce.Col
public import NumLean.Kernel.Lib.Reduce.ColLemmas

/-!
# The rows of a matrix stored by columns: the launch

`Gemv.colNew tr I K ao ac xo xs alpha A x`: `alpha A x` for an `I x K` matrix whose rows have the stride `1`
(the entry `(i, k)` at `ao + i + k * ac`) and a vector through an offset and a stride, as the tensor of the `I`
rows: **one launch** of `gemvCol tr` over `⌈I / tr⌉` blocks of rows. For `0 < tr ≤ I`; its entries are
`Gemv.Lemmas.getElem_colNew` (`Lib/Reduce/ColRunLemmas.lean`): `alpha` times the sum `Gemv.colRow` of the row.

The proof the launch takes is `Gemv.Lemmas.col_independent` (`Lib/Reduce/ColLemmas.lean`). There are no theorems
here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **`alpha A x` for a matrix stored by columns, `tr` rows per group** (see the module documentation). -/
@[jit_unfold]
def Gemv.colNew (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : AnyBuf R .real) : Tensor R (Fin I) :=
  (gemvCol tr).run ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ()))
    [(I + tr - 1) / tr] (Tensor.ofFn fun _ => 0)
    (Gemv.Lemmas.col_independent tr I K ao ac xo xs alpha A.view x.view _ I)

end NumLean.KernelLang
