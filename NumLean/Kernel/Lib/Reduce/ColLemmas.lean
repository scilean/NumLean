/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Internal.Reduce.Col

/-!
# The rows of a matrix stored by columns: what the kernels compute

The theorems about `gemvCol` and `gemvColAdd` (`Lib/Reduce/Col.lean`), in the namespace `Gemv.Lemmas`, proved in
`Lib/Internal/Reduce/Col.lean`, in every model:

* **`col_independent`**, **`colAdd_independent`**: the launches are independent, for every size of block, extents, inputs and grid;
  **`colAdd_inPlace`**: `gemvColAdd` may store into the `y` that it reads;
* `evalGroup_col`, `evalGroup_colAdd`, `outStores_col`, `outStores_colAdd`: what a group and a launch store (`Gemv.colStores`): for the row `i`
  `alpha * colRow i` at `i`, and `beta * y[yo + i] + alpha * colRow i`, fused, at `yo + i`, with the sum of the row `Gemv.colRow`;
  **`mem_colStores`**: every row is stored by a launch over `⌈I / tr⌉` blocks.

The entries of the launch `Gemv.colNew` are `Gemv.Lemmas.getElem_colNew` (`Lib/Reduce/ColRunLemmas.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemv

/-- **What a group of `gemvCol` stores**: `alpha` times the sum of every row of its block. -/
theorem Lemmas.evalGroup_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) :
    (gemvCol tr).evalGroup (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) [GY] g
      = (colStores tr I 0 (fun i => alpha * colRow A x (K : Int) ao ac xo xs i) g).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) :=
  Internal.evalGroup_col tr I K ao ac xo xs alpha A x GY g

/-- **What a group of `gemvColAdd` stores**: `beta` times the entry of `y` plus `alpha` times the sum, fused, for every row of its block. -/
theorem Lemmas.evalGroup_colAdd (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g : Nat) :
    (gemvColAdd tr).evalGroup (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ())))))))))
        (y, (A, (x, ()))) [GY] g
      = (colStores tr I yo (fun i => ROps.fma beta (y.read (yo + i)) (alpha * colRow A x (K : Int) ao ac xo xs i)) g).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) :=
  Internal.evalGroup_colAdd tr I K ao ac xo xs yo alpha beta y A x GY g

/-- **The stores of a launch of `gemvCol`** over a grid of `GY` groups: the stores of the blocks of rows. -/
theorem Lemmas.outStores_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY : Nat) :
    (gemvCol tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) [GY] 0
      = (List.range GY).flatMap (colStores tr I 0 fun i => alpha * colRow A x (K : Int) ao ac xo xs i) :=
  Internal.outStores_col tr I K ao ac xo xs alpha A x GY

/-- **The stores of a launch of `gemvColAdd`** over a grid of `GY` groups: the stores of the blocks of rows. -/
theorem Lemmas.outStores_colAdd (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY : Nat) :
    (gemvColAdd tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ())))))))))
        (y, (A, (x, ()))) [GY] 0
      = (List.range GY).flatMap (colStores tr I yo fun i =>
          ROps.fma beta (y.read (yo + i)) (alpha * colRow A x (K : Int) ao ac xo xs i)) :=
  Internal.outStores_colAdd tr I K ao ac xo xs yo alpha beta y A x GY

/-- **The launch of `gemvCol` is independent**, for every size of block, extents, inputs, grid and output size. -/
theorem Lemmas.col_independent (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY m : Nat) :
    (gemvCol tr).Independent (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) [GY] m :=
  Internal.col_independent tr I K ao ac xo xs alpha A x GY m

/-- **The launch of `gemvColAdd` is independent**, for every size of block, extents, inputs, grid and output size. -/
theorem Lemmas.colAdd_independent (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY m : Nat) :
    (gemvColAdd tr).Independent (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ())))))))))
      (y, (A, (x, ()))) [GY] m :=
  Internal.colAdd_independent tr I K ao ac xo xs yo alpha beta y A x GY m

/-- **A launch of `gemvColAdd` may store into the `y` that it reads**: an entry of `y` is read by the one block that stores it, before. -/
theorem Lemmas.colAdd_inPlace (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY m : Nat) :
    (gemvColAdd tr).InPlace (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ())))))))))
      (y, (A, (x, ()))) [GY] 0 m :=
  Internal.colAdd_inPlace tr I K ao ac xo xs yo alpha beta y A x GY m

omit [ROps R] in
/-- **Every row is stored** by a launch over `⌈I / tr⌉` blocks, for `0 < tr ≤ I`: `val i` at `yo + i`. -/
theorem Lemmas.mem_colStores {tr I : Nat} (htr : 0 < tr) (hI : tr ≤ I) (yo : Int) (val : Int → R) (i : Nat) (hi : i < I) :
    (yo + (i : Int), val (i : Int)) ∈ (List.range ((I + tr - 1) / tr)).flatMap (colStores tr I yo val) :=
  Internal.mem_colStores htr hI yo val i hi

end Gemv

end NumLean.KernelLang
