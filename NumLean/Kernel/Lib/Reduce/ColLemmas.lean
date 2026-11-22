module

public import NumLean.Kernel.Lib.Internal.Reduce.Col

/-!
# The rows of a matrix stored by columns: what the kernel computes

The theorems about \`gemvCol\` (\`Lib/Reduce/Col.lean\`), in the namespace \`Gemv.Lemmas\`, proved in
\`Lib/Internal/Reduce/Col.lean\`:

* **\`col_independent\`**: the launch is independent, for every size of block, extents, inputs and grid;
* \`evalGroup_col\`, \`outStores_col\` (\`Gemv.colStores\`): what a group and a launch store; **\`col_store_mem\`**: every
  row is stored, as \`alpha\` times the tree of the \`16\` lanes \`Reduce.matLane\` of the row: the row of
  \`gemvMatChunk\` / \`gemvMatSet\`, bit for bit;
* \`col_lanes\`: the lanes after the loop over the whole blocks of columns and the step for the columns left are
  \`Reduce.matLane\`; \`laneCount_16\`: the number of their terms; \`tree16_eq\`: the tree that the kernel writes is
  \`Reduce.tree 4\`.

The entries of the launch \`Gemv.colNew\` are \`Gemv.Lemmas.getElem_colNew\` (\`Lib/Reduce/ColRunLemmas.lean\`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemv

/-- **What a group of \`gemvCol\` stores**: the stores of its block of rows, \`Gemv.colStores\`. -/
theorem Lemmas.evalGroup_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) :
    (gemvCol tr).evalGroup (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
        (A, (x, ())) [GY] g
      = (colStores tr I K ao ac xo xs alpha A x (axisIndex [GY] g 1 0)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) :=
  Internal.evalGroup_col tr I K ao ac xo xs alpha A x GY g

/-- **The stores of a launch of \`gemvCol\`** over a grid of \`GY\` groups: the stores of the blocks of rows. -/
theorem Lemmas.outStores_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY : Nat) :
    (gemvCol tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
        (A, (x, ())) [GY] 0
      = (List.range GY).flatMap fun g => colStores tr I K ao ac xo xs alpha A x g :=
  Internal.outStores_col tr I K ao ac xo xs alpha A x GY

/-- **The launch of \`gemvCol\` is independent**, for every size of block, extents, inputs, grid and output size. -/
theorem Lemmas.col_independent (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY m : Nat) :
    (gemvCol tr).Independent (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
      (A, (x, ())) [GY] m :=
  Internal.col_independent tr I K ao ac xo xs alpha A x GY m

/-- **The launch of \`gemvCol\` stores every row**: for \`0 < tr ≤ I\` over \`⌈I / tr⌉\` groups, \`alpha\` times the tree of
the lanes of the row \`i\`, at \`i\`. -/
theorem Lemmas.col_store_mem (tr I K : Nat) (htr : 0 < tr) (hI : tr ≤ I) (ao ac xo xs : Int) (alpha : R)
    (A x : BufView R .real) (i : Nat) (hi : i < I) :
    (((i : Nat) : Int), alpha * Reduce.tree 4 (fun v => Reduce.matLane A x (K : Int) (2 ^ 4) ao 1 ac xo xs
        ((i : Nat) : Int) (v : Int)) 4 0)
      ∈ (gemvCol tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
          (A, (x, ())) [(I + tr - 1) / tr] 0 :=
  Internal.col_store_mem tr I K htr hI ao ac xo xs alpha A x i hi

/-- **The tree that \`gemvCol\` writes is \`Reduce.tree 4\`.** -/
theorem Lemmas.tree16_eq (f : Nat → R) : tree16 (fun c => f c.val) = Reduce.tree 4 f 4 0 :=
  Internal.tree16_eq f

end Gemv

end NumLean.KernelLang
