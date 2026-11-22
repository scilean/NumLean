module

public import NumLean.Kernel.Lib.Reduce.ColRun

/-!
# The rows of a matrix stored by columns: the entries of the launch

* **\`Gemv.Lemmas.getElem_colNew\`**: in every model, for \`0 < tr ≤ I\`, the row \`i\` of \`Gemv.colNew\` is \`alpha\` times the
  halving tree (\`Reduce.tree 4\`) of the \`16\` lanes \`Reduce.matLane\` of the row, rows of stride \`1\`: the row of
  \`gemvMatChunk\` / \`gemvMatSet\` (\`Ops.Lemmas.getElem_gemvNewMat\`), bit for bit.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The rows of \`Gemv.colNew\`, in every model**: for \`0 < tr ≤ I\`, the row \`i\` is \`alpha\` times the halving tree
of the \`16\` lanes of the row, read with rows of stride \`1\`. -/
theorem Gemv.Lemmas.getElem_colNew (tr I K : Nat) (htr : 0 < tr) (hI : tr ≤ I) (ao ac xo xs : Int) (alpha : R)
    (A x : AnyBuf R .real) (i : Fin I) :
    (Gemv.colNew tr I K ao ac xo xs alpha A x)[i]
      = alpha * Reduce.tree 4 (fun v => Reduce.matLane A.view x.view (K : Int) (2 ^ 4) ao 1 ac xo xs
          ((i.val : Nat) : Int) (v : Int)) 4 0 :=
  Kernel.Lemmas.getElem_run_of_store (gemvCol tr) _ (A, (x, ())) _ _ _ i.val _ i.isLt
    (Gemv.Lemmas.col_store_mem tr I K htr hI ao ac xo xs alpha A.view x.view i.val i.isLt)

end NumLean.KernelLang
