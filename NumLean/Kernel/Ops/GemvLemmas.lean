/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.Internal.Gemv

/-!
# The matrix-vector product: what it computes

The theorems about the operations of `Ops/Gemv.lean`, in the namespace `Ops.Lemmas`, proved
in `Ops/Internal/Gemv.lean`:

* `gemvNewByLanes_eq_tensorGemvNew`, `gemvByLanes_eq_tensorGemv`, `gemvNewByChunks_eq_tensorGemvNew`,
  `gemvByChunks_eq_tensorGemv`: **over `ℝ` the four are NumLean's `tensorGemvNew` and `tensorGemv`**, for layouts
  of any rank and every value of the conjugation flag (`tensorGemv`: `beta` given or not);
* `getElem_gemvRowsByChunks`: **in every model**, the row `i` of `gemvRowsByChunks` is the halving tree over the
  `16` lanes of the row (`Reduce.rowLane`); `gemvRowsByChunks_real`: over `ℝ` the row of the index `ti` is
  `∑ₖ A[amap (ti, k)] * x[xmap k]`;
* `getElem_gemvRowsMat`, `getElem_gemvNewMat`: **in every model**, the row `i` of the launches for a matrix is
  (`alpha` times) the halving tree over the `16` lanes `Reduce.matLane` of the row;
* `gemvRowsMat_eq`, `gemvNewMat_eq`, `gemvSetMat_eq`, `gemvRowsByChunksMat_eq`: for a matrix the launches are the
  rows of `gemvRowsByChunks` (scaled, stored through the layout of `y`): the same tensors in every model, bit for
  bit on floats.

For a matrix stored by columns `gemvNewByChunks` and `gemvByChunks` sum a row column after column, in one lane
(`Internal.getElem_gemvNewCols`, `Internal.gemvRowsHost`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Ops.Lemmas

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The rows of `gemvRowsMat`, in every model**: the halving tree over the `16` lanes of the row
(`Reduce.matLane`); the lane `v` adds the products `A[ao + i * ar + e * ac] * x[xo + e * xs]` of the columns
`e = v, v + 16, …`, each by one fused multiply-add, from `0`. -/
theorem getElem_gemvRowsMat {I K an xn : Nat} (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (i : Fin I) :
    (gemvRowsMat A amap x xmap zero)[i]
      = Reduce.tree 4 (fun v => Reduce.matLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int) (2 ^ 4)
          (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap) (Layout.leafStride xmap)
          (i.val : Int) (v : Int)) 4 0 :=
  Internal.getElem_gemvRowsMat A amap x xmap zero i

/-- **For a matrix, `gemvRowsMat` is `gemvRowsByChunks`**: the same tensor, in every model. -/
theorem gemvRowsMat_eq {I K an xn : Nat} (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvRowsMat A amap x xmap zero = gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero :=
  Internal.gemvRowsMat_eq A amap x xmap zero

/-- **The rows of `gemvNewMat`, in every model**: `alpha` times the halving tree over the `16` lanes of the row
(`Reduce.matLane`). -/
theorem getElem_gemvNewMat {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (i : Fin I) :
    (gemvNewMat alpha A amap x xmap zero)[i]
      = alpha * Reduce.tree 4 (fun v => Reduce.matLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int)
          (2 ^ 4) (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap) (Layout.leafStride xmap)
          (i.val : Int) (v : Int)) 4 0 :=
  Internal.getElem_gemvNewMat alpha A amap x xmap zero i

/-- **For a matrix, `gemvNewMat` is the rows of `gemvRowsByChunks` scaled by `alpha`**: the same tensor, in every
model. -/
theorem gemvNewMat_eq {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvNewMat alpha A amap x xmap zero
      = scalAll alpha (gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero) :=
  Internal.gemvNewMat_eq alpha A amap x xmap zero

/-- **For a matrix, `gemvSetMat` is the rows of `gemvRowsByChunks`, scaled by `alpha` and stored through the
layout of `y`**, whatever tensor of zeros those are stored into: the same tensor, in every model. -/
theorem gemvSetMat_eq {I K an xn yn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) (zero : R^[I]) :
    gemvSetMat alpha A amap x xmap y ymap hy
      = scatterOpt (shape := .leaf I) none
          (scalAll alpha (gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero)) y ymap hy :=
  Internal.gemvSetMat_eq alpha A amap x xmap y ymap hy zero

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-- **The rows of `gemvRowsByChunks`, in every model**: the halving tree over the `16` lanes of the row; the lane
`v` adds the products of the columns `v, v + 16, …`, each by one fused multiply-add, from `0`. -/
theorem getElem_gemvRowsByChunks {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) (i : Fin rows.numel) :
    (gemvRowsByChunks A amap x xmap zero)[i]
      = Reduce.tree 4 (fun v => Reduce.rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
          (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
          (cols.numel : Int) (2 ^ 4) (i.val : Int) (v : Int)) 4 0 :=
  Internal.getElem_gemvRowsByChunks A amap x xmap zero i

/-- **`gemvRowsByChunksMat` is `gemvRowsByChunks`**: the same rows of `A x`, in every model, for shapes of any
rank. -/
theorem gemvRowsByChunksMat_eq {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) :
    gemvRowsByChunksMat A amap x xmap zero = gemvRowsByChunks A amap x xmap zero :=
  Internal.gemvRowsByChunksMat_eq A amap x xmap zero

end

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

section Real

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

/-- **Over `ℝ` the row of `gemvRowsByChunks` is the row of the product.** -/
theorem gemvRowsByChunks_real {an xn : Nat} (A : ℝ^[an]) (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn])
    (xmap : Layout cols h(xn)) (zero : ℝ^[rows.numel]) (ti : FinHTuple rows) :
    (gemvRowsByChunks A amap x xmap zero)[IndexType.toFin ti]
      = ∑ tk : FinHTuple cols,
          A[amap (ti.prod tk).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt amap _ (ti.prod tk).isLt) *
            x[xmap tk.val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ tk.isLt) :=
  Internal.gemvRowsByChunks_real A amap x xmap zero ti

variable [TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ]

/-- **Over `ℝ`, `gemvNewByLanes` is NumLean's `tensorGemvNew`**, for layouts of any rank and every value of the
conjugation flag. -/
theorem gemvNewByLanes_eq_tensorGemvNew {an xn : Nat} (conjA : Bool) (alpha : ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (tune : DeviceTune) :
    gemvNewByLanes alpha A amap x xmap tune = TensorRingOps.tensorGemvNew (Ks := Rs) conjA alpha A amap x xmap :=
  (Internal.gemvNewByLanes_eq alpha A amap x xmap tune (Tensor.replicate 0)).trans
    (Internal.gemvNewRef_eq_tensorGemvNew _ conjA alpha A amap x xmap _)

/-- **Over `ℝ`, `gemvByLanes` is NumLean's `tensorGemv`**, for layouts of any rank, `beta` given or not, and every
value of the conjugation flag. -/
theorem gemvByLanes_eq_tensorGemv {an xn yn : Nat} (conjA : Bool) (alpha : ℝ) (beta : Option ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (y : ℝ^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) (tune : DeviceTune) :
    gemvByLanes alpha beta A amap x xmap y ymap hy tune
      = TensorRingOps.tensorGemv (Ks := Rs) conjA alpha beta A amap x xmap y ymap hy :=
  (Internal.gemvByLanes_eq alpha beta A amap x xmap y ymap hy tune (Tensor.replicate 0)).trans
    ((Internal.gemvRef_eq_tensorGemv _ alpha beta A amap x xmap y ymap hy _).trans
      (TensorRingOps.tensorGemv_conj_eq (fun _ => rfl) conjA alpha beta A amap x xmap y ymap hy).symm)

/-- **Over `ℝ`, `gemvNewByChunks` is NumLean's `tensorGemvNew`**, for layouts of any rank and every value of the
conjugation flag. -/
theorem gemvNewByChunks_eq_tensorGemvNew {an xn : Nat} (conjA : Bool) (alpha : ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) :
    gemvNewByChunks alpha A amap x xmap = TensorRingOps.tensorGemvNew (Ks := Rs) conjA alpha A amap x xmap :=
  (Internal.gemvNewByChunks_eq alpha A amap x xmap).trans
    (Internal.gemvNewByChunksRef_eq_tensorGemvNew conjA alpha A amap x xmap _)

/-- **Over `ℝ`, `gemvByChunks` is NumLean's `tensorGemv`**, for layouts of any rank, `beta` given or not, and
every value of the conjugation flag. -/
theorem gemvByChunks_eq_tensorGemv {an xn yn : Nat} (conjA : Bool) (alpha : ℝ) (beta : Option ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (y : ℝ^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) :
    gemvByChunks alpha beta A amap x xmap y ymap hy
      = TensorRingOps.tensorGemv (Ks := Rs) conjA alpha beta A amap x xmap y ymap hy :=
  (Internal.gemvByChunks_eq alpha beta A amap x xmap y ymap hy).trans
    ((Internal.gemvByChunksRef_eq_tensorGemv alpha beta A amap x xmap y ymap hy _).trans
      (TensorRingOps.tensorGemv_conj_eq (fun _ => rfl) conjA alpha beta A amap x xmap y ymap hy).symm)

end Real

end Ops.Lemmas

end NumLean.KernelLang
