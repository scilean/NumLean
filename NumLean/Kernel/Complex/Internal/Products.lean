/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.TensorAlgebraLemmas
public import NumLean.Kernel.Complex.Internal.Dense
public import NumLean.Kernel.Complex.Internal.Ops
public import NumLean.Kernel.Complex.Ops.Gather
public import NumLean.Kernel.Complex.Ops.Products
public import NumLean.Kernel.Run.ElemKernelLemmas
public import NumLean.Kernel.Run.LayoutLemmas

/-!
# Complex products and reductions through NumLean's layouts: the proofs

The theorems about the operations of `Complex/Ops/Products.lean`, in the namespace `Cx.Internal` (the gather and
the folds on pairs) and `Ops.Lemmas`; `Complex/Ops/ProductsLemmas.lean` lists the ones to use. The entries are
stated with the specifications on the complex scalar of `Complex/Ops/Products.lean`: `Ops.cgemvEntry`,
`Ops.cgemmEntry`, `Ops.cdotSpec`, `Ops.csumSpec`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Cx.Internal

open Cx.Lemmas

section Pairs

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

variable [KernelOps R] {q : Rank} {shape : Shape q}

/-- **The entries of the outer product**: the entry `g` is `(alpha * u[g / J]) * v[g % J]`. -/
theorem getElem_outer {I J : Nat} (alpha : SmallTensor R h(2)) (u : Tensor (SmallTensor R h(2)) (Fin I))
    (v : Tensor (SmallTensor R h(2)) (Fin J)) (N : Nat) (g : Fin N) :
    (Cx.outer alpha u v N)[g]
      = Cx.mul (Cx.mul alpha ((AnyBuf.ofTensorArr u).view.read ((g.val / J : Nat) : Int)))
          ((AnyBuf.ofTensorArr v).view.read ((g.val % J : Nat) : Int)) :=
  (ElemKernel.Lemmas.getElem_runArr couterK _ _ (Fin N) g).trans (couterK_evalAt J alpha _ _ g.val _)

end Pairs

section Folds

variable {R K : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ComplexPairArith R K]

/-- **The fold of products on pairs is the pair of the fold of products of the complex scalar**: when the terms
below the count are the pairs of `f k` and `g k`, `Cx.mulSum` is the pair of the left fold `acc + f k * g k`
from `0`. -/
theorem mulSum_eq_toPair_foldl : ∀ (n : Nat) (f g : Fin n → K) (F G : Nat → SmallTensor R h(2)),
    (∀ k (hk : k < n), F k = Cx.toPair (f ⟨k, hk⟩) ∧ G k = Cx.toPair (g ⟨k, hk⟩)) →
    Cx.mulSum F G n = Cx.toPair (Fin.foldl n (fun acc k => acc + f k * g k) 0)
  | 0, _, _, _, _, _ => by
    rw [Fin.foldl_zero, toPair_zero]
    rfl
  | n + 1, f, g, F, G, h => by
    have h1 : F n = Cx.toPair (f (Fin.last n)) := (h n (Nat.lt_succ_self n)).1
    have h2 : G n = Cx.toPair (g (Fin.last n)) := (h n (Nat.lt_succ_self n)).2
    rw [Fin.foldl_succ_last, toPair_muladd,
      ← mulSum_eq_toPair_foldl n (fun k => f k.castSucc) (fun k => g k.castSucc) F G
        (fun k hk => h k (Nat.lt_succ_of_lt hk)), ← h1, ← h2]
    rfl

/-- The fold of pairs is the pair of the fold of the complex scalar. -/
theorem sumN_eq_toPair_foldl : ∀ (n : Nat) (f : Fin n → K) (F : Nat → SmallTensor R h(2)),
    (∀ k (hk : k < n), F k = Cx.toPair (f ⟨k, hk⟩)) →
    Cx.sumN F n = Cx.toPair (Fin.foldl n (fun acc k => acc + f k) 0)
  | 0, _, _, _ => by
    rw [Fin.foldl_zero, toPair_zero]
    rfl
  | n + 1, f, F, h => by
    have h1 : F n = Cx.toPair (f (Fin.last n)) := h n (Nat.lt_succ_self n)
    rw [Fin.foldl_succ_last, toPair_add,
      ← sumN_eq_toPair_foldl n (fun k => f k.castSucc) F (fun k hk => h k (Nat.lt_succ_of_lt hk)), ← h1]
    rfl

end Folds

/-- A left fold of sums from `0` in a commutative monoid is the sum. -/
theorem foldl_add_eq_sum {M : Type} [AddCommMonoid M] : ∀ (n : Nat) (f : Fin n → M),
    Fin.foldl n (fun acc k => acc + f k) 0 = ∑ k : Fin n, f k
  | 0, _ => by simp
  | n + 1, f => by
    rw [Fin.foldl_succ_last, foldl_add_eq_sum n (fun k => f k.castSucc), Fin.sum_univ_castSucc]

end Cx.Internal

namespace Ops.Internal

open Ops.Lemmas

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]

section Update

variable {q : Rank} {shape : Shape q}

/-- The pairs of a complex tensor at the image of an index under a layout: the pair of its entry there. -/
theorem atLayout_toPairs {n : Nat} (xs : Tensor K (Fin n)) (m : Layout shape h(n)) (t : FinHTuple shape) :
    (Cx.toPairs (R := R) xs).atLayout m t = Cx.toPair (xs.atLayout m t) := by
  rw [Cx.Internal.atLayout_eq_fin, Cx.Internal.atLayout_eq_fin, Cx.Lemmas.getElem_toPairs]

variable [KernelOps R]

open Classical in
/-- **Every entry of `cupdRow`**: inside the range of the destination layout the complex scalar of the update on
pairs with the entry of the row-major operand at the index `t` that goes to `idx`; outside it `ys[idx]`. In every
model. -/
theorem getElem_cupdRow (op : Cx.Op) (hop : op.usesX = true) {m : Nat} (a : K)
    (P : Tensor (SmallTensor R h(2)) (Fin shape.numel)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m))
    (hymap : ymap.Injective) (idx : Nat) (hidx : idx < m) :
    (cupdRow op a P ys ymap hymap)[idx]
    =
    if hi : idx ∈ ymap.rangeNat then
      Cx.ofPair (op.eval (Cx.toPair a) (Cx.toPair ys[idx]) P[IndexType.toFin (ymap.rangeNatInv idx hi)])
    else
      ys[idx] := by
  unfold cupdRow
  rw [getElem_cupd]
  simp only [hop, ite_true]
  split
  · rename_i hi
    congr 3
    refine Fin.ext ?_
    show ((FinHTupleMap.rowMajorMap shape).eval (ymap.rangeNatInv idx hi).val).toScalar
      = (ymap.rangeNatInv idx hi).val.rowMajorIndex shape
    rw [FinHTupleMap.Lemmas.eval_rowMajorMap]
    rfl
  · rfl

open Classical in
/-- **Every entry of `cscatterOpt`**: inside the range of the destination layout the entry of the row-major
operand (`beta = none`), or that entry plus `β` times the old entry (`beta = some β`), as the complex scalar of
the arithmetic on pairs; outside it `ys[idx]`. In every model. -/
theorem getElem_cscatterOpt {m : Nat} (beta : Option K) (P : Tensor (SmallTensor R h(2)) (Fin shape.numel))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) (idx : Nat) (hidx : idx < m) :
    (cscatterOpt beta P ys ymap hymap)[idx]
    =
    if hi : idx ∈ ymap.rangeNat then
      match beta with
      | none => Cx.ofPair P[IndexType.toFin (ymap.rangeNatInv idx hi)]
      | some β => Cx.ofPair (Cx.muladd P[IndexType.toFin (ymap.rangeNatInv idx hi)] (Cx.toPair β)
          (Cx.toPair ys[idx]))
    else
      ys[idx] := by
  cases beta with
  | none => exact getElem_cupdRow .set rfl _ P ys ymap hymap idx hidx
  | some β => exact getElem_cupdRow .xpby rfl β P ys ymap hymap idx hidx

section Arith

variable [ComplexPairArith R K]

open Classical in
/-- **Every entry of `caxpySelf`, in the form of NumLean's `getElem_tensorAxpySelf`.** -/
theorem getElem_caxpySelf {n : Nat} (a : K) (data : Tensor K (Fin n)) (srcMap dstMap : Layout shape h(n))
    (hd : dstMap.Injective) (idx : Nat) (hidx : idx < n) :
    (caxpySelf a data srcMap dstMap hd)[idx]
    =
    if hi : idx ∈ dstMap.rangeNat then
      data[idx] + a * data.atLayout srcMap (dstMap.rangeNatInv idx hi)
    else
      data[idx] := by
  unfold caxpySelf
  rw [getElem_cupdRow _ rfl]
  split
  · simp only [Cx.Op.eval]
    rw [Cx.Internal.getElem_gather, IndexType.fromFin_toFin, atLayout_toPairs, Cx.Lemmas.ofPair_muladd,
      Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair]
  · rfl

/-- **`caxpySelf` computes the `Vector` specification of `tensorAxpySelf`**, for every complex scalar that
computes on pairs, floats included. -/
theorem toVector_caxpySelf {n : Nat} (a : K) (data : Tensor K (Fin n)) (srcMap dstMap : Layout shape h(n))
    (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    (caxpySelf a data srcMap dstMap hd).toVector
      = Vector.tensorAxpySelf a data.toVector srcMap dstMap hd h := by
  refine Vector.ext fun i hi => ?_
  rw [← Tensor.Lemmas.getElem_nat_eq_getElem_toVector _ i hi, getElem_caxpySelf, Vector.getElem_tensorAxpySelf]
  simp only [Tensor.Lemmas.getElem_nat_eq_getElem_toVector, HTuple.Lemmas.getElem_leaf, Tensor.atLayout]

/-- **`caxpySelf` is NumLean's `tensorAxpySelf`**, for every complex scalar that computes on pairs. -/
theorem caxpySelf_eq_tensorAxpySelf [TensorRingOps Ks K] [LawfulTensorRingOps Ks K] {n : Nat} (a : K)
    (data : Tensor K (Fin n)) (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective)
    (h : Disjoint srcMap.range dstMap.range) :
    caxpySelf a data srcMap dstMap hd = TensorRingOps.tensorAxpySelf (Ks := Ks) a data srcMap dstMap hd h := by
  refine Tensor.Lemmas.toVector_injective ?_
  rw [toVector_caxpySelf a data srcMap dstMap hd h, LawfulTensorRingOps.toVector_tensorAxpySelf]

end Arith

end Update

section Ger

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} [KernelOps R]

/-- The row-major position of an index of a product of shapes, divided by the size of the second: the position
of the first component. -/
theorem toFin_prod_div (ti : FinHTuple rows) (tj : FinHTuple cols) :
    (IndexType.toFin (ti.prod tj)).val / cols.numel = (IndexType.toFin ti).val := by
  have hJ : 0 < cols.numel := (IndexType.toFin tj).pos
  rw [Axes.Lemmas.toFin_prod, Nat.add_mul_div_left _ _ hJ, Nat.div_eq_of_lt (IndexType.toFin tj).isLt, Nat.zero_add]

/-- The row-major position of an index of a product of shapes, modulo the size of the second: the position of
the second component. -/
theorem toFin_prod_mod (ti : FinHTuple rows) (tj : FinHTuple cols) :
    (IndexType.toFin (ti.prod tj)).val % cols.numel = (IndexType.toFin tj).val := by
  rw [Axes.Lemmas.toFin_prod, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (IndexType.toFin tj).isLt]

open Classical in
/-- **Every entry of `cger`, in the form of NumLean's `getElem_tensorGer`**: inside the range of the layout of
`A`, `A[idx] + alpha * x[xmap i] * y[ymap j]` for the index `(i, j)` that goes to `idx`; outside it `A[idx]`. For
every complex scalar that computes on pairs. -/
theorem getElem_cger [ComplexPairArith R K] {an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn))
    (xmap : Layout rows h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout cols h(yn)) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective) (idx : Nat) (hidx : idx < an) :
    (cger alpha x xmap y ymap A amap ha)[idx]
    =
    if h : idx ∈ amap.rangeNat then
      A[idx] + alpha * x.atLayout xmap (FinHTuple.prodEquiv rows cols (amap.rangeNatInv idx h)).1
        * y.atLayout ymap (FinHTuple.prodEquiv rows cols (amap.rangeNatInv idx h)).2
    else
      A[idx] := by
  unfold cger
  rw [getElem_cupdRow _ rfl]
  split
  · rename_i h
    simp only [Cx.Op.eval]
    generalize amap.rangeNatInv idx h = t
    obtain ⟨⟨ti, tj⟩, rfl⟩ : ∃ p : FinHTuple rows × FinHTuple cols, t = p.1.prod p.2 :=
      ⟨FinHTuple.prodEquiv _ _ t, ((FinHTuple.prodEquiv _ _).symm_apply_apply t).symm⟩
    have h1 : FinHTuple.prodEquiv rows cols (ti.prod tj) = (ti, tj) :=
      (FinHTuple.prodEquiv rows cols).apply_symm_apply (ti, tj)
    rw [h1, Cx.Internal.getElem_outer, toFin_prod_div, toFin_prod_mod, Cx.Internal.read_gather, Cx.Internal.read_gather,
      atLayout_toPairs, atLayout_toPairs, Cx.Lemmas.ofPair_add, Cx.Lemmas.ofPair_mul, Cx.Lemmas.ofPair_mul,
      Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair]
  · rfl

/-- **`cger` computes the `Vector` specification of `tensorGer`**, for every complex scalar that computes on
pairs, floats included. -/
theorem toVector_cger [ComplexPairArith R K] {an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn))
    (xmap : Layout rows h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout cols h(yn)) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective) :
    (cger alpha x xmap y ymap A amap ha).toVector
      = Vector.tensorGer alpha x.toVector xmap y.toVector ymap A.toVector amap ha := by
  refine Vector.ext fun i hi => ?_
  rw [← Tensor.Lemmas.getElem_nat_eq_getElem_toVector _ i hi, getElem_cger, Vector.getElem_tensorGer]
  split
  · simp only [Tensor.Lemmas.getElem_nat_eq_getElem_toVector, HTuple.Lemmas.getElem_leaf, Tensor.atLayout]
  · exact Tensor.Lemmas.getElem_nat_eq_getElem_toVector _ _ _

/-- **`cger` is NumLean's `tensorGer`**, for every complex scalar that computes on pairs. -/
theorem cger_eq_tensorGer [ComplexPairArith R K] [TensorRingOps Ks K] [LawfulTensorRingOps Ks K]
    {an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn)) (xmap : Layout rows h(xn)) (y : Tensor K (Fin yn))
    (ymap : Layout cols h(yn)) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (ha : amap.Injective) :
    cger alpha x xmap y ymap A amap ha = TensorRingOps.tensorGer (Ks := Ks) alpha x xmap y ymap A amap ha := by
  refine Tensor.Lemmas.toVector_injective ?_
  rw [toVector_cger, LawfulTensorRingOps.toVector_tensorGer]

/-! ### A work item per entry of a matrix -/

/-- **The scalars of the entry of `cgerFlatMat` at the position of the index `(i, j)`**: the old entry plus
`(alpha * x[xmap i]) * y[ymap j]`, on pairs. -/
theorem getElem_cgerFlatMat_dest {I J an xn yn : Nat} (alpha : SmallTensor R h(2))
    (x : Tensor (SmallTensor R h(2)) (Fin xn)) (xmap : Layout (.leaf I) h(xn))
    (y : Tensor (SmallTensor R h(2)) (Fin yn)) (ymap : Layout (.leaf J) h(yn)) (A : Tensor R (Fin (an * 2)))
    (amap : Layout (.prod (.leaf I) (.leaf J)) h(an)) (ha : amap.Injective) (i j : Nat) (hi : i < I) (hj : j < J)
    (d : Fin an) (hd : (amap.eval (.prod (.leaf i) (.leaf j))).toScalar = d.val) (c : Fin 2) :
    (cgerFlatMat alpha x xmap y ymap A amap ha)[(⟨2 * d.val + c.val, by have := d.isLt; omega⟩ : Fin (an * 2))]
      = SmallTensor.getFlat (s := h(2))
          (Cx.add (Cx.mk A[(⟨2 * d.val, by have := d.isLt; omega⟩ : Fin (an * 2))]
              A[(⟨2 * d.val + 1, by have := d.isLt; omega⟩ : Fin (an * 2))])
            (Cx.mul (Cx.mul alpha x[(⟨(xmap.eval (.leaf i)).toScalar,
                FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ (by exact hi)⟩ : Fin xn)])
              y[(⟨(ymap.eval (.leaf j)).toScalar,
                FinHTupleMap.Lemmas.eval_toScalar_lt ymap _ (by exact hj)⟩ : Fin yn)])) c := by
  have hg : i * J + j < I * J := by
    have : (i + 1) * J ≤ I * J := Nat.mul_le_mul_right J hi
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have hq : (i * J + j) / J = i := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hj, Nat.zero_add]
  have hr : (i * J + j) % J = j := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hj]
  have hpos : Layout.offZ amap + (i : Int) * Layout.rowStride amap + (j : Int) * Layout.colStride amap
      = ((d.val : Nat) : Int) := by
    rw [← Layout.Lemmas.pos_mat]
    exact congrArg (fun k : Nat => (k : Int)) hd
  have hx : (AnyBuf.ofTensorArr x).view.read (Layout.offZ xmap + (i : Int) * Layout.leafStride xmap)
      = x[(⟨(xmap.eval (.leaf i)).toScalar, FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ (by exact hi)⟩ : Fin xn)] := by
    rw [← Layout.Lemmas.pos_vec]
    exact read_ofTensorArr x ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ (by exact hi)⟩
  have hy : (AnyBuf.ofTensorArr y).view.read (Layout.offZ ymap + (j : Int) * Layout.leafStride ymap)
      = y[(⟨(ymap.eval (.leaf j)).toScalar, FinHTupleMap.Lemmas.eval_toScalar_lt ymap _ (by exact hj)⟩ : Fin yn)] := by
    rw [← Layout.Lemmas.pos_vec]
    exact read_ofTensorArr y ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt ymap _ (by exact hj)⟩
  have hd' := Cx.Lemmas.cgerS_destAt alpha (Layout.offZ xmap) (Layout.leafStride xmap) (Layout.offZ ymap)
    (Layout.leafStride ymap) (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
    (AnyBuf.ofTensor A).view (AnyBuf.ofTensorArr x).view (AnyBuf.ofTensorArr y).view I J (i * J + j) 0
  have hv := Cx.Lemmas.cgerS_valAt alpha (Layout.offZ xmap) (Layout.leafStride xmap) (Layout.offZ ymap)
    (Layout.leafStride ymap) (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
    (AnyBuf.ofTensor A).view (AnyBuf.ofTensorArr x).view (AnyBuf.ofTensorArr y).view I J (i * J + j) 0
  rw [hq, hr, hpos] at hd' hv
  rw [hx, hy, readPair_ofTensor] at hv
  unfold cgerFlatMat
  refine (StoreKernel.Lemmas.getElem_runInPlace cgerS _
    (AnyBuf.ofTensor A, (AnyBuf.ofTensorArr x, (AnyBuf.ofTensorArr y, ()))) (Grid.ofDims [I, J]) .here _ _
    ⟨2 * d.val + c.val, show 2 * d.val + c.val < an * 2 by have := d.isLt; have := c.isLt; omega⟩).trans ?_
  have hn : (Grid.ofDims [I, J]).n = I * J := by simp [Grid.ofDims, axesSize]
  have hin : Stores.InB (an * 2) (((Ty.vec 2).outWidth : Int) *
      cgerS.destAt (alpha, (Layout.offZ xmap, (Layout.leafStride xmap, (Layout.offZ ymap, (Layout.leafStride ymap,
        (Layout.offZ amap, (Layout.rowStride amap, (Layout.colStride amap, ()))))))))
        ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensorArr x).view, ((AnyBuf.ofTensorArr y).view, ())))
        (Grid.ofDims [I, J]) (i * J + j) 0 + (c.val : Int)) := by
    rw [hd']
    have := d.isLt
    have := c.isLt
    constructor <;> simp [Ty.outWidth] <;> omega
  have key := StoreKernel.Lemmas.evalSeq_destW cgerS
    (alpha, (Layout.offZ xmap, (Layout.leafStride xmap, (Layout.offZ ymap, (Layout.leafStride ymap,
      (Layout.offZ amap, (Layout.rowStride amap, (Layout.colStride amap, ()))))))))
    ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensorArr x).view, ((AnyBuf.ofTensorArr y).view, ())))
    (Grid.ofDims [I, J]) (an * 2)
    (Cx.Lemmas.cgerS_independent _ _ _ _ _ _ _ _ _ _ _ I J (an * 2) (Lemmas.cgerS_dest_inj amap ha))
    (initFn A) (i := i * J + j) (s := 0) (c := c.val) (by rw [hn]; exact hg) Nat.one_pos c.isLt hin
  have e : ((((Ty.vec 2).outWidth : Int) *
      cgerS.destAt (alpha, (Layout.offZ xmap, (Layout.leafStride xmap, (Layout.offZ ymap, (Layout.leafStride ymap,
        (Layout.offZ amap, (Layout.rowStride amap, (Layout.colStride amap, ()))))))))
        ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensorArr x).view, ((AnyBuf.ofTensorArr y).view, ())))
        (Grid.ofDims [I, J]) (i * J + j) 0 + (c.val : Int)).toNat) = 2 * d.val + c.val := by
    rw [hd']
    simp [Ty.outWidth]
    omega
  rw [e, hv] at key
  refine key.trans ?_
  simp [Ty.scalar, c.isLt, HTuple.numel]

/-- **A scalar of `cgerFlatMat` outside the layout of `A` is the scalar of `A`.** -/
theorem getElem_cgerFlatMat_other {I J an xn yn : Nat} (alpha : SmallTensor R h(2))
    (x : Tensor (SmallTensor R h(2)) (Fin xn)) (xmap : Layout (.leaf I) h(xn))
    (y : Tensor (SmallTensor R h(2)) (Fin yn)) (ymap : Layout (.leaf J) h(yn)) (A : Tensor R (Fin (an * 2)))
    (amap : Layout (.prod (.leaf I) (.leaf J)) h(an)) (ha : amap.Injective) (d : Fin an)
    (hno : ∀ t : FinHTuple (.prod (.leaf I) (.leaf J)), (amap.eval t.val).toScalar ≠ d.val) (c : Fin 2) :
    (cgerFlatMat alpha x xmap y ymap A amap ha)[(⟨2 * d.val + c.val, by have := d.isLt; omega⟩ : Fin (an * 2))]
      = A[(⟨2 * d.val + c.val, by have := d.isLt; omega⟩ : Fin (an * 2))] := by
  unfold cgerFlatMat
  refine (StoreKernel.Lemmas.getElem_runInPlace cgerS _
    (AnyBuf.ofTensor A, (AnyBuf.ofTensorArr x, (AnyBuf.ofTensorArr y, ()))) (Grid.ofDims [I, J]) .here _ _
    ⟨2 * d.val + c.val, show 2 * d.val + c.val < an * 2 by have := d.isLt; have := c.isLt; omega⟩).trans ?_
  refine (StoreKernel.Lemmas.evalSeq_untouchedW cgerS
    (alpha, (Layout.offZ xmap, (Layout.leafStride xmap, (Layout.offZ ymap, (Layout.leafStride ymap,
      (Layout.offZ amap, (Layout.rowStride amap, (Layout.colStride amap, ()))))))))
    ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensorArr x).view, ((AnyBuf.ofTensorArr y).view, ())))
    (Grid.ofDims [I, J]) (an * 2) (initFn A) (2 * d.val + c.val) fun g s c' hg _ hc' => ?_).trans
      (KernelLang.Lemmas.initFn_fin A ⟨2 * d.val + c.val, by have := d.isLt; have := c.isLt; omega⟩)
  have hg' : g < I * J := by simpa [Grid.ofDims, axesSize] using hg
  have hJ : 0 < J := Nat.pos_of_ne_zero fun h => by simp [h] at hg'
  have hq : g / J < I := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  rw [Cx.Lemmas.cgerS_destAt, ← Layout.Lemmas.pos_mat]
  intro he
  have hc : c.val < 2 := c.isLt
  have hc'' : c' < 2 := hc'
  refine hno ⟨.prod (.leaf (g / J)) (.leaf (g % J)), ⟨hq, Nat.mod_lt g hJ⟩⟩ ?_
  generalize (amap.eval (.prod (.leaf (g / J)) (.leaf (g % J)))).toScalar = D at he ⊢
  simp [Ty.outWidth] at he
  omega

open Classical in
/-- **Every entry of `cgerByEntryMat`, on pairs**: inside the range of the layout of `A`, the complex scalar of
`A[idx] + (alpha * x[xmap i]) * y[ymap j]` on pairs for the index `(i, j)` that goes to `idx`; outside it `A[idx]`.
In every model. -/
theorem getElem_cgerByEntryMat {I J an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn))
    (xmap : Layout (.leaf I) h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout (.leaf J) h(yn)) (A : Tensor K (Fin an))
    (amap : Layout (.prod (.leaf I) (.leaf J)) h(an)) (ha : amap.Injective) (idx : Nat) (hidx : idx < an) :
    (cgerByEntryMat alpha x xmap y ymap A amap ha)[idx]
    =
    if h : idx ∈ amap.rangeNat then
      Cx.ofPair (Cx.add (Cx.toPair A[idx])
        (Cx.mul (Cx.mul (Cx.toPair alpha)
          (Cx.toPair (x.atLayout xmap (FinHTuple.prodEquiv (.leaf I) (.leaf J) (amap.rangeNatInv idx h)).1)))
          (Cx.toPair (y.atLayout ymap (FinHTuple.prodEquiv (.leaf I) (.leaf J) (amap.rangeNatInv idx h)).2))))
    else
      A[idx] := by
  rw [← Tensor.Lemmas.getElem_fin_eq_getElem_nat _ ⟨idx, hidx⟩]
  unfold cgerByEntryMat
  rw [Cx.Lemmas.getElem_ofFlatPairs]
  split
  · rename_i hi
    have hspec : (amap.eval (amap.rangeNatInv idx hi).val).toScalar = idx := Classical.choose_spec hi
    have ht : amap.rangeNatInv idx hi
        = (FinHTuple.prodEquiv (.leaf I) (.leaf J) (amap.rangeNatInv idx hi)).1.prod
            (FinHTuple.prodEquiv (.leaf I) (.leaf J) (amap.rangeNatInv idx hi)).2 :=
      ((FinHTuple.prodEquiv (.leaf I) (.leaf J)).symm_apply_apply _).symm
    rw [ht] at hspec
    generalize FinHTuple.prodEquiv (.leaf I) (.leaf J) (amap.rangeNatInv idx hi) = p at hspec ⊢
    obtain ⟨⟨vi, hvi⟩, ⟨vj, hvj⟩⟩ := p
    cases vi with | leaf i =>
    cases vj with | leaf j =>
    have h0 := getElem_cgerFlatMat_dest (Cx.toPair alpha) (Cx.toPairs (R := R) x) xmap (Cx.toPairs (R := R) y) ymap
      (Cx.flatPairs (R := R) A) amap ha i j hvi hvj ⟨idx, hidx⟩ hspec ⟨0, by decide⟩
    have h1 := getElem_cgerFlatMat_dest (Cx.toPair alpha) (Cx.toPairs (R := R) x) xmap (Cx.toPairs (R := R) y) ymap
      (Cx.flatPairs (R := R) A) amap ha i j hvi hvj ⟨idx, hidx⟩ hspec ⟨1, by decide⟩
    rw [Cx.Lemmas.flatPairs_pair] at h0 h1
    congr 1
    refine Cx.Lemmas.ext ((Cx.Lemmas.re_mk _ _).trans (h0.trans ?_)) ((Cx.Lemmas.im_mk _ _).trans (h1.trans ?_))
    · rw [Cx.Lemmas.getElem_toPairs, Cx.Lemmas.getElem_toPairs, Tensor.Lemmas.getElem_fin_eq_getElem_nat A]
      rfl
    · rw [Cx.Lemmas.getElem_toPairs, Cx.Lemmas.getElem_toPairs, Tensor.Lemmas.getElem_fin_eq_getElem_nat A]
      rfl
  · rename_i hi
    have h0 := getElem_cgerFlatMat_other (Cx.toPair alpha) (Cx.toPairs (R := R) x) xmap (Cx.toPairs (R := R) y) ymap
      (Cx.flatPairs (R := R) A) amap ha ⟨idx, hidx⟩ (fun t he => hi ⟨t, he⟩) ⟨0, by decide⟩
    have h1 := getElem_cgerFlatMat_other (Cx.toPair alpha) (Cx.toPairs (R := R) x) xmap (Cx.toPairs (R := R) y) ymap
      (Cx.flatPairs (R := R) A) amap ha ⟨idx, hidx⟩ (fun t he => hi ⟨t, he⟩) ⟨1, by decide⟩
    have e : Cx.mk
        (cgerFlatMat (Cx.toPair alpha) (Cx.toPairs (R := R) x) xmap (Cx.toPairs (R := R) y) ymap
          (Cx.flatPairs (R := R) A) amap ha)[(⟨2 * idx, by omega⟩ : Fin (an * 2))]
        (cgerFlatMat (Cx.toPair alpha) (Cx.toPairs (R := R) x) xmap (Cx.toPairs (R := R) y) ymap
          (Cx.flatPairs (R := R) A) amap ha)[(⟨2 * idx + 1, by omega⟩ : Fin (an * 2))]
        = Cx.toPair A[(⟨idx, hidx⟩ : Fin an)] := by
      rw [← Cx.Lemmas.flatPairs_pair (R := R) A ⟨idx, hidx⟩]
      exact congrArg₂ Cx.mk h0 h1
    rw [e, Cx.Lemmas.ofPair_toPair, Tensor.Lemmas.getElem_fin_eq_getElem_nat A]

open Classical in
/-- **Every entry of `cger`, on pairs**: the form of `getElem_cgerByEntryMat`, in every model. -/
theorem getElem_cger_pairs {an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn))
    (xmap : Layout rows h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout cols h(yn)) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective) (idx : Nat) (hidx : idx < an) :
    (cger alpha x xmap y ymap A amap ha)[idx]
    =
    if h : idx ∈ amap.rangeNat then
      Cx.ofPair (Cx.add (Cx.toPair A[idx])
        (Cx.mul (Cx.mul (Cx.toPair alpha)
          (Cx.toPair (x.atLayout xmap (FinHTuple.prodEquiv rows cols (amap.rangeNatInv idx h)).1)))
          (Cx.toPair (y.atLayout ymap (FinHTuple.prodEquiv rows cols (amap.rangeNatInv idx h)).2))))
    else
      A[idx] := by
  unfold cger
  rw [getElem_cupdRow _ rfl]
  split
  · rename_i h
    simp only [Cx.Op.eval]
    generalize amap.rangeNatInv idx h = t
    obtain ⟨⟨ti, tj⟩, rfl⟩ : ∃ p : FinHTuple rows × FinHTuple cols, t = p.1.prod p.2 :=
      ⟨FinHTuple.prodEquiv _ _ t, ((FinHTuple.prodEquiv _ _).symm_apply_apply t).symm⟩
    have h1 : FinHTuple.prodEquiv rows cols (ti.prod tj) = (ti, tj) :=
      (FinHTuple.prodEquiv rows cols).apply_symm_apply (ti, tj)
    rw [h1, Cx.Internal.getElem_outer, toFin_prod_div, toFin_prod_mod, Cx.Internal.read_gather,
      Cx.Internal.read_gather, atLayout_toPairs, atLayout_toPairs]
  · rfl

/-- **The launch over the entries is `cger`** for a matrix: the same entries, in every model. -/
theorem cgerByEntryMat_eq {I J an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn))
    (xmap : Layout (.leaf I) h(xn)) (y : Tensor K (Fin yn)) (ymap : Layout (.leaf J) h(yn)) (A : Tensor K (Fin an))
    (amap : Layout (.prod (.leaf I) (.leaf J)) h(an)) (ha : amap.Injective) :
    cgerByEntryMat alpha x xmap y ymap A amap ha = cger alpha x xmap y ymap A amap ha := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat, getElem_cgerByEntryMat,
    getElem_cger_pairs]

/-- **`cgerByEntry` is `cger`**: for a matrix the one launch over the entries stores what the gathers, the outer
product and the update store, entry by entry, in every model; for other shapes it is `cger` by definition. So
every theorem about `cger` holds for `cgerByEntry`. -/
theorem cgerByEntry_eq {an xn yn : Nat} (alpha : K) (x : Tensor K (Fin xn)) (xmap : Layout rows h(xn))
    (y : Tensor K (Fin yn)) (ymap : Layout cols h(yn)) (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (ha : amap.Injective) :
    cgerByEntry alpha x xmap y ymap A amap ha = cger alpha x xmap y ymap A amap ha := by
  unfold cgerByEntry
  split
  · exact cgerByEntryMat_eq alpha x _ y _ A _ _
  · rfl

end Ger

section Gemv

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} [KernelOps R] [ComplexPairArith R K]

/-- The row-major position of an index of a product of shapes whose second component is at the position `k`. -/
theorem toFin_prod_fromFin (ti : FinHTuple rows) (k : Fin cols.numel) :
    (IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).val
      = (IndexType.toFin ti).val * cols.numel + k.val := by
  rw [Axes.Lemmas.toFin_prod, IndexType.toFin_fromFin, Nat.mul_comm, Nat.add_comm]

/-- The entries of the fresh matrix-vector product, on pairs. -/
theorem getElem_cgemvNewPairs {an xn : Nat} (conjA : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (i : FinHTuple rows) :
    (cgemvNewPairs (R := R) conjA alpha A amap x xmap)[IndexType.toFin i]
      = Cx.toPair (cgemvEntry conjA alpha A amap x xmap i) := by
  unfold cgemvNewPairs cgemvEntry
  refine (ElemKernel.Lemmas.getElem_runArr (cgemvK conjA) _ _ (Fin rows.numel) (IndexType.toFin i)).trans ?_
  refine (Cx.Internal.cgemvK_evalAt conjA cols.numel _ _ _ (IndexType.toFin i).val _).trans ?_
  rw [Cx.Lemmas.toPair_mul]
  congr 1
  refine Cx.Internal.mulSum_eq_toPair_foldl cols.numel _ _ _ _ fun k hk => ⟨?_, ?_⟩
  · rw [Cx.Lemmas.toPair_starIf, ← atLayout_toPairs, ← Cx.Internal.read_gather, toFin_prod_fromFin]
  · rw [← atLayout_toPairs, ← Cx.Internal.read_gather, IndexType.toFin_fromFin]

/-- **The entries of `cgemvNew`, in every model**: the entry at the row-major position of the row `i` is
`cgemvEntry`, `alpha` times the left fold of `op(A[amap (i, k)]) * x[xmap k]` over the columns. -/
theorem getElem_cgemvNew {an xn : Nat} (conjA : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (i : FinHTuple rows) :
    (cgemvNew conjA alpha A amap x xmap)[IndexType.toFin i] = cgemvEntry conjA alpha A amap x xmap i := by
  unfold cgemvNew
  rw [Cx.Lemmas.getElem_ofPairs, getElem_cgemvNewPairs, Cx.Lemmas.ofPair_toPair]

open Classical in
/-- **Every entry of `cgemv`, in every model**: inside the range of the layout of `y` the entry `cgemvEntry` of
the product for the row that goes to `idx`, plus `β * y[idx]` when `beta = some β`; outside it `y[idx]`. -/
theorem getElem_cgemv {an xn yn : Nat} (conjA : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn)) (hy : ymap.Injective) (idx : Nat) (hidx : idx < yn) :
    (cgemv conjA alpha beta A amap x xmap y ymap hy)[idx]
    =
    if h : idx ∈ ymap.rangeNat then
      match beta with
      | some β => cgemvEntry conjA alpha A amap x xmap (ymap.rangeNatInv idx h) + β * y[idx]
      | none => cgemvEntry conjA alpha A amap x xmap (ymap.rangeNatInv idx h)
    else
      y[idx] := by
  unfold cgemv
  rw [getElem_cscatterOpt]
  split
  · cases beta with
    | none => simp only [getElem_cgemvNewPairs, Cx.Lemmas.ofPair_toPair]
    | some β =>
      simp only [getElem_cgemvNewPairs, Cx.Lemmas.ofPair_muladd, Cx.Lemmas.ofPair_toPair]
  · rfl

end Gemv

section Gemm

variable {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk} [KernelOps R]
  [ComplexPairArith R K]

/-- The entries of the fresh batched product, on pairs. -/
theorem getElem_cgemmNewPairs {an bn : Nat} (conjA conjB : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (tb : FinHTuple bs) (ti : FinHTuple is) (tj : FinHTuple js) :
    (cgemmNewPairs (R := R) conjA conjB alpha A amap B bmap)[IndexType.toFin (tb.prod (ti.prod tj))]
      = Cx.toPair (cgemmEntry conjA conjB alpha A amap B bmap tb ti tj) := by
  unfold cgemmNewPairs cgemmEntry
  refine (ElemKernel.Lemmas.getElem_runArr (cgemmK conjA conjB) _ _ (Fin (bs.prod (is.prod js)).numel)
    (IndexType.toFin (tb.prod (ti.prod tj)))).trans ?_
  refine (Cx.Internal.cgemmK_evalAt conjA conjB is.numel js.numel ks.numel _ _ _
    (IndexType.toFin (tb.prod (ti.prod tj))).val _).trans ?_
  -- the row-major position of the entry, and its three indices from it
  have hi' := (IndexType.toFin ti).isLt
  have hj' := (IndexType.toFin tj).isLt
  have hg : (IndexType.toFin (tb.prod (ti.prod tj))).val
      = (IndexType.toFin tj).val + js.numel * ((IndexType.toFin ti).val + is.numel * (IndexType.toFin tb).val) := by
    rw [Axes.Lemmas.toFin_prod, Axes.Lemmas.toFin_prod]
    show _ + is.numel * js.numel * _ = _
    ring
  have hJ : 0 < js.numel := by omega
  have hI : 0 < is.numel := by omega
  have d3 : (IndexType.toFin (tb.prod (ti.prod tj))).val % js.numel = (IndexType.toFin tj).val := by
    rw [hg, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hj']
  have dq : (IndexType.toFin (tb.prod (ti.prod tj))).val / js.numel
      = (IndexType.toFin ti).val + is.numel * (IndexType.toFin tb).val := by
    rw [hg, Nat.add_mul_div_left _ _ hJ, Nat.div_eq_of_lt hj', Nat.zero_add]
  have d2 : (IndexType.toFin (tb.prod (ti.prod tj))).val / js.numel % is.numel = (IndexType.toFin ti).val := by
    rw [dq, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi']
  have d1 : (IndexType.toFin (tb.prod (ti.prod tj))).val / (is.numel * js.numel) = (IndexType.toFin tb).val := by
    rw [Nat.mul_comm is.numel, ← Nat.div_div_eq_div_mul, dq, Nat.add_mul_div_left _ _ hI, Nat.div_eq_of_lt hi',
      Nat.zero_add]
  rw [d1, d2, d3, Cx.Lemmas.toPair_mul]
  congr 1
  refine Cx.Internal.mulSum_eq_toPair_foldl ks.numel _ _ _ _ fun k hk => ⟨?_, ?_⟩
  · have pa : (IndexType.toFin tb).val * (is.numel * ks.numel) + (IndexType.toFin ti).val * ks.numel + k
        = (IndexType.toFin (tb.prod (ti.prod (IndexType.fromFin (I := FinHTuple ks) ⟨k, hk⟩)))).val := by
      rw [Axes.Lemmas.toFin_prod, Axes.Lemmas.toFin_prod, IndexType.toFin_fromFin]
      show _ = _ + is.numel * ks.numel * _
      ring
    rw [Cx.Lemmas.toPair_starIf, ← atLayout_toPairs, ← Cx.Internal.read_gather, pa]
  · have pb : (IndexType.toFin tb).val * (ks.numel * js.numel) + k * js.numel + (IndexType.toFin tj).val
        = (IndexType.toFin (tb.prod ((IndexType.fromFin (I := FinHTuple ks) ⟨k, hk⟩).prod tj))).val := by
      rw [Axes.Lemmas.toFin_prod, Axes.Lemmas.toFin_prod, IndexType.toFin_fromFin]
      show _ = _ + ks.numel * js.numel * _
      ring
    rw [Cx.Lemmas.toPair_starIf, ← atLayout_toPairs, ← Cx.Internal.read_gather, pb]

/-- **The entries of `cgemmNew`, in every model**: the entry at the row-major position of `(b, i, j)` is
`cgemmEntry`, `alpha` times the left fold of `op(A[amap (b, i, k)]) * op(B[bmap (b, k, j)])` over `k`. -/
theorem getElem_cgemmNew {an bn : Nat} (conjA conjB : Bool) (alpha : K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (tb : FinHTuple bs) (ti : FinHTuple is) (tj : FinHTuple js) :
    (cgemmNew conjA conjB alpha A amap B bmap)[IndexType.toFin (tb.prod (ti.prod tj))]
      = cgemmEntry conjA conjB alpha A amap B bmap tb ti tj := by
  unfold cgemmNew
  rw [Cx.Lemmas.getElem_ofPairs, getElem_cgemmNewPairs, Cx.Lemmas.ofPair_toPair]

open Classical in
/-- **Every entry of `cgemm`, in every model**: inside the range of the layout of `C` the entry `cgemmEntry` of
the product for the index `(b, i, j)` that goes to `idx`, plus `β * C[idx]` when `beta = some β`; outside it
`C[idx]`. -/
theorem getElem_cgemm {an bn cn : Nat} (conjA conjB : Bool) (alpha : K) (beta : Option K) (A : Tensor K (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor K (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : Tensor K (Fin cn))
    (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hc : cmap.Injective) (idx : Nat) (hidx : idx < cn) :
    (cgemm conjA conjB alpha beta A amap B bmap C cmap hc)[idx]
    =
    if h : idx ∈ cmap.rangeNat then
      match beta with
      | some β =>
        cgemmEntry conjA conjB alpha A amap B bmap
            (FinHTuple.prodEquiv bs (is.prod js) (cmap.rangeNatInv idx h)).1
            (FinHTuple.prodEquiv is js (FinHTuple.prodEquiv bs (is.prod js) (cmap.rangeNatInv idx h)).2).1
            (FinHTuple.prodEquiv is js (FinHTuple.prodEquiv bs (is.prod js) (cmap.rangeNatInv idx h)).2).2
          + β * C[idx]
      | none =>
        cgemmEntry conjA conjB alpha A amap B bmap
          (FinHTuple.prodEquiv bs (is.prod js) (cmap.rangeNatInv idx h)).1
          (FinHTuple.prodEquiv is js (FinHTuple.prodEquiv bs (is.prod js) (cmap.rangeNatInv idx h)).2).1
          (FinHTuple.prodEquiv is js (FinHTuple.prodEquiv bs (is.prod js) (cmap.rangeNatInv idx h)).2).2
    else
      C[idx] := by
  unfold cgemm
  rw [getElem_cscatterOpt]
  split
  · rename_i h
    generalize cmap.rangeNatInv idx h = t
    obtain ⟨⟨tb, tij⟩, rfl⟩ : ∃ p : FinHTuple bs × FinHTuple (is.prod js), t = p.1.prod p.2 :=
      ⟨FinHTuple.prodEquiv _ _ t, ((FinHTuple.prodEquiv _ _).symm_apply_apply t).symm⟩
    obtain ⟨⟨ti, tj⟩, rfl⟩ : ∃ p : FinHTuple is × FinHTuple js, tij = p.1.prod p.2 :=
      ⟨FinHTuple.prodEquiv _ _ tij, ((FinHTuple.prodEquiv _ _).symm_apply_apply tij).symm⟩
    have h1 : FinHTuple.prodEquiv bs (is.prod js) (tb.prod (ti.prod tj)) = (tb, ti.prod tj) :=
      (FinHTuple.prodEquiv bs (is.prod js)).apply_symm_apply (tb, ti.prod tj)
    have h2 : FinHTuple.prodEquiv is js (ti.prod tj) = (ti, tj) :=
      (FinHTuple.prodEquiv is js).apply_symm_apply (ti, tj)
    rw [h1, h2]
    cases beta with
    | none => simp only [getElem_cgemmNewPairs, Cx.Lemmas.ofPair_toPair]
    | some β => simp only [getElem_cgemmNewPairs, Cx.Lemmas.ofPair_muladd, Cx.Lemmas.ofPair_toPair]
  · rfl

end Gemm

section Reduce

variable {q : Rank} {shape : Shape q} [KernelOps R] [ComplexPairArith R K]

/-- **`cdot` computes its specification, in every model**: the left fold from `0` of
`star xs[xmap t] * ys[ymap t]` over the indices in row-major order. -/
theorem cdot_eq_spec {n m : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor K (Fin m))
    (ymap : Layout shape h(m)) : cdot xs xmap ys ymap = cdotSpec xs xmap ys ymap := by
  unfold cdot cdotSpec
  refine Cx.Lemmas.toPair_injective (R := R) ?_
  rw [Cx.Lemmas.toPair_ofPair]
  refine (ElemKernel.Lemmas.getElem_runArr cdotK _ _ (Fin 1) (0 : Fin 1)).trans ?_
  refine (Cx.Internal.cdotK_evalAt shape.numel _ _ _ _).trans ?_
  refine Cx.Internal.mulSum_eq_toPair_foldl shape.numel _ _ _ _ fun k hk => ⟨?_, ?_⟩
  · have h := Cx.Internal.read_gather (Cx.toPairs (R := R) xs) xmap (IndexType.fromFin (I := FinHTuple shape) ⟨k, hk⟩)
    rw [IndexType.toFin_fromFin] at h
    rw [Cx.Lemmas.toPair_star, ← atLayout_toPairs, ← h]
  · have h := Cx.Internal.read_gather (Cx.toPairs (R := R) ys) ymap (IndexType.fromFin (I := FinHTuple shape) ⟨k, hk⟩)
    rw [IndexType.toFin_fromFin] at h
    rw [← atLayout_toPairs, ← h]

/-- **`csum` computes its specification, in every model**: the left fold from `0` of `xs[xmap t]` over the
indices in row-major order. -/
theorem csum_eq_spec {n : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) :
    csum xs xmap = csumSpec xs xmap := by
  unfold csum csumSpec
  refine Cx.Lemmas.toPair_injective (R := R) ?_
  rw [Cx.Lemmas.toPair_ofPair]
  refine (ElemKernel.Lemmas.getElem_runArr csumK _ _ (Fin 1) (0 : Fin 1)).trans ?_
  refine (Cx.Internal.csumK_evalAt shape.numel _ _ _).trans ?_
  refine Cx.Internal.sumN_eq_toPair_foldl shape.numel _ _ fun k hk => ?_
  have h := Cx.Internal.read_gather (Cx.toPairs (R := R) xs) xmap (IndexType.fromFin (I := FinHTuple shape) ⟨k, hk⟩)
  rw [IndexType.toFin_fromFin] at h
  rw [← atLayout_toPairs, ← h]

end Reduce

/-! ### Over `ℂ`: the operations are NumLean's -/

section Exact

variable {Rs Ks : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [HasDefaultFlatRepr ℂ Ks] [ArrayType Ks ℂ] [PairStorage ℝ ℂ Rs Ks] [KernelOps ℝ]
  [TensorRingOps Ks ℂ] [LawfulTensorRingOps Ks ℂ]

section Gemv

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

omit [TensorRingOps Ks ℂ] [LawfulTensorRingOps Ks ℂ] [PairStorage ℝ ℂ Rs Ks] [KernelOps ℝ] [SmallTensorOps ℝ Rt]
  [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] in
/-- Over `ℂ` the specification of an entry of the matrix-vector product is the sum over the columns. -/
theorem cgemvEntry_eq_sum {an xn : Nat} (conjA : Bool) (alpha : ℂ) (A : Tensor ℂ (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor ℂ (Fin xn)) (xmap : Layout cols h(xn))
    (i : FinHTuple rows) :
    cgemvEntry conjA alpha A amap x xmap i
      = alpha * ∑ j : FinHTuple cols, starIf conjA (A.atLayout amap (i.prod j)) * x.atLayout xmap j := by
  unfold cgemvEntry
  rw [Cx.Internal.foldl_add_eq_sum]
  exact congrArg (alpha * ·) (IndexType.sum_fromFin (I := FinHTuple cols)
    fun j => starIf conjA (A.atLayout amap (i.prod j)) * x.atLayout xmap j)

/-- **Over `ℂ`, `cgemvNew` is NumLean's `tensorGemvNew`**, for layouts over groups of axes of any rank and
either conjugation flag. -/
theorem cgemvNew_eq_tensorGemvNew {an xn : Nat} (conjA : Bool) (alpha : ℂ) (A : Tensor ℂ (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor ℂ (Fin xn)) (xmap : Layout cols h(xn)) :
    cgemvNew conjA alpha A amap x xmap = TensorRingOps.tensorGemvNew (Ks := Ks) conjA alpha A amap x xmap := by
  refine Tensor.Lemmas.ext fun g => ?_
  obtain ⟨t, rfl⟩ : ∃ t : FinHTuple rows, g = IndexType.toFin t :=
    ⟨IndexType.fromFin g, (IndexType.toFin_fromFin g).symm⟩
  rw [getElem_cgemvNew, TensorRingOps.getElem_tensorGemvNew, cgemvEntry_eq_sum]
  rfl

open Classical in
/-- **Over `ℂ`, `cgemv` is NumLean's `tensorGemv`**, for layouts of any rank, either conjugation flag, and
`beta` given or not. -/
theorem cgemv_eq_tensorGemv {an xn yn : Nat} (conjA : Bool) (alpha : ℂ) (beta : Option ℂ) (A : Tensor ℂ (Fin an))
    (amap : Layout (.prod rows cols) h(an)) (x : Tensor ℂ (Fin xn)) (xmap : Layout cols h(xn))
    (y : Tensor ℂ (Fin yn)) (ymap : Layout rows h(yn)) (hy : ymap.Injective) :
    cgemv conjA alpha beta A amap x xmap y ymap hy
      = TensorRingOps.tensorGemv (Ks := Ks) conjA alpha beta A amap x xmap y ymap hy := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat, getElem_cgemv,
    TensorRingOps.getElem_tensorGemv]
  split
  · cases beta with
    | none => exact cgemvEntry_eq_sum conjA alpha A amap x xmap _
    | some β => exact congrArg (· + β * y[j.val]) (cgemvEntry_eq_sum conjA alpha A amap x xmap _)
  · rfl

end Gemv

section Gemm

variable {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}

omit [TensorRingOps Ks ℂ] [LawfulTensorRingOps Ks ℂ] [PairStorage ℝ ℂ Rs Ks] [KernelOps ℝ] [SmallTensorOps ℝ Rt]
  [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] in
/-- Over `ℂ` the specification of an entry of the batched product is the sum over `k`. -/
theorem cgemmEntry_eq_sum {an bn : Nat} (conjA conjB : Bool) (alpha : ℂ) (A : Tensor ℂ (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor ℂ (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (b : FinHTuple bs) (i : FinHTuple is) (j : FinHTuple js) :
    cgemmEntry conjA conjB alpha A amap B bmap b i j
      = alpha * ∑ k : FinHTuple ks, starIf conjA (A.atLayout amap (b.prod (i.prod k)))
          * starIf conjB (B.atLayout bmap (b.prod (k.prod j))) := by
  unfold cgemmEntry
  rw [Cx.Internal.foldl_add_eq_sum]
  exact congrArg (alpha * ·) (IndexType.sum_fromFin (I := FinHTuple ks)
    fun k => starIf conjA (A.atLayout amap (b.prod (i.prod k))) * starIf conjB (B.atLayout bmap (b.prod (k.prod j))))

/-- **Over `ℂ`, `cgemmNew` is NumLean's `tensorGemmNew`**, for layouts over groups of axes of any rank, any
batch and every pair of conjugation flags. -/
theorem cgemmNew_eq_tensorGemmNew {an bn : Nat} (conjA conjB : Bool) (alpha : ℂ) (A : Tensor ℂ (Fin an))
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor ℂ (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    cgemmNew conjA conjB alpha A amap B bmap
      = TensorRingOps.tensorGemmNew (Ks := Ks) conjA conjB alpha A amap B bmap := by
  refine Tensor.Lemmas.ext fun g => ?_
  obtain ⟨t, rfl⟩ : ∃ t : FinHTuple (bs.prod (is.prod js)), g = IndexType.toFin t :=
    ⟨IndexType.fromFin g, (IndexType.toFin_fromFin g).symm⟩
  obtain ⟨⟨tb, tij⟩, rfl⟩ : ∃ p : FinHTuple bs × FinHTuple (is.prod js), t = p.1.prod p.2 :=
    ⟨FinHTuple.prodEquiv _ _ t, ((FinHTuple.prodEquiv _ _).symm_apply_apply t).symm⟩
  obtain ⟨⟨ti, tj⟩, rfl⟩ : ∃ p : FinHTuple is × FinHTuple js, tij = p.1.prod p.2 :=
    ⟨FinHTuple.prodEquiv _ _ tij, ((FinHTuple.prodEquiv _ _).symm_apply_apply tij).symm⟩
  rw [getElem_cgemmNew, TensorRingOps.getElem_tensorGemmNew, cgemmEntry_eq_sum]
  rfl

open Classical in
/-- **Over `ℂ`, `cgemm` is NumLean's `tensorGemm`**: for layouts over groups of axes of any rank, any batch,
every pair of conjugation flags, and `beta` given or not. -/
theorem cgemm_eq_tensorGemm {an bn cn : Nat} (conjA conjB : Bool) (alpha : ℂ) (beta : Option ℂ)
    (A : Tensor ℂ (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor ℂ (Fin bn))
    (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (C : Tensor ℂ (Fin cn))
    (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hc : cmap.Injective) :
    cgemm conjA conjB alpha beta A amap B bmap C cmap hc
      = TensorRingOps.tensorGemm (Ks := Ks) conjA conjB alpha beta A amap B bmap C cmap hc := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat, getElem_cgemm,
    TensorRingOps.getElem_tensorGemm]
  split
  · rename_i hi
    generalize cmap.rangeNatInv j.val hi = t
    obtain ⟨⟨tb, tij⟩, rfl⟩ : ∃ p : FinHTuple bs × FinHTuple (is.prod js), t = p.1.prod p.2 :=
      ⟨FinHTuple.prodEquiv _ _ t, ((FinHTuple.prodEquiv _ _).symm_apply_apply t).symm⟩
    obtain ⟨⟨ti, tj⟩, rfl⟩ : ∃ p : FinHTuple is × FinHTuple js, tij = p.1.prod p.2 :=
      ⟨FinHTuple.prodEquiv _ _ tij, ((FinHTuple.prodEquiv _ _).symm_apply_apply tij).symm⟩
    have h1 : FinHTuple.prodEquiv bs (is.prod js) (tb.prod (ti.prod tj)) = (tb, ti.prod tj) :=
      (FinHTuple.prodEquiv bs (is.prod js)).apply_symm_apply (tb, ti.prod tj)
    have h2 : FinHTuple.prodEquiv is js (ti.prod tj) = (ti, tj) :=
      (FinHTuple.prodEquiv is js).apply_symm_apply (ti, tj)
    show _ = match FinHTuple.prodEquiv bs (is.prod js) (tb.prod (ti.prod tj)) with
      | (b, ij) => _
    rw [h1]
    show _ = match FinHTuple.prodEquiv is js (ti.prod tj) with
      | (i, j_1) => _
    rw [h2]
    cases beta with
    | none => exact cgemmEntry_eq_sum conjA conjB alpha A amap B bmap tb ti tj
    | some β => exact congrArg (· + β * C[j.val]) (cgemmEntry_eq_sum conjA conjB alpha A amap B bmap tb ti tj)
  · rfl

end Gemm

section Reduce

variable {q : Rank} {shape : Shape q}

/-- **Over `ℂ`, `cdot` is NumLean's `tensorDot`** (the sesquilinear dot product: the first argument is
conjugated), for layouts of any shape. -/
theorem cdot_eq_tensorDot {n m : Nat} (xs : Tensor ℂ (Fin n)) (xmap : Layout shape h(n)) (ys : Tensor ℂ (Fin m))
    (ymap : Layout shape h(m)) :
    cdot xs xmap ys ymap = TensorRingOps.tensorDot (Ks := Ks) xs xmap ys ymap := by
  rw [cdot_eq_spec, TensorRingOps.tensorDot_eq_sum]
  unfold cdotSpec
  rw [Cx.Internal.foldl_add_eq_sum]
  exact IndexType.sum_fromFin (I := FinHTuple shape) fun t => star (xs.atLayout xmap t) * ys.atLayout ymap t

/-- **Over `ℂ`, `csum` is NumLean's `tensorSum`**, for a layout of any shape. -/
theorem csum_eq_tensorSum {n : Nat} (xs : Tensor ℂ (Fin n)) (xmap : Layout shape h(n)) :
    csum xs xmap = TensorRingOps.tensorSum (Ks := Ks) xs xmap := by
  rw [csum_eq_spec, TensorRingOps.tensorSum_eq_sum]
  unfold csumSpec
  rw [Cx.Internal.foldl_add_eq_sum]
  exact IndexType.sum_fromFin (I := FinHTuple shape) fun t => xs.atLayout xmap t

end Reduce

end Exact

end Ops.Internal

end NumLean.KernelLang
