/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.TensorAlgebraLemmas
public import NumLean.Kernel.Complex.Ops
public import NumLean.Kernel.Complex.ReprLemmas
public import NumLean.Kernel.Run.StoreKernel.RunLemmas
public import NumLean.Kernel.Run.BuffersLemmas

/-!
# Complex operations through NumLean's layouts of any rank: the proofs for the updates in place

The theorems about `cupdFlat`, `cupd`, `caxpy`, `cmul` and `cscal` (`Complex/Ops.lean`), in the namespace
`Ops.Lemmas`; `Complex/OpsLemmas.lean` lists the ones to use.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops.Internal

open NumLean.KernelLang.Ops.Lemmas

open NumLean.Tensor

variable {q : Rank} {shape : Shape q}

section Flat

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- An entry of a tensor of small arrays, read through its view at a position inside it. -/
theorem read_ofTensorArr {m : Nat} {r : Rank} {s : Shape r} (x : Tensor (SmallTensor R s) (Fin m)) (j : Fin m) :
    (AnyBuf.ofTensorArr x).view.read (j.val : Int) = x[j] := by
  rw [BufView.Lemmas.read_natCast _ _ j.isLt]
  exact AnyBuf.Lemmas.view_ofTensorArr_get x j

/-- The complex entry `j` of a flat tensor of reals, read through its view: the pair of the scalars at `2 j`
and `2 j + 1`. -/
theorem readPair_ofTensor {m : Nat} (f : Tensor R (Fin (m * 2))) (j : Fin m) :
    Cx.readPair (AnyBuf.ofTensor f).view (j.val : Int)
      = Cx.mk f[(⟨2 * j.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
          f[(⟨2 * j.val + 1, by have := j.isLt; omega⟩ : Fin (m * 2))] := by
  unfold Cx.readPair
  have h0 := AnyBuf.Lemmas.read_ofTensor f ⟨2 * j.val, by have := j.isLt; omega⟩
  have h1 := AnyBuf.Lemmas.read_ofTensor f ⟨2 * j.val + 1, by have := j.isLt; omega⟩
  have e0 : ((2 * j.val : Nat) : Int) = 2 * (j.val : Int) := by push_cast; rfl
  have e1 : ((2 * j.val + 1 : Nat) : Int) = 2 * (j.val : Int) + 1 := by push_cast; rfl
  rw [e0] at h0
  rw [e1] at h1
  rw [h0, h1]

variable [KernelOps R]

/-- **The scalars of the entry of `cupdFlat` at the position of the work item `i`**: the update of the old
entry with the entry of the operand at the position of the work item in its layout. -/
theorem getElem_cupdFlat_dest (op : Cx.Op) {n m k : Nat} (a : SmallTensor R h(2))
    (P : Tensor (SmallTensor R h(2)) (Fin k)) (xmap : Layout shape h(n)) (ys : Tensor R (Fin (m * 2)))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) (i : Nat) (hi : i < shape.numel) (j : Fin m)
    (hj : (ymap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar = j.val) (c : Fin 2) :
    (cupdFlat op a P xmap ys ymap hymap)[(⟨2 * j.val + c.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
      = SmallTensor.getFlat (s := h(2))
          (op.eval a (Cx.mk ys[(⟨2 * j.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
              ys[(⟨2 * j.val + 1, by have := j.isLt; omega⟩ : Fin (m * 2))])
            (if op.usesX then (AnyBuf.ofTensorArr P).view.read
                (((xmap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar : Nat) : Int)
              else 0)) c := by
  have hd := Cx.Internal.cupdN_destAt op (Layout.grid2 xmap ymap).dims.length a (Layout.ints2 xmap ymap)
    (AnyBuf.ofTensor ys).view (AnyBuf.ofTensorArr P).view (Layout.grid2 xmap ymap) i 0
  have hv := Cx.Internal.cupdN_valAt op (Layout.grid2 xmap ymap).dims.length a (Layout.ints2 xmap ymap)
    (AnyBuf.ofTensor ys).view (AnyBuf.ofTensorArr P).view (Layout.grid2 xmap ymap) i 0
  rw [Layout.Lemmas.posN_ints2_y xmap ymap i hi, hj] at hd
  rw [Layout.Lemmas.posN_ints2_y xmap ymap i hi, Layout.Lemmas.posN_ints2_x xmap ymap i hi, hj, readPair_ofTensor] at hv
  unfold cupdFlat
  refine (StoreKernel.Lemmas.getElem_runInPlace (cupdN op (Layout.grid2 xmap ymap).dims.length) _
    (AnyBuf.ofTensor ys, (AnyBuf.ofTensorArr P, ())) (Layout.grid2 xmap ymap) .here _ _
    ⟨2 * j.val + c.val, show 2 * j.val + c.val < m * 2 by have := j.isLt; have := c.isLt; omega⟩).trans ?_
  have hin : Stores.InB (m * 2) (((Ty.vec 2).outWidth : Int) *
      (cupdN op (Layout.grid2 xmap ymap).dims.length).destAt (a, Env.ints (Layout.ints2 xmap ymap) _)
        ((AnyBuf.ofTensor ys).view, ((AnyBuf.ofTensorArr P).view, ())) (Layout.grid2 xmap ymap) i 0 + (c.val : Int)) := by
    rw [hd]
    have := j.isLt
    have := c.isLt
    constructor <;> simp [Ty.outWidth] <;> omega
  have key := StoreKernel.Lemmas.evalSeq_destW (cupdN op (Layout.grid2 xmap ymap).dims.length)
    (a, Env.ints (Layout.ints2 xmap ymap) _) ((AnyBuf.ofTensor ys).view, ((AnyBuf.ofTensorArr P).view, ()))
    (Layout.grid2 xmap ymap) (m * 2)
    (Cx.Internal.cupdN_independent op _ a _ _ _ (Layout.grid2 xmap ymap) (m * 2) (Layout.Lemmas.posN_ints2_y_inj xmap ymap hymap))
    (initFn ys) (i := i) (s := 0) (c := c.val) hi Nat.one_pos c.isLt hin
  have e : ((((Ty.vec 2).outWidth : Int) *
      (cupdN op (Layout.grid2 xmap ymap).dims.length).destAt (a, Env.ints (Layout.ints2 xmap ymap) _)
        ((AnyBuf.ofTensor ys).view, ((AnyBuf.ofTensorArr P).view, ())) (Layout.grid2 xmap ymap) i 0
          + (c.val : Int)).toNat) = 2 * j.val + c.val := by
    rw [hd]
    simp [Ty.outWidth]
    omega
  rw [e, hv] at key
  refine key.trans ?_
  simp [Ty.scalar, c.isLt, HTuple.numel]

/-- **A scalar of `cupdFlat` outside the destination layout is the scalar of `ys`.** -/
theorem getElem_cupdFlat_other (op : Cx.Op) {n m k : Nat} (a : SmallTensor R h(2))
    (P : Tensor (SmallTensor R h(2)) (Fin k)) (xmap : Layout shape h(n)) (ys : Tensor R (Fin (m * 2)))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) (j : Fin m)
    (hno : ∀ (i : Nat) (hi : i < shape.numel),
      (ymap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar ≠ j.val) (c : Fin 2) :
    (cupdFlat op a P xmap ys ymap hymap)[(⟨2 * j.val + c.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
      = ys[(⟨2 * j.val + c.val, by have := j.isLt; omega⟩ : Fin (m * 2))] := by
  unfold cupdFlat
  refine (StoreKernel.Lemmas.getElem_runInPlace (cupdN op (Layout.grid2 xmap ymap).dims.length) _
    (AnyBuf.ofTensor ys, (AnyBuf.ofTensorArr P, ())) (Layout.grid2 xmap ymap) .here _ _
    ⟨2 * j.val + c.val, show 2 * j.val + c.val < m * 2 by have := j.isLt; have := c.isLt; omega⟩).trans ?_
  refine (StoreKernel.Lemmas.evalSeq_untouchedW (cupdN op (Layout.grid2 xmap ymap).dims.length)
    (a, Env.ints (Layout.ints2 xmap ymap) _) ((AnyBuf.ofTensor ys).view, ((AnyBuf.ofTensorArr P).view, ()))
    (Layout.grid2 xmap ymap) (m * 2) (initFn ys) (2 * j.val + c.val) fun g s c' hg _ hc' => ?_).trans
      (Lemmas.initFn_fin ys ⟨2 * j.val + c.val, by have := j.isLt; have := c.isLt; omega⟩)
  have hd := Cx.Internal.cupdN_destAt op (Layout.grid2 xmap ymap).dims.length a (Layout.ints2 xmap ymap)
    (AnyBuf.ofTensor ys).view (AnyBuf.ofTensorArr P).view (Layout.grid2 xmap ymap) g s
  rw [Layout.Lemmas.posN_ints2_y xmap ymap g hg] at hd
  rw [hd]
  intro he
  have hc : c.val < 2 := c.isLt
  have hc'' : c' < 2 := hc'
  simp [Ty.outWidth] at he
  exact hno g hg (by omega)

end Flat

section Scalar

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]

/-- An entry of a complex tensor, read as a pair through the view of its tensor of pairs. -/
theorem read_toPairs {n : Nat} (xs : Tensor K (Fin n)) (j : Fin n) :
    (AnyBuf.ofTensorArr (Cx.toPairs (R := R) xs)).view.read (j.val : Int) = Cx.toPair xs[j] := by
  rw [read_ofTensorArr, Cx.Lemmas.getElem_toPairs]

/-- An update that does not read its operand gives the same for every operand. -/
theorem eval_of_not_usesX (op : Cx.Op) (h : op.usesX = false) (a y x x' : SmallTensor R h(2)) :
    op.eval a y x = op.eval a y x' := by
  cases op <;> first | rfl | cases h

variable [KernelOps R]

/-- **The entry of `cupd` at the position of the work item `i`**, as the complex scalar of the update on
pairs. -/
theorem getElem_cupd_dest (op : Cx.Op) {n m k : Nat} (a : K) (P : Tensor (SmallTensor R h(2)) (Fin k))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective)
    (i : Nat) (hi : i < shape.numel) (j : Fin m)
    (hj : (ymap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar = j.val) :
    (cupd op a P xmap ys ymap hymap)[j]
      = Cx.ofPair (op.eval (Cx.toPair a) (Cx.toPair ys[j])
          (if op.usesX then (AnyBuf.ofTensorArr P).view.read
              (((xmap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar : Nat) : Int)
            else 0)) := by
  unfold cupd
  rw [Cx.Lemmas.getElem_ofFlatPairs]
  congr 1
  have h0 := getElem_cupdFlat_dest op (Cx.toPair a) P xmap (Cx.flatPairs (R := R) ys) ymap hymap i hi j hj
    ⟨0, by decide⟩
  have h1 := getElem_cupdFlat_dest op (Cx.toPair a) P xmap (Cx.flatPairs (R := R) ys) ymap hymap i hi j hj
    ⟨1, by decide⟩
  rw [Cx.Lemmas.flatPairs_pair] at h0 h1
  exact Cx.Lemmas.ext ((Cx.Lemmas.re_mk _ _).trans h0) ((Cx.Lemmas.im_mk _ _).trans h1)

/-- **An entry of `cupd` outside the destination layout is the entry of `ys`.** -/
theorem getElem_cupd_other (op : Cx.Op) {n m k : Nat} (a : K) (P : Tensor (SmallTensor R h(2)) (Fin k))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective)
    (j : Fin m)
    (hno : ∀ (i : Nat) (hi : i < shape.numel),
      (ymap.eval (IndexType.fromFin (I := FinHTuple shape) ⟨i, hi⟩).val).toScalar ≠ j.val) :
    (cupd op a P xmap ys ymap hymap)[j] = ys[j] := by
  unfold cupd
  rw [Cx.Lemmas.getElem_ofFlatPairs]
  have h0 := getElem_cupdFlat_other op (Cx.toPair a) P xmap (Cx.flatPairs (R := R) ys) ymap hymap j hno
    ⟨0, by decide⟩
  have h1 := getElem_cupdFlat_other op (Cx.toPair a) P xmap (Cx.flatPairs (R := R) ys) ymap hymap j hno
    ⟨1, by decide⟩
  have e : Cx.mk
      (cupdFlat op (Cx.toPair a) P xmap (Cx.flatPairs (R := R) ys) ymap hymap)[(⟨2 * j.val, by have := j.isLt; omega⟩ : Fin (m * 2))]
      (cupdFlat op (Cx.toPair a) P xmap (Cx.flatPairs (R := R) ys) ymap hymap)[(⟨2 * j.val + 1, by have := j.isLt; omega⟩ : Fin (m * 2))]
      = Cx.toPair ys[j] := by
    rw [← Cx.Lemmas.flatPairs_pair (R := R) ys j]
    exact congrArg₂ Cx.mk h0 h1
  rw [e, Cx.Lemmas.ofPair_toPair]

open Classical in
/-- **Every entry of `cupd`**, for an operand `P` of the size of its layout: inside the range of the destination
layout the complex scalar of the update on pairs, for the index `t` that goes to `idx`; outside it `ys[idx]`. In
every model. -/
theorem getElem_cupd (op : Cx.Op) {n m : Nat} (a : K) (P : Tensor (SmallTensor R h(2)) (Fin n))
    (xmap : Layout shape h(n)) (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective)
    (idx : Nat) (hidx : idx < m) :
    (cupd op a P xmap ys ymap hymap)[idx]
    =
    if hi : idx ∈ ymap.rangeNat then
      Cx.ofPair (op.eval (Cx.toPair a) (Cx.toPair ys[idx])
        (if op.usesX then P[(⟨(xmap.eval (ymap.rangeNatInv idx hi).val).toScalar,
            FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ (ymap.rangeNatInv idx hi).isLt⟩ : Fin n)]
          else 0))
    else
      ys[idx] := by
  split
  · rename_i hi
    have hspec : (ymap.eval (ymap.rangeNatInv idx hi).val).toScalar = idx := Classical.choose_spec hi
    have hft : IndexType.fromFin (I := FinHTuple shape) (IndexType.toFin (ymap.rangeNatInv idx hi))
        = ymap.rangeNatInv idx hi := IndexType.fromFin_toFin _
    have hsp' := hspec
    rw [← hft] at hsp'
    have key := getElem_cupd_dest op a P xmap ys ymap hymap _ (IndexType.toFin (ymap.rangeNatInv idx hi)).isLt
      ⟨idx, hidx⟩ hsp'
    rw [hft] at key
    rw [← Tensor.Lemmas.getElem_fin_eq_getElem_nat _ ⟨idx, hidx⟩, key]
    congr 2
    split
    · exact read_ofTensorArr P ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ (ymap.rangeNatInv idx hi).isLt⟩
    · rfl
  · rename_i hi
    rw [← Tensor.Lemmas.getElem_fin_eq_getElem_nat _ ⟨idx, hidx⟩]
    refine getElem_cupd_other op a P xmap ys ymap hymap ⟨idx, hidx⟩ fun i hil he => hi ?_
    exact ⟨IndexType.fromFin (I := FinHTuple shape) ⟨i, hil⟩, he⟩

open Classical in
/-- **Every entry of `cupd` for an update that does not read its operand** (`scal`): the operand may have any
length. -/
theorem getElem_cupd_noX (op : Cx.Op) (hop : op.usesX = false) {n m k : Nat} (a : K)
    (P : Tensor (SmallTensor R h(2)) (Fin k)) (xmap : Layout shape h(n)) (ys : Tensor K (Fin m))
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) (idx : Nat) (hidx : idx < m) :
    (cupd op a P xmap ys ymap hymap)[idx]
    =
    if _hi : idx ∈ ymap.rangeNat then Cx.ofPair (op.eval (Cx.toPair a) (Cx.toPair ys[idx]) 0) else ys[idx] := by
  split
  · rename_i hi
    have hspec : (ymap.eval (ymap.rangeNatInv idx hi).val).toScalar = idx := Classical.choose_spec hi
    have hft : IndexType.fromFin (I := FinHTuple shape) (IndexType.toFin (ymap.rangeNatInv idx hi))
        = ymap.rangeNatInv idx hi := IndexType.fromFin_toFin _
    have hsp' := hspec
    rw [← hft] at hsp'
    have key := getElem_cupd_dest op a P xmap ys ymap hymap _ (IndexType.toFin (ymap.rangeNatInv idx hi)).isLt
      ⟨idx, hidx⟩ hsp'
    rw [← Tensor.Lemmas.getElem_fin_eq_getElem_nat _ ⟨idx, hidx⟩, key]
    simp only [hop, Bool.false_eq_true, ite_false]
    rfl
  · rename_i hi
    rw [← Tensor.Lemmas.getElem_fin_eq_getElem_nat _ ⟨idx, hidx⟩]
    refine getElem_cupd_other op a P xmap ys ymap hymap ⟨idx, hidx⟩ fun i hil he => hi ?_
    exact ⟨IndexType.fromFin (I := FinHTuple shape) ⟨i, hil⟩, he⟩

/-! ### `caxpy`, `cmul`, `cscal` -/

section Arith

variable [ComplexPairArith R K]

open Classical in
/-- **Every entry of `caxpy`, in the form of NumLean's `getElem_tensorAxpy`**: inside the range of the
destination layout `ys[idx] + a * xs[xmap t]` for the index `t` that goes to `idx`, outside it `ys[idx]`. For
every complex scalar that computes on pairs, floats included. -/
theorem getElem_caxpy {n m : Nat} (a : K) (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) (idx : Nat) (hidx : idx < m) :
    (caxpy a xs xmap ys ymap hymap)[idx]
    =
    if hi : idx ∈ ymap.rangeNat then
      ys[idx] + a * (xs[xmap (ymap.rangeNatInv idx hi).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _
        (ymap.rangeNatInv idx hi).isLt))
    else
      ys[idx] := by
  unfold caxpy
  rw [getElem_cupd]
  split
  · simp only [Cx.Op.eval, Cx.Op.usesX, ite_true]
    rw [Cx.Lemmas.getElem_toPairs, Cx.Lemmas.ofPair_muladd, Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair,
      Cx.Lemmas.ofPair_toPair, Tensor.Lemmas.getElem_fin_eq_getElem_nat]
    rfl
  · rfl

open Classical in
/-- **Every entry of `cmul`, in the form of NumLean's `getElem_tensorMul`.** -/
theorem getElem_cmul {n m : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) (idx : Nat) (hidx : idx < m) :
    (cmul xs xmap ys ymap hymap)[idx]
    =
    if hi : idx ∈ ymap.rangeNat then
      ys[idx] * (xs[xmap (ymap.rangeNatInv idx hi).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _
        (ymap.rangeNatInv idx hi).isLt))
    else
      ys[idx] := by
  unfold cmul
  rw [getElem_cupd]
  split
  · simp only [Cx.Op.eval, Cx.Op.usesX, ite_true]
    rw [Cx.Lemmas.getElem_toPairs, Cx.Lemmas.ofPair_mul, Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair,
      Tensor.Lemmas.getElem_fin_eq_getElem_nat]
    rfl
  · rfl

open Classical in
/-- **Every entry of `cscal`, in the form of NumLean's `getElem_tensorScal`.** -/
theorem getElem_cscal {n : Nat} (a : K) (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (hxmap : xmap.Injective) (idx : Nat) (hidx : idx < n) :
    (cscal a xs xmap hxmap)[idx] = if _hi : idx ∈ xmap.rangeNat then a * xs[idx] else xs[idx] := by
  unfold cscal
  rw [getElem_cupd_noX _ rfl]
  split
  · simp only [Cx.Op.eval]
    rw [Cx.Lemmas.ofPair_mul, Cx.Lemmas.ofPair_toPair, Cx.Lemmas.ofPair_toPair]
  · rfl

/-- **`caxpy` computes the `Vector` specification of `tensorAxpy`**, for every complex scalar that computes on
pairs, floats included: the law `LawfulTensorRingOps.toVector_tensorAxpy` of an instance whose `tensorAxpy` is
`caxpy`. -/
theorem toVector_caxpy {n m : Nat} (a : K) (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    (caxpy a xs xmap ys ymap hymap).toVector = Vector.tensorAxpy a xs.toVector xmap ys.toVector ymap hymap := by
  refine Vector.ext fun i hi => ?_
  rw [← Tensor.Lemmas.getElem_nat_eq_getElem_toVector _ i hi, getElem_caxpy, Vector.getElem_tensorAxpy]
  simp only [Tensor.Lemmas.getElem_nat_eq_getElem_toVector, HTuple.Lemmas.getElem_leaf]

/-- **`cmul` computes the `Vector` specification of `tensorMul`**, for every complex scalar that computes on
pairs. -/
theorem toVector_cmul {n m : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    (cmul xs xmap ys ymap hymap).toVector = Vector.tensorMul xs.toVector xmap ys.toVector ymap hymap := by
  refine Vector.ext fun i hi => ?_
  rw [← Tensor.Lemmas.getElem_nat_eq_getElem_toVector _ i hi, getElem_cmul, Vector.getElem_tensorMul]
  simp only [Tensor.Lemmas.getElem_nat_eq_getElem_toVector, HTuple.Lemmas.getElem_leaf]

/-- **`cscal` computes the `Vector` specification of `tensorScal`**, for every complex scalar that computes on
pairs. -/
theorem toVector_cscal {n : Nat} (a : K) (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (hxmap : xmap.Injective) :
    (cscal a xs xmap hxmap).toVector = Vector.tensorScal a xs.toVector xmap hxmap := by
  refine Vector.ext fun i hi => ?_
  rw [← Tensor.Lemmas.getElem_nat_eq_getElem_toVector _ i hi, getElem_cscal, Vector.getElem_tensorScal]
  simp only [Tensor.Lemmas.getElem_nat_eq_getElem_toVector]

variable [TensorRingOps Ks K] [LawfulTensorRingOps Ks K]

/-- **`caxpy` is NumLean's `tensorAxpy`**, for layouts of any shape and every complex scalar that computes on
pairs: over `ℂ`, and bit for bit on `Complex64` and `Complex32` (the kernel does the operations of the complex
scalar in the same order; nothing is fused). -/
theorem caxpy_eq_tensorAxpy {n m : Nat} (a : K) (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    caxpy a xs xmap ys ymap hymap = TensorRingOps.tensorAxpy (Ks := Ks) a xs xmap ys ymap hymap := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat, getElem_caxpy,
    TensorRingOps.getElem_tensorAxpy]

/-- **`cmul` is NumLean's `tensorMul`**, for every complex scalar that computes on pairs. -/
theorem cmul_eq_tensorMul {n m : Nat} (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    cmul xs xmap ys ymap hymap = TensorRingOps.tensorMul (Ks := Ks) xs xmap ys ymap hymap := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat, getElem_cmul,
    TensorRingOps.getElem_tensorMul]

/-- **`cscal` is NumLean's `tensorScal`**, for every complex scalar that computes on pairs. -/
theorem cscal_eq_tensorScal {n : Nat} (a : K) (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (hxmap : xmap.Injective) :
    cscal a xs xmap hxmap = TensorRingOps.tensorScal (Ks := Ks) a xs xmap hxmap := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat, getElem_cscal,
    TensorRingOps.getElem_tensorScal]

end Arith

end Scalar

end NumLean.KernelLang.Ops.Internal
