/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Spec.TensorScatterLemmas
public import NumLean.Kernel.Complex.PairLemmas
public import NumLean.Kernel.Complex.ReprLemmas
public import NumLean.Kernel.Host.Complex.ScatterAdd
public import NumLean.Kernel.Host.ScatterAddLemmas

/-!
# The ordered scatter-add of complex scalars, by the real one on their parts: the proofs

Listed in `Host/Complex/ScatterAddLemmas.lean`:

* `Cx.Internal.scatterAddAt_transport`: the fold of a scatter-add into one destination, carried by an additive
  map `φ` of the scalars, is the fold of another scatter-add whose destination condition and contributions are the
  images (the step from the complex scalars to their parts);
* `Cx.Internal.scatterAddAt_untouched`: a destination no index reaches keeps its value;
* `Cx.Internal.toVector_scatterAddVia`: the complex scatter-add by a real one that is the reference is the
  reference;
* `Host.Cx.Internal.tensorScatterAddOpsAuto32_eq`, `…64_eq`: the structures of the host are the instances.
-/

@[expose] public section

namespace NumLean.KernelLang.Cx

open NumLean.Tensor

variable {q : Rank} {shape : Shape q}

/-- The position of an index in a layout read on the part `k`. -/
theorem Internal.partLayout_eval {n : Nat} (l : Layout shape h(n)) (k : Nat) (hk : k < 2) (i : HTuple Nat q) :
    ((partLayout l k hk) i : HTuple Nat .leaf).toScalar = k + (l i : HTuple Nat .leaf).toScalar * 2 := by
  unfold partLayout partMap
  rw [FinHTupleMap.Lemmas.eval_comp]
  generalize l i = x
  cases x
  simp [FinHTupleMap.eval, HTupleMap.eval, HTuple.dot, HTuple.dotWith]

/-- **The fold into one destination, carried by an additive map.** -/
theorem Internal.scatterAddAt_transport {K R : Type} [Add K] [Add R] (φ : K → R) (hφ : ∀ a b, φ (a + b) = φ a + φ b)
    {m n m' n' : Nat} (src : Vector K n) (srcMap : Layout shape h(n)) (dst : Vector K m) (dstMap : Layout shape h(m))
    (sv : Vector R n') (srcMap' : Layout shape h(n')) (dv : Vector R m') (dstMap' : Layout shape h(m'))
    (d : Fin m) (j : Fin m') (h0 : φ dst[d] = dv[j])
    (hd : ∀ i, i ∈ ((0 : HTuple Nat q)...shape) →
      ((dstMap' i : HTuple Nat .leaf).toScalar = j.val ↔ (dstMap i : HTuple Nat .leaf).toScalar = d.val))
    (hs : ∀ i (hi : i ∈ ((0 : HTuple Nat q)...shape)),
      sv[(srcMap' i : HTuple Nat .leaf).toScalar]'(by
        simpa using (NumLean.FinHTupleMap.Lemmas.eval_toScalar_lt_of_mem srcMap') i hi)
        = φ (src[(srcMap i : HTuple Nat .leaf).toScalar]'(by
        simpa using (NumLean.FinHTupleMap.Lemmas.eval_toScalar_lt_of_mem srcMap) i hi))) :
    Vector.tensorScatterAddAt sv srcMap' dv dstMap' j = φ (Vector.tensorScatterAddAt src srcMap dst dstMap d) := by
  unfold Vector.tensorScatterAddAt
  rw [LawfulFold.fold_eq_foldl, LawfulFold.fold_eq_foldl, ← h0]
  generalize dst[d] = v
  induction (NumLean.entries ((0 : HTuple Nat q)...shape)) generalizing v with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [← ih]
    congr 1
    have hdx := hd x.1 x.2
    split_ifs with h1 h2 h2
    · rw [hφ, hs x.1 x.2]
    · exact absurd (hdx.mp h1) h2
    · exact absurd (hdx.mpr h2) h1
    · rfl

/-- **A destination that no index reaches keeps its value.** -/
theorem Internal.scatterAddAt_untouched {R : Type} [Add R] {m n : Nat} (sv : Vector R n) (srcMap : Layout shape h(n))
    (dv : Vector R m) (dstMap : Layout shape h(m)) (j : Fin m)
    (hd : ∀ i, i ∈ ((0 : HTuple Nat q)...shape) → (dstMap i : HTuple Nat .leaf).toScalar ≠ j.val) :
    Vector.tensorScatterAddAt sv srcMap dv dstMap j = dv[j] := by
  unfold Vector.tensorScatterAddAt
  rw [LawfulFold.fold_eq_foldl]
  generalize dv[j] = v
  induction (NumLean.entries ((0 : HTuple Nat q)...shape)) generalizing v with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    split_ifs with h1
    · exact absurd h1 (hd x.1 x.2)
    · exact ih v

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]
  [ComplexPairArith R K]

omit [ComplexPairArith R K] in
/-- An entry of the flat storage of the parts, read through the `Vector`: the part `k` of the entry `j`. -/
theorem Internal.toVector_flatPairs {n : Nat} (x : Tensor K (Fin n)) (j k : Nat) (hj : j < n) (hk : k < 2)
    (h : k + j * 2 < n * 2) :
    (flatPairs (R := R) x).toVector[k + j * 2]
      = if k = 0 then RCOps.re (x.toVector[j]) else RCOps.im (x.toVector[j]) := by
  rw [Tensor.Lemmas.getElem_toVector, Tensor.Lemmas.getElem_toVector]
  split
  · subst_vars
    have := Lemmas.getElem_flatPairs_re (R := R) x ⟨j, hj⟩
    rw [show (⟨2 * j, by omega⟩ : Fin (n * 2)) = ⟨0 + j * 2, h⟩ from Fin.ext (by simp; omega)] at this
    exact this
  · have hk1 : k = 1 := by omega
    subst hk1
    have := Lemmas.getElem_flatPairs_im (R := R) x ⟨j, hj⟩
    rw [show (⟨2 * j + 1, by omega⟩ : Fin (n * 2)) = ⟨1 + j * 2, h⟩ from Fin.ext (by simp; omega)] at this
    exact this

/-- **The complex scatter-add by a real one that is the reference is the reference.** -/
theorem Internal.toVector_scatterAddVia
    (scat : {m n : Nat} → R^[n] → Layout shape h(n) → R^[m] → Layout shape h(m) → R^[m])
    (hscat : ∀ {m n : Nat} (s : R^[n]) (sm : Layout shape h(n)) (d : R^[m]) (dm : Layout shape h(m)),
      (scat s sm d dm).toVector = Vector.tensorScatterAdd s.toVector sm d.toVector dm)
    {m n : Nat} (src : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m))
    (dstMap : Layout shape h(m)) :
    (scatterAddVia (Rs := Rs) scat src srcMap dst dstMap).toVector
      = Vector.tensorScatterAdd src.toVector srcMap dst.toVector dstMap := by
  apply Vector.ext
  intro d hd
  rw [show (Vector.tensorScatterAdd src.toVector srcMap dst.toVector dstMap)[d]
      = (Vector.tensorScatterAdd src.toVector srcMap dst.toVector dstMap)[(⟨d, hd⟩ : Fin m)] from rfl,
    Vector.getElem_tensorScatterAdd, Tensor.Lemmas.getElem_toVector]
  unfold scatterAddVia
  dsimp only
  generalize hS : flatPairs (R := R) src = sF
  generalize hF0 : scat sF (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst) (partLayout dstMap 0 (by decide))
    = f0
  generalize hF1 : scat sF (partLayout srcMap 1 (by decide)) f0 (partLayout dstMap 1 (by decide)) = f1
  change (ofFlatPairs f1 : Tensor K (Fin m))[(⟨d, hd⟩ : Fin m)] = _
  rw [Lemmas.getElem_ofFlatPairs, ← Lemmas.ofPair_toPair (Vector.tensorScatterAddAt src.toVector srcMap dst.toVector
    dstMap ⟨d, hd⟩)]
  congr 1
  show mk _ _ = mk _ _
  have v1 := hscat sF (partLayout srcMap 1 (by decide)) f0 (partLayout dstMap 1 (by decide))
  have v0 := hscat sF (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst) (partLayout dstMap 0 (by decide))
  rw [hF1] at v1
  rw [hF0] at v0
  -- the entries of the flat storages, read through the `Vector`s
  have rd : ∀ (x : R^[m * 2]) (j : Nat) (hj : j < m * 2), x[(⟨j, hj⟩ : Fin (m * 2))] = x.toVector[j] :=
    fun x j hj => (Tensor.Lemmas.getElem_toVector x j hj).symm
  have gi : ∀ (V : _root_.Vector R (m * 2)) (a b : Nat) (ha : a < m * 2) (hb : b < m * 2), a = b → V[a] = V[b] := by
    intro V a b ha hb hab
    subst hab
    rfl
  rw [rd, rd, v1]
  congr 1
  · -- the real part: untouched by the second scatter-add, then the first one carried by `re`
    rw [gi _ _ (0 + d * 2) _ (by omega) (by simp only; omega),
      show (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 1 (by decide)) f0.toVector
          (partLayout dstMap 1 (by decide)))[0 + d * 2]
        = (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 1 (by decide)) f0.toVector
          (partLayout dstMap 1 (by decide)))[(⟨0 + d * 2, by omega⟩ : Fin (m * 2))] from rfl,
      Vector.getElem_tensorScatterAdd,
      Internal.scatterAddAt_untouched _ _ _ _ _ (fun i _ => by rw [Internal.partLayout_eval]; simp only []; omega),
      show f0.toVector[(⟨0 + d * 2, by omega⟩ : Fin (m * 2))] = f0.toVector[0 + d * 2] from rfl, v0,
      show (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst).toVector
          (partLayout dstMap 0 (by decide)))[0 + d * 2]
        = (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst).toVector
          (partLayout dstMap 0 (by decide)))[(⟨0 + d * 2, by omega⟩ : Fin (m * 2))] from rfl,
      Vector.getElem_tensorScatterAdd]
    refine Internal.scatterAddAt_transport RCOps.re ComplexPairArith.re_add _ _ _ _ _ _ _ _ _ _ ?_ ?_ ?_
    · show _ = (flatPairs (R := R) dst).toVector[0 + d * 2]
      rw [Internal.toVector_flatPairs dst d 0 hd (by decide) (by omega)]
      simp only [↓reduceIte]
      rfl
    · intro i _
      rw [Internal.partLayout_eval]
      constructor <;> intro h <;> simp only [] at h ⊢ <;> omega
    · intro i hi
      subst hS
      have hlt : (srcMap i : HTuple Nat .leaf).toScalar < n := by
        simpa using (NumLean.FinHTupleMap.Lemmas.eval_toScalar_lt_of_mem srcMap) i hi
      simp only [Internal.partLayout_eval]
      rw [Internal.toVector_flatPairs src _ 0 hlt (by decide) (by omega)]
      simp only [↓reduceIte]
  · -- the imaginary part: the second scatter-add carried by `im`, from the first one, which leaves the odd entries
    rw [gi _ _ (1 + d * 2) _ (by omega) (by simp only; omega),
      show (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 1 (by decide)) f0.toVector
          (partLayout dstMap 1 (by decide)))[1 + d * 2]
        = (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 1 (by decide)) f0.toVector
          (partLayout dstMap 1 (by decide)))[(⟨1 + d * 2, by omega⟩ : Fin (m * 2))] from rfl,
      Vector.getElem_tensorScatterAdd]
    refine Internal.scatterAddAt_transport RCOps.im ComplexPairArith.im_add _ _ _ _ _ _ _ _ _ _ ?_ ?_ ?_
    · show _ = f0.toVector[1 + d * 2]
      rw [v0, show (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst).toVector
          (partLayout dstMap 0 (by decide)))[1 + d * 2]
        = (Vector.tensorScatterAdd sF.toVector (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst).toVector
          (partLayout dstMap 0 (by decide)))[(⟨1 + d * 2, by omega⟩ : Fin (m * 2))] from rfl,
        Vector.getElem_tensorScatterAdd,
        Internal.scatterAddAt_untouched _ _ _ _ _ (fun i _ => by rw [Internal.partLayout_eval]; simp only []; omega)]
      show _ = (flatPairs (R := R) dst).toVector[1 + d * 2]
      rw [Internal.toVector_flatPairs dst d 1 hd (by decide) (by omega)]
      simp only [Nat.one_ne_zero, ↓reduceIte]
      rfl
    · intro i _
      rw [Internal.partLayout_eval]
      constructor <;> intro h <;> simp only [] at h ⊢ <;> omega
    · intro i hi
      subst hS
      have hlt : (srcMap i : HTuple Nat .leaf).toScalar < n := by
        simpa using (NumLean.FinHTupleMap.Lemmas.eval_toScalar_lt_of_mem srcMap) i hi
      simp only [Internal.partLayout_eval]
      rw [Internal.toVector_flatPairs src _ 1 hlt (by decide) (by omega)]
      simp only [Nat.one_ne_zero, ↓reduceIte]

end NumLean.KernelLang.Cx

namespace NumLean.KernelLang.Host.Cx

open NumLean.Tensor

/-- **The complex dispatch is NumLean's loop.** -/
theorem Internal.scatterAddAuto_eq {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks]
    [PairStorage R K Rs Ks] [ComplexPairArith R K] [KernelOps R] {q : Rank} {shape : Shape q}
    (thr : Nat) {m n : Nat}
    (src : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m)) (dstMap : Layout shape h(m))
    {loop : Tensor K (Fin n) → Layout shape h(n) → Tensor K (Fin m) → Layout shape h(m) → Tensor K (Fin m)}
    (hloop : loop src srcMap dst dstMap = ArrayType.tensorScatterAdd src srcMap dst dstMap) :
    scatterAddAuto (Rs := Rs) thr src srcMap dst dstMap loop = ArrayType.tensorScatterAdd src srcMap dst dstMap := by
  unfold scatterAddAuto
  split
  · exact hloop
  · simp only []
    split
    · apply Tensor.Lemmas.toVector_injective
      rw [KernelLang.Cx.Internal.toVector_scatterAddVia _ (fun s sm d dm => by
          rw [Lemmas.scatterAddAuto_eq, ArrayType.toVector_tensorScatterAdd]),
        ArrayType.toVector_tensorScatterAdd]
    · exact hloop

/-- The ordered scatter-add of `Complex32` of the host is the instance of `Complex32` (the generic instance). -/
theorem Internal.tensorScatterAddOpsAuto32_eq :
    tensorScatterAddOpsAuto32 = instTensorScatterAddOpsBufferComplex32 := by
  unfold tensorScatterAddOpsAuto32
  rw [LoopsC32.scatterAdd_eq]
  congr
  funext r m n shape src srcMap dst dstMap
  split
  · rfl
  · exact Internal.scatterAddAuto_eq 0 src srcMap dst dstMap (by rw [LoopsC32.scatterAdd_eq])

/-- The ordered scatter-add of `Complex64` of the host is the instance of `Complex64` (the generic instance). -/
theorem Internal.tensorScatterAddOpsAuto64_eq :
    tensorScatterAddOpsAuto64 = instTensorScatterAddOpsBufferComplex64 := by
  unfold tensorScatterAddOpsAuto64
  rw [LoopsC64.scatterAdd_eq]
  congr
  funext r m n shape src srcMap dst dstMap
  split
  · rfl
  · exact Internal.scatterAddAuto_eq 0 src srcMap dst dstMap (by rw [LoopsC64.scatterAdd_eq])

end NumLean.KernelLang.Host.Cx
