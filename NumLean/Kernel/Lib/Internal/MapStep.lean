module

public import NumLean.Kernel.Lib.MapStep
public import NumLean.Kernel.Run.StoreKernel.RunLemmas
public import NumLean.Kernel.Run.StoreKernelLemmas
public import NumLean.Kernel.Run.BuffersLemmas
public import NumLean.Kernel.Run.TensorLemmas

/-!
# One operation of an element-wise map: the proofs

The theorems about the step kernels of `Lib/MapStep.lean`, listed in `Lib/MapStepLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace MapStep.Lemmas

variable (c : Code) (od oa ob : Int) (s : R) (D A B : BufView R .real) (n : Grid)

/-- A work item of a step has one slot. -/
theorem countAt : (mapStepK c).countAt (R := R) (od, (oa, (ob, (s, ())))) (D, (A, (B, ()))) n i = 1 := by
  simp [mapStepK, StoreKernel.countAt, Body.eval, Expr.eval]

/-- The work item `i` of a step stores to `od + i`. -/
theorem destAt (i t : Nat) :
    (mapStepK c).destAt (R := R) (od, (oa, (ob, (s, ())))) (D, (A, (B, ()))) n i t = od + (i : Int) := by
  simp [mapStepK, StoreKernel.destAt, sctx, Body.eval, Expr.eval, Env.get, IBin.eval]

/-- The expression of an operand evaluates to its value. -/
theorem srcExpr_eval (src : Src) (i t : Nat) :
    (srcExpr src).eval (sctx (R := R) (od, (oa, (ob, (s, ())))) (D, (A, (B, ()))) n i t (od + (i : Int))) ()
      = srcVal D A B od oa ob s i src := by
  cases src <;> simp [srcExpr, srcVal, sctx, Expr.eval, Env.get, IBin.eval, Bufs.get]

/-- **What the work item `i` of a step stores**: the operation of the code on the values of its operands. -/
theorem valAt (i t : Nat) :
    (mapStepK c).valAt (R := R) (od, (oa, (ob, (s, ())))) (D, (A, (B, ()))) n i t
      = c.eval (srcVal D A B od oa ob s i) := by
  cases c with
  | bin op l r =>
    cases l <;> cases r <;>
      simp [mapStepK, StoreKernel.valAt, valExpr, srcExpr, srcVal, Code.eval, sctx, Body.eval, Expr.eval, Env.get,
        IBin.eval, Bufs.get]
  | un op l =>
    cases l <;>
      simp [mapStepK, StoreKernel.valAt, valExpr, srcExpr, srcVal, Code.eval, sctx, Body.eval, Expr.eval, Env.get,
        IBin.eval, Bufs.get]

/-- **A step is independent**: the work items store to different places. -/
theorem independent (m : Nat) :
    (mapStepK c).Independent (R := R) (od, (oa, (ob, (s, ())))) (D, (A, (B, ()))) n m := by
  refine StoreKernel.Lemmas.independent_of_inj _ _ _ _ _ fun i t i' t' _ ht _ ht' _ he => ?_
  rw [countAt] at ht ht'
  rw [destAt, destAt] at he
  exact ⟨by omega, by omega⟩

/-- The expression of an operand loads the output only at the destination. -/
theorem srcExpr_loads (src : Src) (cx : Ctx R (ssig sig)) :
    (srcExpr src).Loads (fun {_} b p => b.idx = 0 → p = cx.params.2.1) cx () := by
  cases src <;> simp [srcExpr, Expr.Loads, Expr.eval, Var.idx, Env.get]

/-- **A step may store into the buffer `D` it reads**: a work item loads `D` only at its destination. -/
theorem inPlace (m : Nat) :
    (mapStepK c).InPlace (R := R) (od, (oa, (ob, (s, ())))) (D, (A, (B, ()))) n m 0 := by
  refine StoreKernel.Lemmas.inPlace_of_own _ _ _ _ _ _ (fun _ => trivial) (fun cx => ?_) (fun cx => ?_)
  · simp [mapStepK, Body.Loads, Expr.Loads]
  · cases c with
    | bin op l r => exact ⟨srcExpr_loads l cx, srcExpr_loads r cx⟩
    | un op l => exact srcExpr_loads l cx

end MapStep.Lemmas

namespace MapStep.Lemmas

variable {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- **An entry of the output of a launch of a step over `e` work items**, from the output `D` itself: the entry
`p` with `od ≤ p < od + e` is the operation of the code on the operands of the work item `p - od`; the others are
the entries of `D`. -/
theorem getElem_evalTensorAt (c : Code) (od oa ob : Int) (s : R) {m na nb : Nat} (D : R^[m]) (A : R^[na])
    (B : R^[nb]) (e : Nat) (p : Fin m) :
    ((mapStepK c).toKernel.evalTensorAt (od, (oa, (ob, (s, ()))))
        (AnyBuf.ofTensor D, (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ()))) [e] 0 D)[p]
      = if od ≤ (p.val : Int) ∧ (p.val : Int) < od + e then
          c.eval (srcVal (AnyBuf.ofTensor D).view (AnyBuf.ofTensor A).view (AnyBuf.ofTensor B).view od oa ob s
            ((p.val : Int) - od).toNat)
        else D[p] := by
  refine (Kernel.Lemmas.getElem_evalTensorAt _ _ _ _ _ _ _).trans ?_
  have hst := StoreKernel.Lemmas.outStores_toKernel (mapStepK c) (R := R) (od, (oa, (ob, (s, ()))))
    ((AnyBuf.ofTensor D).view, ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor B).view, ()))) (e : Grid)
  refine (congrArg (fun l => Stores.run m l (initFn D) p.val) hst).trans ?_
  show (mapStepK c).evalSeq (od, (oa, (ob, (s, ()))))
    ((AnyBuf.ofTensor D).view, ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor B).view, ()))) (e : Grid) m
    (initFn D) p.val = _
  split
  · next hp =>
    have hi : ((p.val : Int) - od).toNat < e := by omega
    have hd := destAt c od oa ob s (AnyBuf.ofTensor D).view (AnyBuf.ofTensor A).view (AnyBuf.ofTensor B).view
      (e : Grid) ((p.val : Int) - od).toNat 0
    have hdp : od + ((((p.val : Int) - od).toNat : Nat) : Int) = (p.val : Int) := by omega
    rw [hdp] at hd
    have key := StoreKernel.Lemmas.evalSeq_dest (mapStepK c) (od, (oa, (ob, (s, ()))))
      ((AnyBuf.ofTensor D).view, ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor B).view, ()))) (e : Grid) m
      (independent c od oa ob s _ _ _ _ m) (initFn D) (i := ((p.val : Int) - od).toNat) (s := 0) hi
      (by rw [countAt]; omega) (by rw [hd]; exact ⟨Int.natCast_nonneg _, by exact_mod_cast p.isLt⟩)
    rw [hd, valAt] at key
    exact key
  · next hp =>
    refine (StoreKernel.Lemmas.evalSeq_untouched _ _ _ _ _ _ _ fun i t hi ht => ?_).trans (Lemmas.initFn_fin D p)
    rw [destAt]
    intro h
    exact hp ⟨by omega, by simp at hi; omega⟩

end MapStep.Lemmas

end NumLean.KernelLang
