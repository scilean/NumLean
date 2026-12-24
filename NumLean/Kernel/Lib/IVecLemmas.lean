/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.IVec
public import NumLean.Kernel.IR.IntervalLemmas

/-!
# Lemmas about small arrays of integers

* `Lemmas.getFlat_isetc_natCast`: the component of `isetc` at a position;
* `Expr.Lemmas.getFlat_eval_iofFn`: the components of `Expr.iofFn f`;
* `Expr.Lemmas.eval_axisIn`, `eval_extentIn`, `getFlat_eval_axesIn`, `getFlat_eval_extentsIn`: the indices of the work item along
  a group of axes and the extents of these (`@[i[d] < e]` in the notation), component by component.

`Lemmas.mem_icomp` and `Lemmas.mem_isetc` are proof obligations of `Lib.iget` and `Lib.iset` and are in
`Lib/IVec.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor Range

/-- A component of an array with the component `k` replaced. -/
theorem Lemmas.getFlat_isetc_natCast {r : Rank} {s : Shape r} (v : SmallTensor Int s) (k : Nat) (x : Int)
    (j : Fin s.numel) : (isetc v (k : Int) x).getFlat j = if j.val = k then x else v.getFlat j := by
  unfold isetc
  split
  · rw [SmallTensor.Lemmas.getFlat_ofFlat]; rfl
  · rename_i h
    have : j.val ≠ k := fun e => h ⟨Int.natCast_nonneg k, by rw [Int.toNat_natCast, ← e]; exact j.isLt⟩
    simp [this]

namespace Expr.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}

/-- The components of the vector of integers built from `f`. -/
theorem getFlat_eval_iofFn {d : Nat} (f : Fin d → Expr S Γ .int) (c : Ctx R S) (ρ : Env R Γ)
    (j : Fin (h(d) : Shape _).numel) :
    SmallTensor.getFlat ((Expr.iofFn f).eval c ρ : SmallTensor Int h(d)) j = ((f (j.cast (HTuple.Lemmas.numel_leaf d))).eval c ρ : Int) := by
  -- after the first `m` components are set, they are those of `f` and the others are zero
  have key : ∀ (m : Nat) (hm : m ≤ d),
      SmallTensor.getFlat ((Fin.foldl m (fun acc (k : Fin m) =>
          (Lib.isetAt k.val).call (acc, f (k.castLE hm), PUnit.unit)) (.izero : Expr S Γ (.ivec d))).eval c ρ :
          SmallTensor Int h(d)) j =
        if j.val < m then ((f (j.cast (HTuple.Lemmas.numel_leaf d))).eval c ρ : Int) else
          SmallTensor.getFlat ((.izero : Expr S Γ (.ivec d)).eval c ρ : SmallTensor Int h(d)) j := by
    intro m
    induction m with
    | zero => intro _; simp [Fin.foldl_zero]
    | succ m ih =>
      intro hm
      rw [Fin.foldl_succ_last]
      show SmallTensor.getFlat (isetc _ ((m : Nat) : Int) _) j = _
      rw [Lemmas.getFlat_isetc_natCast]
      by_cases h : j.val = m
      · rw [ite_eq_left h, ite_eq_left (by omega)]
        exact congrArg (fun k => ((f k).eval c ρ : Int)) (Fin.ext h.symm)
      · rw [ite_eq_right h]
        refine (ih (by omega)).trans ?_
        by_cases h' : j.val < m
        · rw [ite_eq_left h', ite_eq_left (by omega)]
        · rw [ite_eq_right h', ite_eq_right (by omega)]
  exact (key d (Nat.le_refl d)).trans (ite_eq_left (j.cast (HTuple.Lemmas.numel_leaf d)).isLt)

/-- The index of the work item along the axis `k` of a group of `d` axes from the axis `a` on. -/
theorem eval_axisIn (c : Ctx R S) (ρ : Env R Γ) (r a : Nat) {d k : Nat} (hk : k < d) :
    (Expr.axisIn r a d k : Expr S Γ .int).eval c ρ = ((axisIndex c.odims c.gid r (a + k) : Nat) : Int) := by
  rw [Expr.axisIn, ite_eq_left hk]; rfl

/-- The extent of the axis `k` of a group of `d` axes from the axis `a` on. -/
theorem eval_extentIn (c : Ctx R S) (ρ : Env R Γ) (a : Nat) {d k : Nat} (hk : k < d) :
    (Expr.extentIn a d k : Expr S Γ .int).eval c ρ = (Expr.odim (a + k) : Expr S Γ .int).eval c ρ := by
  rw [Expr.extentIn, ite_eq_left hk]

/-- The indices of the work item along a group of `d` axes from the axis `a` on, as a vector. -/
theorem getFlat_eval_axesIn (c : Ctx R S) (ρ : Env R Γ) (r a d : Nat) (j : Fin (h(d) : Shape _).numel) :
    SmallTensor.getFlat ((Expr.axesIn r a d : Expr S Γ (.ivec d)).eval c ρ : SmallTensor Int h(d)) j =
      ((axisIndex c.odims c.gid r (a + j.val) : Nat) : Int) :=
  (getFlat_eval_iofFn _ c ρ j).trans (eval_axisIn c ρ r a (j.cast (HTuple.Lemmas.numel_leaf d)).isLt)

/-- The extents of a group of `d` axes from the axis `a` on, as a vector. -/
theorem getFlat_eval_extentsIn (c : Ctx R S) (ρ : Env R Γ) (a d : Nat) (j : Fin (h(d) : Shape _).numel) :
    SmallTensor.getFlat ((Expr.extentsIn a d : Expr S Γ (.ivec d)).eval c ρ : SmallTensor Int h(d)) j =
      (Expr.odim (a + j.val) : Expr S Γ .int).eval c ρ :=
  (getFlat_eval_iofFn _ c ρ j).trans (eval_extentIn c ρ a (j.cast (HTuple.Lemmas.numel_leaf d)).isLt)

end Expr.Lemmas

end NumLean.KernelLang
