/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.MatrixLemmas
public import NumLean.Kernel.IR.Index
public import NumLean.Kernel.IR.KFun
public import NumLean.Kernel.IR.Internal.KernelEvalAttr

/-!
# The `kernel_eval` simp set: the evaluation of the IR in a model

What `simp only [kernel_eval]` does to the condition `vcgen` leaves about a kernel (`IR/WPLemmas.lean`): it
evaluates the expressions over the tuple of locals, so that the condition is about values of the model.

* the semantics, unfolded: `Expr.eval`, `Env.get`, `Env.set`, `Vars.vals`, `Bufs.get`, `Expr.loadN`;
* a vector literal `vec(a, b, …)` of 1 to 4 components (`Expr.ofFn1 ![…]`): `eval_vec1` … `eval_vec4`, the small
  vector `SmallTensor.ofFn1 ![…]` of the values;
* the operations: `RBin.eval` and `RUn.eval`; the integer ones as Lean's (`ibin_add`, …, `ibin_min`: `min`); the
  comparisons of integers as `decide` (`cmp_eq`, …) and `Bool.cond_decide`, so that `select(per == 1, …)` is an
  `if`; the literals `litNatVal 0`, `1` and `n ≥ 2` (`litNat_zero`, `litNat_one`, `litNat_ofNat`);
* the vector operations of the kernel as NumLean's: `vzip_add`, `vzip_sub`, `vzip_mul_const` (a real times a
  vector is `a • y`), `vmap_neg` (on vectors `real[m]`);
* the call of a kernel function: `f.spec_apply`, which `kernel_fn` declares and tags.

The set is not `vcgen`'s own (`@[vcgen_simp]`): `vcgen` rewrites with `Sym.simp`, which rejects a lemma whose binder
has a type such as `Env R Γ` (a reducible definition that does not unfold while `Γ` is a variable), so the
evaluation is a `simp only` after `vcgen`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

attribute [kernel_eval] Expr.eval Env.get Env.set Vars.vals Bufs.get Expr.loadN RBin.eval RUn.eval
  Bool.cond_decide

namespace Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}
  (c : Ctx R S) (ρ : Env R Γ)

@[kernel_eval] theorem eval_vec1 (a : Expr S Γ .real) :
    Expr.eval c ρ (Expr.ofFn1 ![a]) = SmallTensor.ofFn1 ![a.eval c ρ] := by
  rw [Expr.Lemmas.eval_ofFn1]; congr 1; funext i; fin_cases i; rfl

@[kernel_eval] theorem eval_vec2 (a b : Expr S Γ .real) :
    Expr.eval c ρ (Expr.ofFn1 ![a, b]) = SmallTensor.ofFn1 ![a.eval c ρ, b.eval c ρ] := by
  rw [Expr.Lemmas.eval_ofFn1]; congr 1; funext i; fin_cases i <;> rfl

@[kernel_eval] theorem eval_vec3 (a b d : Expr S Γ .real) :
    Expr.eval c ρ (Expr.ofFn1 ![a, b, d]) = SmallTensor.ofFn1 ![a.eval c ρ, b.eval c ρ, d.eval c ρ] := by
  rw [Expr.Lemmas.eval_ofFn1]; congr 1; funext i; fin_cases i <;> rfl

@[kernel_eval] theorem eval_vec4 (a b d e : Expr S Γ .real) :
    Expr.eval c ρ (Expr.ofFn1 ![a, b, d, e]) =
      SmallTensor.ofFn1 ![a.eval c ρ, b.eval c ρ, d.eval c ρ, e.eval c ρ] := by
  rw [Expr.Lemmas.eval_ofFn1]; congr 1; funext i; fin_cases i <;> rfl

@[kernel_eval] theorem ibin_add (a b : Int) : IBin.eval .add a b = a + b := rfl
@[kernel_eval] theorem ibin_sub (a b : Int) : IBin.eval .sub a b = a - b := rfl
@[kernel_eval] theorem ibin_mul (a b : Int) : IBin.eval .mul a b = a * b := rfl
@[kernel_eval] theorem ibin_div (a b : Int) : IBin.eval .div a b = a.tdiv b := rfl
@[kernel_eval] theorem ibin_mod (a b : Int) : IBin.eval .mod a b = a.tmod b := rfl

@[kernel_eval] theorem ibin_min (a b : Int) : IBin.eval .min a b = min a b := by
  simp only [IBin.eval]; split <;> omega

@[kernel_eval] theorem ibin_max (a b : Int) : IBin.eval .max a b = max a b := by
  simp only [IBin.eval]; split <;> omega

@[kernel_eval] theorem cmp_lt (a b : Int) : Cmp.evalInt .lt a b = decide (a < b) := rfl
@[kernel_eval] theorem cmp_le (a b : Int) : Cmp.evalInt .le a b = decide (a ≤ b) := rfl
@[kernel_eval] theorem cmp_eq (a b : Int) : Cmp.evalInt .eq a b = decide (a = b) := by
  cases h : decide (a = b) <;> simp_all [Cmp.evalInt]
@[kernel_eval] theorem cmp_ne (a b : Int) : Cmp.evalInt .ne a b = decide (a ≠ b) := by
  cases h : decide (a = b) <;> simp_all [Cmp.evalInt]

@[kernel_eval] theorem litNat_zero : (litNatVal 0 : R) = 0 := rfl
@[kernel_eval] theorem litNat_one : (litNatVal 1 : R) = 1 := rfl
@[kernel_eval] theorem litNat_ofNat (n : Nat) [n.AtLeastTwo] : (litNatVal (OfNat.ofNat n) : R) = OfNat.ofNat n := by
  obtain ⟨k, hk⟩ : ∃ k, n = k + 2 := ⟨n - 2, by have := Nat.AtLeastTwo.prop (n := n); omega⟩
  subst hk
  rfl

/-! ### The vector operations of the kernel -/

omit [ROps R] in
/-- Small vectors with the same components are equal. -/
theorem vec_ext {m : ℕ} {x y : SmallTensor R h(m)} (h : ∀ (k : ℕ) (hk : k < m), x[k] = y[k]) : x = y := by
  ext t
  rw [← show FinHTuple.ix1 (FinHTuple.toFin1 t) = t by
    rw [FinHTuple.Lemmas.toFin1_eq_toFin, FinHTuple.Lemmas.ix1_eq_ofFin, FinHTuple.Lemmas.ofFin_toFin]]
  simpa using h _ (FinHTuple.toFin1 t).2

omit [ROps R] in
/-- Component `k` of a vector given by its flat components. -/
theorem getElem_ofFlat_vec {m : ℕ} (f : Fin m → R) (k : ℕ) (hk : k < m) :
    (SmallTensor.ofFlat (s := h(m)) f)[k] = f ⟨k, hk⟩ := by
  simp [SmallTensor.ofFlat]
  rfl

omit [ROps R] in
/-- Component `k` of a vector is its flat component `k`. -/
theorem getElem_eq_getFlat_vec {m : ℕ} (x : SmallTensor R h(m)) (k : ℕ) (hk : k < m) :
    x[k] = SmallTensor.getFlat x ⟨k, hk⟩ := by
  conv_lhs => rw [← SmallTensor.Lemmas.ofFlat_getFlat x]
  exact getElem_ofFlat_vec _ k hk

/-- The kernel's sum of two vectors is NumLean's. -/
@[kernel_eval] theorem vzip_add {m : ℕ} (x y : SmallTensor R h(m)) : vzip RBin.add.eval x y = x + y :=
  vec_ext fun k hk => by
    erw [getElem_ofFlat_vec _ k hk]
    rw [SmallTensor.Lemmas.getElem_add_nat, getElem_eq_getFlat_vec x k hk, getElem_eq_getFlat_vec y k hk]
    rfl

/-- The kernel's difference of two vectors is NumLean's. -/
@[kernel_eval] theorem vzip_sub {m : ℕ} (x y : SmallTensor R h(m)) : vzip RBin.sub.eval x y = x - y :=
  vec_ext fun k hk => by
    erw [getElem_ofFlat_vec _ k hk]
    rw [SmallTensor.Lemmas.getElem_sub_nat, getElem_eq_getFlat_vec x k hk, getElem_eq_getFlat_vec y k hk]
    rfl

/-- The kernel's product of a real and a vector (`a * y`, the real broadcast) is `a • y`. -/
@[kernel_eval] theorem vzip_mul_const {m : ℕ} (a : R) (y : SmallTensor R h(m)) :
    vzip RBin.mul.eval (SmallTensor.const a) y = a • y :=
  vec_ext fun k hk => by
    erw [getElem_ofFlat_vec _ k hk]
    simp [getElem_eq_getFlat_vec _ k hk, RBin.eval, SmallTensor.getFlat]
    rfl

/-- The kernel's negation of a vector is NumLean's. -/
@[kernel_eval] theorem vmap_neg {m : ℕ} (y : SmallTensor R h(m)) : vmap RUn.neg.eval y = -y :=
  vec_ext fun k hk => by
    erw [getElem_ofFlat_vec _ k hk]
    simp [getElem_eq_getFlat_vec _ k hk, RUn.eval, SmallTensor.getFlat]
    rfl

end Lemmas

end NumLean.KernelLang
