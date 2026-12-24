/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Eval
public import NumLean.Kernel.IR.EvalLemmas
public import NumLean.Kernel.IR.Matrix

/-!
# What the building blocks of vectors and matrices evaluate to

The lemmas a correctness proof of a kernel function is made of (`KFun.correct`, see `Lib/LinAlg.lean`): each says what a
piece of the kernel notation evaluates to, in every model, in terms of NumLean's small tensors.

* components at indices known when the kernel is built: `eval_vecGet` (`v[i]`), `eval_matGet` (`A[i, j]`);
* `sum% i in [0:n], e`: `eval_sumFin` (NumLean's `unrolledSum`), and the alternating sum `eval_altSumFin`;
* `vec% i in [0:n] => e` and `mat% i in [0:m], j in [0:n] => e`: `eval_ofFn1`, `eval_ofFn2`;
* `dot`: `eval_dot` (NumLean's `SmallTensor.dot`);
* the determinant and the inverse, which are built by Lean functions (`Expr.det`, `Expr.inv`): `eval_det`,
  `eval_inv` (NumLean's `SmallTensor.det`, `SmallTensor.inv`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {S : Sig} {Γ : List Ty}

/-- The number of components of a matrix shape. -/
theorem Lemmas.numel_mat (m n : Nat) : (h(m, n) : Shape _).numel = m * n := rfl

/-- The number of components of a vector shape. -/
theorem Lemmas.numel_vec (n : Nat) : (h(n) : Shape _).numel = n := rfl

end NumLean.KernelLang


namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Expr

variable {S : Sig} {Γ : List Ty} (c : Ctx R S) (ρ : Env R Γ) {n m p : Nat}

/-- A component of a vector at a literal index in bounds. -/
theorem Lemmas.vcomp_vec (v : SmallTensor R h(n)) (i : Fin n) : vcomp v ((i.val : Nat) : Int) = v[i] := by
  have h : (0 : Int) ≤ (i.val : Int) ∧ ((i.val : Nat) : Int).toNat < (h(n) : Shape _).numel := ⟨by omega, by rw [Int.toNat_natCast]; exact i.isLt⟩
  unfold vcomp
  rw [dite_eq_left h]
  show v.get (SmallTensor.unflatten _) = v.get (FinHTuple.ix1 i)
  congr 1

/-- An entry of a matrix at literal indices in bounds. -/
theorem Lemmas.vcomp_mat (A : SmallTensor R h(m, n)) (i : Fin m) (j : Fin n) :
    vcomp A ((i.val * n + j.val : Nat) : Int) = A[(i, j)] := by
  have hlt : i.val * n + j.val < (h(m, n) : Shape _).numel :=
    Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt j.isLt
  have h : (0 : Int) ≤ ((i.val * n + j.val : Nat) : Int) ∧
      ((i.val * n + j.val : Nat) : Int).toNat < (h(m, n) : Shape _).numel :=
    ⟨by omega, by rw [Int.toNat_natCast]; exact hlt⟩
  unfold vcomp
  rw [dite_eq_left h]
  show A.get (SmallTensor.unflatten _) = A.get (FinHTuple.ix2 i j)
  congr 1
  rw [← SmallTensor.Lemmas.unflatten_flatIndex (FinHTuple.ix2 i j)]; rfl

/-- The component of a vector given by its flat components. -/
theorem Lemmas.getElem_ofFlat_vec (f : Fin (h(n) : Shape _).numel → R) (i : Fin n) :
    (SmallTensor.ofFlat (s := h(n)) f)[i.val]'i.isLt = f i :=
  (Lemmas.vcomp_vec _ i).symm.trans (NumLean.KernelLang.Lemmas.vcomp_ofFlat f i)

theorem Lemmas.eval_vecGet (v : Expr S Γ (.vec n)) (i : Fin n) : (vecGet v i.val).eval c ρ = (v.eval c ρ)[i] :=
  Lemmas.vcomp_vec _ i

theorem Lemmas.eval_matGet (A : Expr S Γ (.mat m n)) (i : Fin m) (j : Fin n) :
    (matGet A i.val j.val).eval c ρ = (A.eval c ρ)[(i, j)] :=
  Lemmas.vcomp_mat _ i j

theorem Lemmas.eval_sumUnrolled : ∀ (k : Nat) (_ : k + 1 ≤ 16) (f : Fin (k + 1) → Expr S Γ .real),
    (sumUnrolled k f).eval c ρ = SmallTensor.unrolledSum fun i => (f i).eval c ρ
  | 0, _, _ => rfl
  | k + 1, hk, f => by
    rw [SmallTensor.Lemmas.unrolledSum_castSucc (by omega) (by omega)]
    show (sumUnrolled k fun i => f i.castSucc).eval c ρ + (f (Fin.last _)).eval c ρ = _
    rw [Lemmas.eval_sumUnrolled k (by omega)]

theorem Lemmas.eval_foldl_add (k : Nat) (f : Fin k → Expr S Γ .real) (z : Expr S Γ .real) :
    (Fin.foldl k (fun acc i => .rbin .add acc (f i)) z).eval c ρ
      = Fin.foldl k (fun acc i => acc + (f i).eval c ρ) (z.eval c ρ) := by
  induction k with
  | zero => simp
  | succ k ih => rw [Fin.foldl_succ_last, Fin.foldl_succ_last]; show _ + _ = _; rw [ih]

theorem Lemmas.eval_sumFin : ∀ (k : Nat) (f : Fin k → Expr S Γ .real),
    (sumFin k f).eval c ρ = SmallTensor.unrolledSum fun i => (f i).eval c ρ
  | 0, _ => rfl
  | k + 1, f => by
    show Expr.eval c ρ (if k + 1 ≤ 16 then sumUnrolled k f
      else Fin.foldl (k + 1) (fun acc i => .rbin .add acc (f i)) (.litNat 0)) = _
    by_cases h : k + 1 ≤ 16
    · rw [ite_eq_left h]; exact Lemmas.eval_sumUnrolled c ρ k h f
    · rw [ite_eq_right h]
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 16 := ⟨k - 16, by omega⟩
      exact Lemmas.eval_foldl_add c ρ _ f _

theorem Lemmas.eval_prodPow (k : Nat) (a : Expr S Γ .real) :
    (prodPow k a).eval c ρ = KernelLang.prodPow (a.eval c ρ) k := by
  unfold prodPow KernelLang.prodPow
  induction k with
  | zero => rfl
  | succ k ih => rw [Fin.foldl_succ_last, Fin.foldl_succ_last]; show _ * _ = _; rw [ih]

theorem Lemmas.eval_ofFn1 (f : Fin n → Expr S Γ .real) :
    (ofFn1 f).eval c ρ = SmallTensor.ofFn1 fun i => (f i).eval c ρ := by
  show SmallTensor.ofFn _ = SmallTensor.ofFn _
  congr 1
  funext i
  match i with
  | ⟨.leaf _, _⟩ => rfl

theorem Lemmas.eval_ofFn2 (f : Fin m → Fin n → Expr S Γ .real) :
    (ofFn2 f).eval c ρ = SmallTensor.ofFn2 fun i j => (f i j).eval c ρ := by
  show SmallTensor.ofFn _ = SmallTensor.ofFn _
  congr 1
  funext ij
  match ij with
  | ⟨.prod (.leaf a) (.leaf b), h⟩ =>
    have hb : b < n := h.2
    have h1 : (a * n + b) / n = a := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
    have h2 : (a * n + b) % n = b := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]
    show (f ⟨(a * n + b) / n, _⟩ ⟨(a * n + b) % n, _⟩).eval c ρ = (f ⟨a, _⟩ ⟨b, _⟩).eval c ρ
    congr 2 <;> exact Fin.ext (by assumption)

/-- The IR's `dot` on vectors is NumLean's dot product. -/
theorem Lemmas.vdot_eq_dot (u v : SmallTensor R h(n)) : vdot u v = SmallTensor.dot u v := by
  unfold vdot SmallTensor.dot
  rw [Lemmas.sumFn_eq_unrolledSum]
  rfl

theorem Lemmas.eval_dot (a b : Expr S Γ (.vec n)) :
    (Expr.dot a b).eval c ρ = SmallTensor.dot (a.eval c ρ) (b.eval c ρ) :=
  Lemmas.vdot_eq_dot _ _

theorem Lemmas.eval_altUnrolled : ∀ (k : Nat) (_ : k + 1 ≤ 16) (f : Fin (k + 1) → Expr S Γ .real),
    (altUnrolled k f).eval c ρ = SmallTensor.unrolledAltSum fun i => (f i).eval c ρ
  | 0, _, _ => rfl
  | k + 1, hk, f => by
    rw [SmallTensor.Lemmas.unrolledAltSum_castSucc (by omega) (by omega)]
    unfold altUnrolled
    by_cases h : (k + 1) % 2 = 0
    · rw [ite_eq_left h, ite_eq_left h]
      show (altUnrolled k fun i => f i.castSucc).eval c ρ + (f (Fin.last _)).eval c ρ = _
      rw [Lemmas.eval_altUnrolled k (by omega)]
    · rw [ite_eq_right h, ite_eq_right h]
      show (altUnrolled k fun i => f i.castSucc).eval c ρ - (f (Fin.last _)).eval c ρ = _
      rw [Lemmas.eval_altUnrolled k (by omega)]

theorem Lemmas.eval_foldl_alt (k : Nat) (f : Fin k → Expr S Γ .real) (z : Expr S Γ .real) :
    (Fin.foldl k (fun acc i => if i.val % 2 == 0 then .rbin .add acc (f i) else .rbin .sub acc (f i)) z).eval c ρ
      = Fin.foldl k (fun acc i => if i.val % 2 == 0 then acc + (f i).eval c ρ else acc - (f i).eval c ρ)
          (z.eval c ρ) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
    by_cases h : ((Fin.last k).val % 2 == 0) = true
    · rw [ite_eq_left h, ite_eq_left h]
      exact congrArg (· + (f (Fin.last k)).eval c ρ) (ih (fun i => f i.castSucc))
    · rw [ite_eq_right h, ite_eq_right h]
      exact congrArg (· - (f (Fin.last k)).eval c ρ) (ih (fun i => f i.castSucc))

theorem Lemmas.eval_altSumFin : ∀ (k : Nat) (f : Fin k → Expr S Γ .real),
    (altSumFin k f).eval c ρ = SmallTensor.unrolledAltSum fun i => (f i).eval c ρ
  | 0, _ => rfl
  | k + 1, f => by
    show Expr.eval c ρ (if k + 1 ≤ 16 then altUnrolled k f
      else Fin.foldl (k + 1)
        (fun acc i => if i.val % 2 == 0 then .rbin .add acc (f i) else .rbin .sub acc (f i)) (.litNat 0)) = _
    by_cases h : k + 1 ≤ 16
    · rw [ite_eq_left h]; exact Lemmas.eval_altUnrolled c ρ k h f
    · rw [ite_eq_right h]
      obtain ⟨k', rfl⟩ : ∃ k', k = k' + 16 := ⟨k - 16, by omega⟩
      exact Lemmas.eval_foldl_alt c ρ _ f _

theorem Lemmas.eval_detE : ∀ (k : Nat) (a : Fin k → Fin k → Expr S Γ .real),
    (detE k a).eval c ρ = SmallTensor.detFn k fun i j => (a i j).eval c ρ
  | 0, _ => rfl
  | 1, _ => rfl
  | k + 2, a => by
    unfold detE SmallTensor.detFn
    rw [Lemmas.eval_altSumFin]
    congr 1
    funext j
    show (a 0 j).eval c ρ * (detE (k + 1) fun i l => a i.succ (j.succAbove l)).eval c ρ = _
    rw [Lemmas.eval_detE (k + 1)]

theorem Lemmas.eval_det (A : Expr S Γ (.mat n n)) : (det A).eval c ρ = SmallTensor.det (A.eval c ρ) := by
  unfold det
  rw [Lemmas.eval_detE, SmallTensor.Lemmas.det_eq_detFn]
  congr 1
  funext i j
  exact Lemmas.eval_matGet c ρ A i j

theorem Lemmas.eval_inv : ∀ {k : Nat} (A : Expr S Γ (.mat k k)), (inv A).eval c ρ = SmallTensor.inv (A.eval c ρ)
  | 0, _ => rfl
  | 1, A => by
    show SmallTensor.const (litNatVal 1 / (det A).eval c ρ) = SmallTensor.inv (A.eval c ρ)
    rw [Lemmas.eval_det]; rfl
  | k + 2, A => by
    unfold inv SmallTensor.inv
    rw [Lemmas.eval_ofFn2]
    congr 1
    funext i j
    show (detE (k + 1) fun a l =>
        matGet A (SmallTensor.succAboveNat j a).val (SmallTensor.succAboveNat i l).val).eval c ρ
      * Expr.eval c ρ (if (i.val + j.val) &&& 1 = 0 then .rbin .div (.litNat 1) (det A)
          else .runa .neg (.rbin .div (.litNat 1) (det A))) = _
    rw [Lemmas.eval_detE, SmallTensor.Lemmas.detUnrolled_eq_detFn]
    congr 1
    · congr 1
      funext a l
      exact Lemmas.eval_matGet c ρ A _ _
    · by_cases h : (i.val + j.val) &&& 1 = 0
      · rw [ite_eq_left h, ite_eq_left h]
        show litNatVal 1 / (det A).eval c ρ = _
        rw [Lemmas.eval_det]; rfl
      · rw [ite_eq_right h, ite_eq_right h]
        show -(litNatVal 1 / (det A).eval c ρ) = _
        rw [Lemmas.eval_det]; rfl

end Expr

end NumLean.KernelLang
