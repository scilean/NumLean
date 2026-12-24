/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.EvalLemmas
public import NumLean.Kernel.IR.WP

/-!
# The specifications of the statements: the long proofs

`Stmt.Internal.wp_eq`, `Body.Internal.wp_eq`: the weakest preconditions, unfolded (`Std.WP` does not expose
`PredTrans.apply`, so they are not `rfl` outside of `Std`).

`Stmt.Internal.spec_forRange`: the rule of the `for` loop. The statement with its docstring is the `@[spec]`
theorem `Stmt.Lemmas.spec_forRange` in `IR/WPLemmas.lean`.
-/

@[expose] public section

open Std.WP Lean.Order

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}
  {c : Ctx R S} {eposts : EStack⟨⟩}

/-- The weakest precondition of a statement, unfolded: the proof of `Stmt.Lemmas.wp_eq`. -/
theorem Stmt.Internal.wp_eq (s : Stmt.At c Γ) (Q : Unit → StAt R S Γ → Prop) (σ : StAt R S Γ) :
    wp s Q eposts σ = Q () ⟨s.stmt.eval c σ.ρ, σ.ws ++ s.stmt.writes c σ.ρ⟩ := by
  rw [← WP.trans_apply_eq]
  exact congrFun (congrFun (congrFun PredTrans.apply_mk Q) eposts) σ

/-- The weakest precondition of a body, unfolded: the proof of `Body.Lemmas.wp_eq`. -/
theorem Body.Internal.wp_eq {τ : Ty} (b : Body.At c Γ τ) (Q : τ.denote R → StAt R S Γ → Prop) (σ : StAt R S Γ) :
    wp b Q eposts σ = Q (b.body.eval c σ.ρ) ⟨b.body.locals c σ.ρ, σ.ws ++ b.body.writes c σ.ρ⟩ := by
  rw [← WP.trans_apply_eq]
  exact congrFun (congrFun (congrFun PredTrans.apply_mk Q) eposts) σ

/-- The proof of `Stmt.Lemmas.spec_forRange`. -/
theorem Stmt.Internal.spec_forRange {Q : Unit → StAt R S Γ → Prop} (lo hi : Expr S Γ .int)
    (body : Stmt S (.int :: Γ)) (I : LoopInv R S Γ)
    (step : ∀ l h i : Int, Triple (Stmt.At.mk (c := c) body)
      (fun σ' => σ'.ρ.1 = i ∧ l ≤ i ∧ i < h ∧ I l h i ⟨σ'.ρ.2, σ'.ws⟩)
      (fun _ σ' => I l h (i + 1) ⟨σ'.ρ.2, σ'.ws⟩) eposts)
    (hexit : ∀ l h σ, I l h (max l h) σ → Q () σ) :
    Triple (Stmt.At.mk (c := c) (Stmt.forRange lo hi body))
      (fun σ => I (lo.eval c σ.ρ) (hi.eval c σ.ρ) (lo.eval c σ.ρ) σ) Q eposts :=
  Triple.iff.mpr (fun σ hI => by
    let l : Int := lo.eval c σ.ρ
    let h : Int := hi.eval c σ.ρ
    -- the loop on the locals and the stores together
    let F := fun (i : Int) (st : Env R Γ × List (Write R S.outs)) =>
      ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))
    have key : ∀ k : Nat, k ≤ (h - l).toNat →
        I l h (l + k) ⟨(forLoop l k F (σ.ρ, [])).1, σ.ws ++ (forLoop l k F (σ.ρ, [])).2⟩ := by
      intro k
      induction k with
      | zero => intro _; simpa using hI
      | succ k ih =>
        intro hk
        rw [NumLean.KernelLang.Lemmas.forLoop_succ]
        have h1 := Triple.le_wp (step l h (l + k))
          (⟨((l + k : Int), (forLoop l k F (σ.ρ, [])).1), σ.ws ++ (forLoop l k F (σ.ρ, [])).2⟩ :
            StAt R S (.int :: Γ))
          ⟨rfl, by omega, by omega, ih (by omega)⟩
        rw [Stmt.Internal.wp_eq] at h1
        have e : l + ((k + 1 : Nat) : Int) = l + k + 1 := by omega
        rw [e]
        have h2 : I l h (l + k + 1)
            ⟨(body.eval c ((l + k : Int), (forLoop l k F (σ.ρ, [])).1)).2,
              (σ.ws ++ (forLoop l k F (σ.ρ, [])).2) ++
                body.writes c ((l + k : Int), (forLoop l k F (σ.ρ, [])).1)⟩ := h1
        rw [List.append_assoc] at h2
        exact h2
    have hmax : l + (((h - l).toNat : Nat) : Int) = max l h := by omega
    have fin := hexit l h _ (hmax ▸ key _ (Nat.le_refl _))
    rw [show (forLoop l (h - l).toNat F (σ.ρ, [])).1
        = forLoop l (h - l).toNat (fun i ρ => (body.eval c (i, ρ)).2) σ.ρ from
      Stmt.Lemmas.writes_loop_fst l _ (fun i ρ => (body.eval c (i, ρ)).2) (fun i ρ => body.writes c (i, ρ)) σ.ρ []]
      at fin
    rw [Stmt.Internal.wp_eq]
    exact fin)

end NumLean.KernelLang
