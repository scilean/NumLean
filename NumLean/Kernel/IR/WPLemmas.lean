/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.WP
public import NumLean.Kernel.IR.Internal.WP
public import NumLean.Kernel.IR.KProcLemmas

/-!
# The specifications of the statements and the bodies, for `vcgen`

**Statements** (`Stmt.At c Γ`, namespace `Stmt.Lemmas`): one `@[spec]` lemma per constructor, `spec_skip`,
`spec_assign`, `spec_setComp`, `spec_store` (a store does not change the locals), `spec_seq`, `spec_ite`,
`spec_letMut`, and `spec_forRange`, **the rule of the `for` loop** (an invariant `I l h i` that holds at the entry
with `i = l`, is kept by the body for every index `l ≤ i < h`, and gives the postcondition at `i = max l h`; its
proof is in `IR/Internal/WP.lean`), `spec_seqOf_ofFn` (a staged loop).

**Bodies** (`Body.At c Γ τ`, namespace `Body.Lemmas`): `spec_ret`, `spec_letMut`, `spec_seq`.

**The call of a kernel function** (`KFun.Lemmas.spec_impl`): the destination gets `f.spec` of the values of the
arguments (from `KFun.correct`), for every kernel function: `vcgen` never looks at an implementation. The rules
`vcgen` applies are `spec_impl₀` … `spec_impl₁₂`, by the number of arguments (a bug of Lean, see `spec_impl`).
The call of a kernel procedure (`IR/KProc.lean`: buffers as arguments, several results) is one rule,
`KProc.Lemmas.spec_impl`, for every arity.

**Named values.** A `let` and a call give their value a name: `∀ x, x = e.eval c σ.ρ → …`, and the locals after
them are `(x, …)`. `vcgen` introduces `x` and its equation as hypotheses. Without the names, the locals after `n`
`let`s hold the values of all of them, and each value the locals it was evaluated in, a term exponential in `n`
when traversed (the Euler stage of `Tests/Kernel/IR/VcgenEuler.lean`: `simp` reaches its maximal recursion
depth); with them, the condition has one hypothesis per local, and its size is linear.

**From a triple to the semantics**: `Stmt.Lemmas.of_triple`, `Body.Lemmas.of_triple`,
`ElemKernel.Lemmas.evalAt_of_triple` (the output element of a work item).

`Stmt.Lemmas.wp_eq`, `Body.Lemmas.wp_eq`: the weakest preconditions unfolded, for the places `vcgen` does not walk
into. `Stmt.Lemmas.triple_ite`: the conditional with a triple per branch, applied by hand.
-/

@[expose] public section

open Std.WP Lean.Order

set_option experimental.vcgen true

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}
  {c : Ctx R S} {eposts : EStack⟨⟩}

namespace Stmt.Lemmas

/-- The weakest precondition of a statement, unfolded: for the places `vcgen` does not walk into. -/
theorem wp_eq (s : Stmt.At c Γ) (Q : Unit → StAt R S Γ → Prop) (σ : StAt R S Γ) :
    wp s Q eposts σ = Q () ⟨s.stmt.eval c σ.ρ, σ.ws ++ s.stmt.writes c σ.ρ⟩ :=
  Stmt.Internal.wp_eq s Q σ

variable {Q : Unit → StAt R S Γ → Prop}

@[spec] theorem spec_skip : Triple (Stmt.At.mk (c := c) (Stmt.skip : Stmt S Γ)) (Q ()) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [wp_eq]
    show Q () ⟨σ.ρ, σ.ws ++ []⟩
    rw [List.append_nil]; exact h

@[spec] theorem spec_assign {τ : Ty} (v : Var Γ τ) (e : Expr S Γ τ) :
    Triple (Stmt.At.mk (c := c) (.assign v e)) (fun σ => Q () ⟨σ.ρ.set v (e.eval c σ.ρ), σ.ws⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [wp_eq]
    show Q () ⟨σ.ρ.set v (e.eval c σ.ρ), σ.ws ++ []⟩
    rw [List.append_nil]; exact h

@[spec] theorem spec_setComp {r : Rank} {s : Shape r} (v : Var Γ (.arr s)) (k : Expr S Γ .int)
    (e : Expr S Γ .real) :
    Triple (Stmt.At.mk (c := c) (.setComp v k e))
      (fun σ => Q () ⟨σ.ρ.set v (vset (σ.ρ.get v) (k.eval c σ.ρ) (e.eval c σ.ρ)), σ.ws⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [wp_eq]
    show Q () ⟨σ.ρ.set v (vset (σ.ρ.get v) (k.eval c σ.ρ) (e.eval c σ.ρ)), σ.ws ++ []⟩
    rw [List.append_nil]; exact h

/-- A store is issued: it does not change the locals. -/
@[spec] theorem spec_store {τ : Ty} (b : Var S.outs τ) (i : Expr S Γ .int) (e : Expr S Γ τ) :
    Triple (Stmt.At.mk (c := c) (Stmt.store b i e : Stmt S Γ))
      (fun σ => Q () ⟨σ.ρ, σ.ws ++ [{ target := b, idx := i.eval c σ.ρ, val := e.eval c σ.ρ }]⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by rw [wp_eq]; exact h

@[spec] theorem spec_seq (a b : Stmt S Γ) :
    Triple (Stmt.At.mk (c := c) (.seq a b))
      (wp (Stmt.At.mk (c := c) a) (fun _ => wp (Stmt.At.mk (c := c) b) Q eposts) eposts) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [wp_eq]
    rw [wp_eq, wp_eq] at h
    show Q () ⟨b.eval c (a.eval c σ.ρ), σ.ws ++ (a.writes c σ.ρ ++ b.writes c (a.eval c σ.ρ))⟩
    rw [← List.append_assoc]; exact h

/-- A branch: the precondition of each branch under its outcome of the condition (two implications, which `vcgen`
splits and walks also when the condition is not decided).

**Cost.** The postcondition `Q`, the rest of the body, is in both conjuncts: `k` sequential branches whose
conditions are not decided give `2^k` goals (8 give 512, minutes of elaboration). Around it: a value chosen by a
condition is a `select` (an expression, one goal); a branch whose effect a mid-condition states is proved apart
with `triple_ite` and composed with `spec_seq` under that mid-condition. -/
@[spec] theorem spec_ite (k : Expr S Γ .bool) (t e : Stmt S Γ) :
    Triple (Stmt.At.mk (c := c) (.ite k t e))
      (fun σ => (k.eval c σ.ρ = true → wp (Stmt.At.mk (c := c) t) Q eposts σ) ∧
        (k.eval c σ.ρ = false → wp (Stmt.At.mk (c := c) e) Q eposts σ)) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [wp_eq]
    show Q () ⟨bif k.eval c σ.ρ then t.eval c σ.ρ else e.eval c σ.ρ,
      σ.ws ++ bif k.eval c σ.ρ then t.writes c σ.ρ else e.writes c σ.ρ⟩
    cases hk : k.eval c σ.ρ
    · have h := h.2 hk
      rw [wp_eq] at h
      exact h
    · have h := h.1 hk
      rw [wp_eq] at h
      exact h

/-- A `let` of a statement: the rest runs with the new local innermost, named `x` with its value as an equation (so
that the locals after it are `(x, …)`, not the value: a condition stays linear in the number of `let`s); it is
dropped at the end. -/
@[spec] theorem spec_letMut {τ : Ty} (e : Expr S Γ τ) (rest : Stmt S (τ :: Γ)) :
    Triple (Stmt.At.mk (c := c) (.letMut e rest))
      (fun σ => ∀ x : τ.denote R, x = e.eval c σ.ρ →
        wp (Stmt.At.mk (c := c) rest) (fun _ σ' => Q () ⟨σ'.ρ.2, σ'.ws⟩) eposts ⟨(x, σ.ρ), σ.ws⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by
    have h := h _ rfl
    rw [wp_eq] at h ⊢
    exact h

/-- **The rule of the `for` loop.** With `l` and `h` the values of the bounds before the loop: the invariant
holds at the entry with the index `l`; the body keeps it, from the index `i` to `i + 1`, for `l ≤ i < h`; at the
index `max l h` it gives the postcondition. The invariant speaks about the locals and the stores issued so far. -/
@[spec] theorem spec_forRange (lo hi : Expr S Γ .int) (body : Stmt S (.int :: Γ)) (I : LoopInv R S Γ)
    (step : ∀ l h i : Int, Triple (Stmt.At.mk (c := c) body)
      (fun σ' => σ'.ρ.1 = i ∧ l ≤ i ∧ i < h ∧ I l h i ⟨σ'.ρ.2, σ'.ws⟩)
      (fun _ σ' => I l h (i + 1) ⟨σ'.ρ.2, σ'.ws⟩) eposts)
    (hexit : ∀ l h σ, I l h (max l h) σ → Q () σ) :
    Triple (Stmt.At.mk (c := c) (Stmt.forRange lo hi body))
      (fun σ => I (lo.eval c σ.ρ) (hi.eval c σ.ρ) (lo.eval c σ.ρ) σ) Q eposts :=
  Stmt.Internal.spec_forRange lo hi body I step hexit

/-- The first statement of a staged loop, then the others. -/
theorem eval_writes_seqOf_cons (c : Ctx R S) (s : Stmt S Γ) (l : List (Stmt S Γ)) (ρ : Env R Γ) :
    (Stmt.seqOf (s :: l)).eval c ρ = (Stmt.seqOf l).eval c (s.eval c ρ) ∧
    (Stmt.seqOf (s :: l)).writes c ρ = s.writes c ρ ++ (Stmt.seqOf l).writes c (s.eval c ρ) := by
  cases l with
  | nil => exact ⟨rfl, (List.append_nil _).symm⟩
  | cons t l => exact ⟨rfl, rfl⟩

/-- A staged loop over a list of statements, with an invariant by the number of statements done. -/
theorem triple_seqOf (I : Nat → StAt R S Γ → Prop) :
    ∀ (l : List (Stmt S Γ)) (k : Nat),
      (∀ (j : Nat) (hj : j < l.length), Triple (Stmt.At.mk (c := c) l[j]) (I (k + j)) (fun _ => I (k + j + 1))
        eposts) →
      (∀ σ, I (k + l.length) σ → Q () σ) → Triple (Stmt.At.mk (c := c) (Stmt.seqOf l)) (I k) Q eposts
  | [], k, _, hexit => Triple.iff.mpr fun σ h => by
      rw [wp_eq]
      show Q () ⟨σ.ρ, σ.ws ++ []⟩
      rw [List.append_nil]; exact hexit σ (by simpa using h)
  | s :: l, k, step, hexit => Triple.iff.mpr fun σ h => by
      obtain ⟨e, w⟩ := eval_writes_seqOf_cons c s l σ.ρ
      rw [wp_eq]
      show Q () ⟨(Stmt.seqOf (s :: l)).eval c σ.ρ, σ.ws ++ (Stmt.seqOf (s :: l)).writes c σ.ρ⟩
      rw [e, w, ← List.append_assoc]
      have h1 : I (k + 1) ⟨s.eval c σ.ρ, σ.ws ++ s.writes c σ.ρ⟩ :=
        (wp_eq (Stmt.At.mk (c := c) s) _ σ).mp (Triple.le_wp (step 0 (Nat.zero_lt_succ _)) σ (by simpa using h))
      exact (wp_eq (Stmt.At.mk (c := c) (Stmt.seqOf l)) _ _).mp <| Triple.le_wp (triple_seqOf I l (k + 1)
        (fun j hj => by
          have := step (j + 1) (Nat.succ_lt_succ hj)
          simpa [Nat.add_assoc, Nat.add_comm 1 j] using this)
        (fun σ' h' => hexit σ' (by simpa [Nat.add_assoc, Nat.add_comm 1] using h'))) _ h1

/-- **The rule of the staged loop** `for% i in [0:n] do f i`: the invariant holds before the first statement with
the count `0`; the statement number `i` takes it from `i` to `i + 1`; at `n` it gives the postcondition. -/
@[spec] theorem spec_seqOf_ofFn {n : Nat} (f : Fin n → Stmt S Γ) (I : StagedInv R S Γ)
    (step : ∀ i : Fin n, Triple (Stmt.At.mk (c := c) (f i)) (I i.val) (fun _ => I (i.val + 1)) eposts)
    (hexit : ∀ σ, I n σ → Q () σ) :
    Triple (Stmt.At.mk (c := c) (Stmt.seqOf (List.ofFn f))) (I 0) Q eposts :=
  triple_seqOf I (List.ofFn f) 0
    (fun j hj => by
      have hj' : j < n := by simpa using hj
      have := step ⟨j, hj'⟩
      simpa using this)
    (fun σ h => hexit σ (by simpa using h))

/-- **The rule of the conditional, with a triple per branch**: for a goal whose precondition is known. (`spec_ite`
is the rule `vcgen` applies; it leaves the two weakest preconditions under the condition. This one is applied by
hand, `refine Stmt.Lemmas.triple_ite ?_ ?_`, and `vcgen` continues in each branch.) -/
theorem triple_ite (k : Expr S Γ .bool) (t e : Stmt S Γ) {P : StAt R S Γ → Prop}
    (ht : Triple (Stmt.At.mk (c := c) t) (fun σ => k.eval c σ.ρ = true ∧ P σ) Q eposts)
    (he : Triple (Stmt.At.mk (c := c) e) (fun σ => k.eval c σ.ρ = false ∧ P σ) Q eposts) :
    Triple (Stmt.At.mk (c := c) (Stmt.ite k t e)) P Q eposts :=
  Triple.iff.mpr fun σ hP => by
    rw [wp_eq]
    show Q () ⟨bif k.eval c σ.ρ then t.eval c σ.ρ else e.eval c σ.ρ,
      σ.ws ++ bif k.eval c σ.ρ then t.writes c σ.ρ else e.writes c σ.ρ⟩
    cases hk : k.eval c σ.ρ
    · exact (wp_eq _ _ σ).mp (Triple.le_wp he σ ⟨hk, hP⟩)
    · exact (wp_eq _ _ σ).mp (Triple.le_wp ht σ ⟨hk, hP⟩)

/-- **From a triple to the semantics**: a triple about a statement says what `Stmt.eval` and `Stmt.writes` give
from locals `ρ` that satisfy its precondition, with no stores issued before. -/
theorem of_triple {s : Stmt S Γ} {P : StAt R S Γ → Prop} {Q : Unit → StAt R S Γ → Prop}
    (h : Triple (Stmt.At.mk (c := c) s) P Q eposts) (ρ : Env R Γ) (hP : P ⟨ρ, []⟩) :
    Q () ⟨s.eval c ρ, s.writes c ρ⟩ := by
  have h1 := (wp_eq (Stmt.At.mk (c := c) s) Q ⟨ρ, []⟩).mp (Triple.le_wp h _ hP)
  rw [List.nil_append] at h1
  exact h1

end Stmt.Lemmas

namespace Body.Lemmas

variable {τ : Ty}

/-- The weakest precondition of a body, unfolded: for the places `vcgen` does not walk into. -/
theorem wp_eq (b : Body.At c Γ τ) (Q : τ.denote R → StAt R S Γ → Prop) (σ : StAt R S Γ) :
    wp b Q eposts σ = Q (b.body.eval c σ.ρ) ⟨b.body.locals c σ.ρ, σ.ws ++ b.body.writes c σ.ρ⟩ :=
  Body.Internal.wp_eq b Q σ

variable {Q : τ.denote R → StAt R S Γ → Prop}

/-- The returned expression: the value of the body. -/
@[spec] theorem spec_ret (e : Expr S Γ τ) :
    Triple (Body.At.mk (c := c) (.ret e)) (fun σ => Q (e.eval c σ.ρ) σ) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [wp_eq]
    show Q (e.eval c σ.ρ) ⟨σ.ρ, σ.ws ++ []⟩
    rw [List.append_nil]; exact h

/-- A `let` of a body: the rest runs with the new local innermost, named `x` with its value as an equation (so that
the locals after it are `(x, …)`, not the value: a condition stays linear in the number of `let`s); it is dropped
at the end. -/
@[spec] theorem spec_letMut {τ' : Ty} (e : Expr S Γ τ') (rest : Body S (τ' :: Γ) τ) :
    Triple (Body.At.mk (c := c) (.letMut e rest))
      (fun σ => ∀ x : τ'.denote R, x = e.eval c σ.ρ →
        wp (Body.At.mk (c := c) rest) (fun v σ' => Q v ⟨σ'.ρ.2, σ'.ws⟩) eposts ⟨(x, σ.ρ), σ.ws⟩)
      Q eposts :=
  Triple.iff.mpr fun σ h => by
    have h := h _ rfl
    rw [wp_eq] at h ⊢
    exact h

/-- A statement of a body (a call of a kernel function, an assignment, a loop), then the rest. -/
@[spec] theorem spec_seq (s : Stmt S Γ) (rest : Body S Γ τ) :
    Triple (Body.At.mk (c := c) (.seq s rest))
      (wp (Stmt.At.mk (c := c) s) (fun _ => wp (Body.At.mk (c := c) rest) Q eposts) eposts) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [Stmt.Lemmas.wp_eq, wp_eq] at h
    rw [wp_eq]
    show Q (rest.eval c (s.eval c σ.ρ))
      ⟨rest.locals c (s.eval c σ.ρ), σ.ws ++ (s.writes c σ.ρ ++ rest.writes c (s.eval c σ.ρ))⟩
    rw [← List.append_assoc]
    exact h

/-- **From a triple to the value of a body**: from locals `ρ` that satisfy its precondition, with no stores issued
before, the postcondition holds of the value `Body.eval`. -/
theorem of_triple {b : Body S Γ τ} {P : StAt R S Γ → Prop} (h : Triple (Body.At.mk (c := c) b) P Q eposts)
    (ρ : Env R Γ) (hP : P ⟨ρ, []⟩) : Q (b.eval c ρ) ⟨b.locals c ρ, b.writes c ρ⟩ := by
  have h1 := (wp_eq (Body.At.mk (c := c) b) Q ⟨ρ, []⟩).mp (Triple.le_wp h _ hP)
  rw [List.nil_append] at h1
  exact h1

end Body.Lemmas

namespace KFun.Lemmas

variable {Q : Unit → StAt R S Γ → Prop}

/-- **The call of a kernel function**: the destination gets `f.spec` of the values of the arguments
(`KFun.correct`), for every kernel function; `vcgen` never looks at the implementation.

It is not `@[spec]`: with the number of arguments a variable, `vcgen` fails to build the rule ("loose bound
variables at `shareCommon`", a bug of Lean: the type `Vars Γ args` of a binder is a reducible definition that does
not unfold while `args` is a variable). `spec_impl₀` … `spec_impl₁₂` are this rule at `0 … 12` arguments, where the
type unfolds. -/
theorem spec_impl {args : List Ty} {ret : Ty} (f : KFun args ret) (xs : Vars Γ args) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => Q () ⟨σ.ρ.set d (f.spec (xs.vals σ.ρ)), σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [Stmt.Lemmas.wp_eq, f.correct]
    exact h

/-- `spec_impl` with the value of the call named `y`, with its equation: the form of `spec_impl₀` … `spec_impl₁₂`,
the rules `vcgen` applies (the locals after the call are `y`, not `f.spec …`). -/
theorem spec_impl_named {args : List Ty} {ret : Ty} (f : KFun args ret) (xs : Vars Γ args) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  Triple.iff.mpr fun σ h => Triple.iff.mp (spec_impl f xs d) σ (h _ rfl)

@[spec] theorem spec_impl₀ {ret : Ty} (f : KFun [] ret) (xs : Vars Γ []) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₁ {τ₁ ret : Ty} (f : KFun [τ₁] ret) (xs : Vars Γ [τ₁]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₂ {τ₁ τ₂ ret : Ty} (f : KFun [τ₁, τ₂] ret) (xs : Vars Γ [τ₁, τ₂]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₃ {τ₁ τ₂ τ₃ ret : Ty} (f : KFun [τ₁, τ₂, τ₃] ret) (xs : Vars Γ [τ₁, τ₂, τ₃]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₄ {τ₁ τ₂ τ₃ τ₄ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₅ {τ₁ τ₂ τ₃ τ₄ τ₅ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₆ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₇ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ τ₇ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₈ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ τ₇ τ₈ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₉ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ τ₇ τ₈ τ₉ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₁₀ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ τ₇ τ₈ τ₉ τ₁₀ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉, τ₁₀] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉, τ₁₀]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₁₁ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ τ₇ τ₈ τ₉ τ₁₀ τ₁₁ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉, τ₁₀, τ₁₁] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉, τ₁₀, τ₁₁]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

@[spec] theorem spec_impl₁₂ {τ₁ τ₂ τ₃ τ₄ τ₅ τ₆ τ₇ τ₈ τ₉ τ₁₀ τ₁₁ τ₁₂ ret : Ty}
    (f : KFun [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉, τ₁₀, τ₁₁, τ₁₂] ret)
    (xs : Vars Γ [τ₁, τ₂, τ₃, τ₄, τ₅, τ₆, τ₇, τ₈, τ₉, τ₁₀, τ₁₁, τ₁₂]) (d : Var Γ ret) :
    Triple (Stmt.At.mk (c := c) (f.impl xs d))
      (fun σ => ∀ y : ret.denote R, y = f.spec (xs.vals σ.ρ) →
        Q () ⟨σ.ρ.set d y, σ.ws ++ (f.impl xs d).writes c σ.ρ⟩) Q eposts :=
  spec_impl_named f xs d

end KFun.Lemmas

namespace KProc.Lemmas

variable {Q : Unit → StAt R S Γ → Prop}

/-- **The call of a kernel procedure** (`IR/KProc.lean`), for every number of buffers, arguments and results: the
results `ds` get `f.spec` of the views of the buffers and the values of the arguments (`KProc.correct`), named `ys`
with their equation. One rule serves every arity because the lists are `VarList`s and the named results have the
type `KProc.Results R rets`, neither of them a reducible definition (see `KFun.Lemmas.spec_impl`). -/
@[spec] theorem spec_impl {bufs args rets : List Ty} (f : KProc bufs args rets) (bs : VarList S.bufs bufs)
    (xs : VarList Γ args) (ds : VarList Γ rets) :
    Triple (Stmt.At.mk (c := c) (f.impl bs xs ds))
      (fun σ => ∀ ys : KProc.Results R rets, ys = f.spec (bs.views c.bufs) (xs.vals σ.ρ) →
        Q () ⟨ds.setAll σ.ρ ys, σ.ws ++ (f.impl bs xs ds).writes c σ.ρ⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [Stmt.Lemmas.wp_eq, f.correct]
    exact h _ rfl

end KProc.Lemmas

/-- **The output element of a work item from a triple about the body**: if, in the context of the work item, the
body returns `x` (from no locals), then so does `ElemKernel.evalAt`. -/
theorem ElemKernel.Lemmas.evalAt_of_triple {out : Ty} (k : ElemKernel out) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (i : Nat) (odims : List Nat) {x : out.denote R}
    (h : Triple (Body.At.mk (c := { params := params, bufs := bufs, gid := i, odims := odims }) k.body)
      (fun _ => True) (fun v _ => v = x) eposts) :
    k.evalAt params bufs i odims = x :=
  Body.Lemmas.of_triple h () trivial

end NumLean.KernelLang
