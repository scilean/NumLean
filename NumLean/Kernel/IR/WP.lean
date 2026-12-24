/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.KFun
public import NumLean.Kernel.IR.Subst
public import Std.WP
public import Std.WP.Triple.SpecLemmas

/-!
# Hoare triples about statements and bodies, for Lean's `vcgen`

Lean's verification-condition generator (`Std.WP`, the tactic `vcgen`) is generic in the type of programs. This
file makes the statements and the bodies of the IR such programs, **in one model and one context**, so that a
theorem about a kernel is a triple `⦃P⦄ s ⦃Q⦄` proved by `vcgen`, which walks the program with the specifications
of `IR/WPLemmas.lean` (one per constructor, and one for the call of a kernel function), takes the invariant of every
loop, and leaves conditions about values of the model `R`.

* `StAt R S Γ`: the state: the locals and the stores issued so far.
* `Stmt.At c Γ`, `Body.At c Γ τ`: a statement and a body **read in the context `c : Ctx R S`**: the parameters,
  buffers and position of a work item, in the model `R`. The context does not change while a work item runs, so
  it is part of the program, not of the state. `Std.WP` takes the type of the assertions from the type of the
  program (an `outParam`), so the model must be in the program's type.
* `WP (Stmt.At c Γ)`: the weakest precondition of `s` for `Q` is `Q` at the state after `Stmt.eval`, with the stores
  of `Stmt.writes` added.
* `WP (Body.At c Γ τ)`: the value of the program is the value the body returns (`Body.eval`), so a postcondition
  is about the returned value: `fun v σ => v = …`. The locals after the body are `Body.locals`.
* `LoopInv`, `StagedInv`: the types of the invariants of a `for` loop and of a staged loop.

A triple in every model is a theorem `∀ R … (c : Ctx R S), Triple …`. The semantics is a total function, so the
weakest preconditions are definitions: there is no second semantics to keep in step.

`vcgen` is behind `set_option experimental.vcgen true` in this version of Lean.
-/

@[expose] public section

open Std.WP Lean.Order

set_option experimental.vcgen true

namespace NumLean.KernelLang

open NumLean.Tensor

/-- **The state of a statement in one model**: the locals and the stores issued so far, in order (`Stmt.writes`). -/
structure StAt (R : Type) {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (S : Sig) (Γ : List Ty) where
  ρ : Env R Γ
  ws : List (Write R S.outs) := []

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}

/-- **A statement read in the context `c`**: the program of a triple about a statement in the model of `c`. -/
structure Stmt.At (c : Ctx R S) (Γ : List Ty) where
  stmt : Stmt S Γ

/-- **A body read in the context `c`**: the program of a triple about a body in the model of `c`; its value is the
value the body returns. -/
structure Body.At (c : Ctx R S) (Γ : List Ty) (τ : Ty) where
  body : Body S Γ τ

/-- **The weakest precondition of a statement**: the postcondition at the state after `Stmt.eval`, with the
stores the statement issues (`Stmt.writes`) after those issued before. -/
instance (c : Ctx R S) : WP (Stmt.At c Γ) Unit (StAt R S Γ → Prop) EStack⟨⟩ where
  trans s := PredTrans.mk (fun Q _ σ => Q () ⟨s.stmt.eval c σ.ρ, σ.ws ++ s.stmt.writes c σ.ρ⟩)
    fun hQ _ _ h => hQ () _ h

/-- **The weakest precondition of a body**: the postcondition of the value the body returns (`Body.eval`), at the
locals the body leaves (`Body.locals`) with the stores it issues (`Body.writes`). -/
instance (c : Ctx R S) {τ : Ty} : WP (Body.At c Γ τ) (τ.denote R) (StAt R S Γ → Prop) EStack⟨⟩ where
  trans b := PredTrans.mk
    (fun Q _ σ => Q (b.body.eval c σ.ρ) ⟨b.body.locals c σ.ρ, σ.ws ++ b.body.writes c σ.ρ⟩)
    fun hQ _ _ h => hQ _ _ h

/-- The invariant of a `for` loop from `l` to `h`: `I l h i σ` holds before the iteration with the index `i`, and
after the last iteration with `i = max l h`. The bounds are arguments because they are computed once, before the
loop. -/
@[spec_invariant_type]
def LoopInv (R : Type) {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (S : Sig) (Γ : List Ty) :=
  Int → Int → Int → StAt R S Γ → Prop

/-- The invariant of a staged loop `for% i in [0:n] do …`: `I k σ` holds before the statement number `k`, and
after the last one with `k = n`. -/
@[spec_invariant_type]
def StagedInv (R : Type) {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (S : Sig) (Γ : List Ty) :=
  Nat → StAt R S Γ → Prop

end NumLean.KernelLang
