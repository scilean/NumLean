/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Eval

/-!
# Kernel procedures: kernel functions with buffer arguments and several results

**A kernel procedure** (`KProc bufs args rets`) is a kernel function (`IR/KFun.lean`) that also reads input
buffers given as arguments (`bufs`, the element types) and writes several results (`rets`):

* `spec`: the results from the views of the buffers (`Bufs R bufs`) and the values of the arguments, in every model;
* `impl bs xs ds`: statements over the caller's signature and locals: `bs` are buffers of the caller's signature,
  `xs` the locals that hold the arguments, `ds` the locals that get the results;
* `correct`: running `impl bs xs ds` **sets `ds` (in order) to `spec` and changes nothing else**, in every model.

A call is ordinary IR, as for `KFun`: nothing about procedures is in the IR, the integer analysis or the printers.
`kernel_fn` declares a `KProc` when the header has buffers (`kernel_fn cell3 [u] (j : int) : real[3]`) or the
result is a tuple (`: (real[m], real[m])`); `docs/design/kernel-functions.md` has the decisions.

**`VarList`** is the list of variables of a procedure's buffers, arguments and results. It is an inductive type and
not a reducible tuple (as `Vars` of `KFun`), so that one rule of `vcgen` states the call for every number of
arguments (`KProc.Lemmas.spec_impl`, `IR/WPLemmas.lean`; the reducible tuple makes `vcgen` fail). `VarList.vals`
(the values of locals), `VarList.views` (the views of buffers) and `VarList.setAll` (the locals set, in order) are
its semantics. `KProc.Results R rets` is the type of the results in a model, a plain definition of
`Env R rets`, so that a rule may name them.

The theorems are in `IR/KProcLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- A list of variables of the context `Γ`, of the types `ts`. -/
inductive VarList (Γ : List Ty) : List Ty → Type where
  | nil : VarList Γ []
  | cons {τ : Ty} {ts : List Ty} (v : Var Γ τ) (vs : VarList Γ ts) : VarList Γ (τ :: ts)

namespace VarList

variable {Γ : List Ty}

/-- The first variable. -/
def head {τ : Ty} {ts : List Ty} : VarList Γ (τ :: ts) → Var Γ τ
  | .cons v _ => v

/-- The variables after the first. -/
def tail {τ : Ty} {ts : List Ty} : VarList Γ (τ :: ts) → VarList Γ ts
  | .cons _ vs => vs

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The values of the locals. -/
def vals (ρ : Env R Γ) : {ts : List Ty} → VarList Γ ts → Env R ts
  | [], .nil => ()
  | _ :: _, .cons v vs => (ρ.get v, vs.vals ρ)

/-- The views of the buffers. -/
def views (b : Bufs R Γ) : {ts : List Ty} → VarList Γ ts → Bufs R ts
  | [], .nil => ()
  | _ :: _, .cons v vs => (b.get v, vs.views b)

/-- The locals set to the values `ys`, in order (a later one wins when two variables are the same). -/
def setAll : {ts : List Ty} → VarList Γ ts → Env R Γ → Env R ts → Env R Γ
  | [], .nil, ρ, _ => ρ
  | _ :: _, .cons v vs, ρ, ys => vs.setAll (ρ.set v ys.1) ys.2

end VarList

/-- A kernel procedure: a kernel function that reads the input buffers `bufs` given as arguments, takes the values
`args` and writes the results `rets`: its specification in every model, its implementation as statements over the
caller's signature and locals, and the proof that the implementation sets the results and nothing else. -/
structure KProc (bufs args rets : List Ty) where
  name : String
  spec : {R : Type} → [ROps R] → {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] →
    Bufs R bufs → Env R args → Env R rets
  impl : {S : Sig} → {Γ : List Ty} → VarList S.bufs bufs → VarList Γ args → VarList Γ rets → Stmt S Γ
  correct : ∀ {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}
    {Γ : List Ty} (c : Ctx R S) (ρ : Env R Γ) (bs : VarList S.bufs bufs) (xs : VarList Γ args)
    (ds : VarList Γ rets),
    (impl bs xs ds).eval c ρ = ds.setAll ρ (spec (bs.views c.bufs) (xs.vals ρ))

/-- The results of a kernel procedure in a model: `Env R rets`, as a plain definition. A rule of `vcgen` names the
results of a call by a binder of this type; with the reducible `Env R rets` at a variable `rets`, `vcgen` fails. -/
def KProc.Results (R : Type) {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (rets : List Ty) : Type :=
  Env R rets

end NumLean.KernelLang
