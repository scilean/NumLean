/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.KProc
public import NumLean.Kernel.IR.KernelEvalLemmas
public meta import Lean

/-!
# Theorems about kernel procedures

* `VarList.Lemmas.vals_eq`, `views_eq`, `setAll_eq`, and the same at the empty list: a list of variables by its
  head and tail, also when it is a variable (the proof of `correct` of a procedure, whose lists are arguments);
  `head_cons`, `tail_cons`. All of them, and `VarList.vals`, `views`, `setAll`, are in the simp set `kernel_eval`.
* `VarList.Lemmas.setAll_results`: `setAll_eq` at the results of a call as `vcgen` names them.
* `VarList.Lemmas.reduceHead`, `reduceTail`: the same as `head_cons` and `tail_cons`, as `dsimproc`s in
  `kernel_eval`, for a list of buffers of a kernel `k`. There the list is over `k.sig.bufs` while a variable in it,
  `Var.here`, is over the list `k.sig.bufs` reduces to: the two are equal by unfolding `k`, which `simp` does not do
  when it instantiates the variable `v` of `head_cons`, so `head_cons` does not apply.
* `KProc.Lemmas.eval_impl`: `correct` as a rewrite.

The rule of `vcgen` for a call is `KProc.Lemmas.spec_impl` (`IR/WPLemmas.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

attribute [kernel_eval] VarList.vals VarList.views VarList.setAll

namespace VarList.Lemmas

variable {Γ : List Ty} {τ : Ty} {ts : List Ty}

@[kernel_eval, simp] theorem head_cons (v : Var Γ τ) (vs : VarList Γ ts) : (VarList.cons v vs).head = v := rfl

@[kernel_eval, simp] theorem tail_cons (v : Var Γ τ) (vs : VarList Γ ts) : (VarList.cons v vs).tail = vs := rfl

/-- A list of no variables is `nil`. -/
theorem eq_nil (xs : VarList Γ []) : xs = .nil := by cases xs; rfl

/-- A list of variables is its head and its tail. -/
theorem eq_cons (xs : VarList Γ (τ :: ts)) : xs = .cons xs.head xs.tail := by cases xs; rfl

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

@[kernel_eval] theorem vals_nil (ρ : Env R Γ) (xs : VarList Γ []) : xs.vals ρ = () := rfl

@[kernel_eval] theorem vals_eq (ρ : Env R Γ) (xs : VarList Γ (τ :: ts)) :
    xs.vals ρ = (ρ.get xs.head, xs.tail.vals ρ) := by
  cases xs; rfl

@[kernel_eval] theorem views_nil (b : Bufs R Γ) (xs : VarList Γ []) : xs.views b = () := rfl

@[kernel_eval] theorem views_eq (b : Bufs R Γ) (xs : VarList Γ (τ :: ts)) :
    xs.views b = (b.get xs.head, xs.tail.views b) := by
  cases xs; rfl

@[kernel_eval] theorem setAll_nil (xs : VarList Γ []) (ρ : Env R Γ) (ys : Env R []) : xs.setAll ρ ys = ρ := by
  cases xs; rfl

@[kernel_eval] theorem setAll_eq (xs : VarList Γ (τ :: ts)) (ρ : Env R Γ) (ys : Env R (τ :: ts)) :
    xs.setAll ρ ys = xs.tail.setAll (ρ.set xs.head ys.1) ys.2 := by
  cases xs; rfl

/-- `setAll_eq` at the results of a call (`KProc.Results`, the type `vcgen` names them at, which `simp` does not
unfold to `Env`). -/
@[kernel_eval] theorem setAll_results (xs : VarList Γ (τ :: ts)) (ρ : Env R Γ) (ys : KProc.Results R (τ :: ts)) :
    xs.setAll ρ ys = xs.tail.setAll (ρ.set xs.head (ys : Env R (τ :: ts)).1) (ys : Env R (τ :: ts)).2 := by
  cases xs; rfl

open Lean Meta in
/-- `(VarList.cons v vs).head` is `v`, whatever the list of the variable `v` is written as. -/
dsimproc [kernel_eval] reduceHead (VarList.head (VarList.cons _ _)) := fun e => do
  let_expr VarList.head _ _ _ xs := e | return .continue
  let_expr VarList.cons _ _ _ v _ := xs | return .continue
  return .visit v

open Lean Meta in
/-- `(VarList.cons v vs).tail` is `vs`, whatever the list of the variable `v` is written as. -/
dsimproc [kernel_eval] reduceTail (VarList.tail (VarList.cons _ _)) := fun e => do
  let_expr VarList.tail _ _ _ xs := e | return .continue
  let_expr VarList.cons _ _ _ _ vs := xs | return .continue
  return .visit vs

end VarList.Lemmas

namespace KProc.Lemmas

variable {bufs args rets : List Ty}

/-- `correct` as a rewrite. -/
theorem eval_impl (f : KProc bufs args rets) {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty} (c : Ctx R S) (ρ : Env R Γ) (bs : VarList S.bufs bufs)
    (xs : VarList Γ args) (ds : VarList Γ rets) :
    (f.impl bs xs ds).eval c ρ = ds.setAll ρ (f.spec (bs.views c.bufs) (xs.vals ρ)) :=
  f.correct c ρ bs xs ds

end KProc.Lemmas

end NumLean.KernelLang
