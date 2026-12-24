/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Prog
public meta import Lean

/-!
# The steps of a work-group kernel, as definitions of their own

A kernel written with `kernel%` is one term. `derive_steps k` gives every step of the kernel `k` a name:

* `k.step0`, `k.step1`, … : the statement of each step, in the order of the program, as a function of the
  parameters of `k`;
* `k.body_eq`: the body of `k` written with these names (`rfl`).

A proof about `k` then rewrites with `k.body_eq` and proves a lemma per step, stated about `k.stepI …`: every
step is a constant with a name instead of a subterm of one large term, and each lemma is elaborated on its own.
`simp only [k.stepI]` unfolds a step, also in the module of `derive_steps`.
-/

public meta section

open Lean Meta Elab Command

namespace NumLean.KernelLang

/-- Replaces the statement of every step of a work-group program by a new constant `kernel.stepI params`, and
defines these constants. -/
partial def nameSteps (kernel : Name) (lvls : List Name) (params : Array Lean.Expr) (e : Lean.Expr) :
    StateT Nat MetaM Lean.Expr := do
  let fn := e.getAppFn
  let args := e.getAppArgs
  if e.isAppOf ``Prog.step then
    let s := args.back!
    let i ← get
    set (i + 1)
    let name := kernel ++ Name.mkSimple s!"step{i}"
    let value ← instantiateMVars (← mkLambdaFVars params s)
    let type ← instantiateMVars (← inferType value)
    -- exported with its body: the theorems about a step unfold it in other modules
    let decl : Declaration := .defnDecl { name := name, levelParams := lvls, type := type, value := value,
                                          hints := .regular 0, safety := .safe }
    withExporting (addDecl decl)
    -- so that `simp [k.stepI]` builds its equation lemmas in this module too
    enableRealizationsForConst name
    return mkAppN fn (args.pop.push (mkAppN (mkConst name (lvls.map Level.param)) params))
  else if e.isAppOf ``Prog.seq then
    let a ← nameSteps kernel lvls params args[args.size - 2]!
    let b ← nameSteps kernel lvls params args.back!
    return mkAppN fn ((args.pop.pop.push a).push b)
  else if e.isAppOf ``Prog.letMut || e.isAppOf ``Prog.forRange then
    let b ← nameSteps kernel lvls params args.back!
    return mkAppN fn (args.pop.push b)
  else
    return e

/-- `derive_steps k`: names the steps of the work-group kernel `k` (`k.step0`, …) and states its body with them
(`k.body_eq`). -/
elab "derive_steps " k:ident : command => do
  let kernel ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo k
  let info ← getConstInfo kernel
  let some value := info.value? | throwError "{kernel} is not a definition"
  liftTermElabM do
    lambdaTelescope value fun params body => do
      -- the local definitions of the kernel's sizes
      let mut body := body
      while body.isLet do
        body := body.letBody!.instantiate1 body.letValue!
      unless body.isAppOf ``Kernel.mk do
        throwError "{kernel} is not a work-group kernel given by `kernel%`"
      let prog := body.getAppArgs.back!
      let (prog', n) ← (nameSteps kernel info.levelParams params prog).run 0
      let lhs ← mkAppM ``Kernel.body #[mkAppN (mkConst kernel (info.levelParams.map Level.param)) params]
      let stmt ← instantiateMVars (← mkForallFVars params (← mkEq lhs prog'))
      let proof ← instantiateMVars (← mkLambdaFVars params (← mkEqRefl lhs))
      withExporting <| addDecl (.thmDecl { name := kernel ++ `body_eq, levelParams := info.levelParams, type := stmt, value := proof })
      if n == 0 then logWarning m!"{kernel} has no step"

end NumLean.KernelLang
