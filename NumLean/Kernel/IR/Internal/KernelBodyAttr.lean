/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Basic
public meta import Lean

/-!
# The attribute `kernel_body`: the body of a per-element kernel as an equation

`@[kernel_body] def k : ElemKernel τ := kernel% …` declares `k.body_eq : k.body = b`, with `b` the body of the
kernel in which the signature is `k.sig`, not the record `{ params := …, bufs := … }` that `kernel%` writes. A proof
about the kernel rewrites with it (`rw [k.body_eq]`) and does not unfold `k`: the goal keeps `k.sig`, the same
term as in the context `c : Ctx R k.sig` of the statement, and `vcgen` matches the specifications of the
statements against it. The proof is `rfl`.
-/

public meta section

namespace NumLean.KernelLang.Internal

open Lean Meta

/-- The equation `k.body = b` of the per-element kernel `k`, with the signature `k.sig` in `b`. -/
def addKernelBodyEq (decl : Name) : MetaM Unit := do
  let info ← getConstInfoDefn decl
  let lvls := info.levelParams.map Level.param
  forallTelescope info.type fun xs ty => do
    let ty ← whnfR ty
    unless ty.isAppOfArity `NumLean.KernelLang.ElemKernel 1 do
      throwError "`kernel_body`: `{decl}` is not a per-element kernel (`ElemKernel τ`), its type is{indentExpr ty}"
    let out := ty.appArg!
    let k := mkAppN (mkConst decl lvls) xs
    let v ← whnf (info.value.beta xs)
    unless v.isAppOfArity `NumLean.KernelLang.ElemKernel.mk 3 do
      throwError "`kernel_body`: the value of `{decl}` is not a kernel record (`kernel% …`):{indentExpr v}"
    let sig := v.appFn!.appArg!
    let body := v.appArg!
    let kSig := mkApp2 (mkConst `NumLean.KernelLang.ElemKernel.sig) out k
    let kBody := mkApp2 (mkConst `NumLean.KernelLang.ElemKernel.body) out k
    let body := body.replace fun e => if e == sig then some kSig else none
    let stmt ← mkEq kBody body
    let prf ← mkEqRefl kBody
    addDecl <| .thmDecl {
      name := decl ++ `body_eq
      levelParams := info.levelParams
      type := ← mkForallFVars xs stmt
      value := ← mkLambdaFVars xs (← mkExpectedTypeHint prf stmt) }

initialize registerBuiltinAttribute {
  name := `kernel_body
  descr := "declare `k.body_eq : k.body = b` for a per-element kernel `k`, with the signature `k.sig` in `b`"
  applicationTime := .afterCompilation
  add := fun decl _ kind => do
    unless kind == .global do throwError "`kernel_body` is a global attribute"
    (addKernelBodyEq decl).run' }

end NumLean.KernelLang.Internal
