/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Internal.Expand
public meta import NumLean.Kernel.Notation.Internal.Expand
public import NumLean.Kernel.Notation.Internal.Fragment
public meta import NumLean.Kernel.Notation.Internal.Fragment
public meta import Lean

/-!
# `kernel%` and `kernel_fn`

The entry points of the kernel notation:

* `kernel% (params) [buffers] : type => body` is a term of type `ElemKernel out`, and
  `kernel% (params) [buffers] -> [outputs] … => body` a term of type `Kernel` (a program with stores);
* `kernel_fn name {static} [buffers] (args) : type where spec := … impl := … correct := …` declares a `KFun`, or a
  `KProc` when it has buffers or several results, or a `KProcM` with `at RealModelOps`;
* `kernel_frag name (params) [buffers] => statements` declares a fragment, which `splice% name(…)` puts in a body
  (`Internal/Fragment.lean`; every elaborator here splices first);
* `kernel_expr% (x : τ) … : σ => e` is a Lean function of IR expressions, for `ir%(t : σ)(…)`.

What can be written in them is in `Notation/Syntax.lean` (the grammar and its documentation). The front end that
produces the IR is in `Notation/Internal/`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

open Lean
open Lean.Elab Lean.Elab.Command in
@[command_elab kernelFn] meta def elabKernelFn : CommandElab := fun stx => do
  let stx ← liftTermElabM (Elab.spliceAll stx)
  -- the functions are looked up under the static parameters: one may be a function argument, `{p : KFun …}`
  let bs ← liftMacroM (Elab.staticBinders stx[3].getArgs)
  let tbl ← runTermElabM fun _ => Term.elabBinders bs fun _ => Elab.fnTable stx
  -- a procedure specified at a model is called only by another one: the `correct` of a `KFun` or a `KProc` holds
  -- at every `ROps`, where the callee says nothing
  if stx[8].isNone then
    if let some (f : Ident) := tbl.modelCalls[0]? then
      throwErrorAt f m!"'{f.getId}' is specified at 'RealModelOps': only a kernel or a 'kernel_fn … at \
        RealModelOps' may call it"
  let (cmd, info) ← liftMacroM ((expandKernelFn stx).run { fns := tbl.fns, fnDecls := tbl.decls, procs := tbl.procs })
  elabCommand cmd
  -- the names of functions and core operations in the implementation refer to their definitions (the variables
  -- of the implementation have no editor information yet)
  liftTermElabM do
    for (stx, n) in info.builtins do
      Term.addTermInfo' stx (← Meta.mkConstWithFreshMVarLevels n)

open Lean.Elab Lean.Elab.Term in
/-- The elaborator of `kernel%`: the IR term from `expandKernel`, and the info nodes for the editor. -/
@[term_elab kernelTerm] meta def elabKernel : TermElab := fun stx expected? => do
  let stx ← Elab.spliceAll stx
  let tbl ← Elab.fnTable stx
  let (t, info) ← liftMacroM ((expandKernel stx).run { fns := tbl.fns, fnDecls := tbl.decls, procs := tbl.procs })
  let e ← elabTerm t expected?
  -- the editor support must never make a kernel fail
  try Elab.addKernelInfo info catch _ => pure ()
  return e

open Lean.Elab Lean.Elab.Term in
/-- The elaborator of `kernel%`: the IR term from `expandWorkgroup`, and the info nodes for the editor. -/
@[term_elab workgroupTerm] meta def elabWorkgroup : TermElab := fun stx expected? => do
  let stx ← Elab.spliceAll stx
  let tbl ← Elab.fnTable stx
  let (t, info) ← liftMacroM ((expandWorkgroup stx).run { fns := tbl.fns, fnDecls := tbl.decls, procs := tbl.procs })
  let e ← elabTerm t expected?
  try Elab.addKernelInfo info catch _ => pure ()
  return e

open Lean.Elab Lean.Elab.Term in
/-- The elaborator of `kernel_expr%`: the Lean function from `expandKernelExpr`. -/
@[term_elab kernelExprTerm] meta def elabKernelExpr : TermElab := fun stx expected? => do
  let tbl ← Elab.fnTable stx
  -- the signature and the locals of the expected type `Expr S Γ τ → … → Expr S Γ σ`, when it is known
  let rec target (e : Lean.Expr) : Lean.Expr := match e with
    | .forallE _ _ b _ => target b
    | e => e
  let sig? ← match expected? with
    | some ty => do
      let t := target (← instantiateMVars ty)
      if t.isAppOfArity ``NumLean.KernelLang.Expr 3 && !t.appFn!.appFn!.appArg!.hasLooseBVars &&
          !t.appFn!.appArg!.hasLooseBVars then
        pure (some (← exprToSyntax t.appFn!.appFn!.appArg!, ← exprToSyntax t.appFn!.appArg!))
      else pure none
    | none => pure none
  let (t, info) ← liftMacroM ((expandKernelExpr stx sig?).run { fns := tbl.fns, fnDecls := tbl.decls, procs := tbl.procs })
  let e ← elabTerm t expected?
  try Elab.addKernelInfo info catch _ => pure ()
  return e

open Lean.Elab Lean.Elab.Command in
/-- The elaborator of `kernel_frag`: the marker constant, the check of the statements as the body of a kernel with
the header of the fragment, and the entry of the table of fragments (`Internal/Fragment.lean`). -/
@[command_elab kernelFrag] meta def elabKernelFrag : CommandElab := fun stx => do
  match stx with
  | `($[$doc?:docComment]? kernel_frag $name:ident $ps:kparam* $[$kbs?:kfnBufs]? => $body:kseq) =>
    let mut names : Array Name := #[]
    for p in ps do
      if let `(kparam| ($xs* : $_)) := p then
        names := names ++ xs.map (·.getId)
    let mut bufs : Array (TSyntax ``kbuf) := #[]
    if let some kbs := kbs? then
      if let `(kfnBufs| [$items,*]) := kbs then
        bufs := items.getElems
        for b in bufs do
          names := names.push b.raw[0].getId
    -- the check: the statements, then a result, as the body of a kernel with the header of the fragment
    let body' ← liftTermElabM (Elab.spliceAll body)
    let items := Elab.seqItems ⟨body'⟩
    let ret ← `(kstmt| return 0.0)
    let seq ← `(kseq| $[$(items.push ret)]*)
    let k ← `(kernel% $ps* [$bufs,*] => $seq)
    -- (no information for the editor: the locals of the fragment are unused here, and the linter would say so)
    liftTermElabM <| withEnableInfoTree false do
      let ty ← Term.elabTerm (← `(NumLean.KernelLang.ElemKernel NumLean.KernelLang.Ty.real)) none
      discard <| Term.elabTermEnsuringType k ty
      Term.synthesizeSyntheticMVarsNoPostponing
    elabCommand (← `($[$doc?:docComment]? def $name : Unit := ()))
    let full ← liftTermElabM (realizeGlobalConstNoOverloadWithInfo name)
    modifyEnv (Elab.fragmentExt.addEntry · (full, { names, body }))
  | _ => throwUnsupportedSyntax

end NumLean.KernelLang
