/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Internal.Expand
public meta import NumLean.Kernel.Notation.Internal.Expand
public meta import Lean

/-!
# `kernel%` and `kernel_fn`

The two entry points of the kernel notation:

* `kernel% (params) [buffers] : type => body` is a term of type `ElemKernel out`, and
  `kernel% (params) [buffers] -> [outputs] … => body` a term of type `Kernel` (a program with stores);
* `kernel_fn name {static} [buffers] (args) : type where spec := … impl := … correct := …` declares a `KFun`, or a
  `KProc` when it has buffers or several results.

What can be written in them is in `Notation/Syntax.lean` (the grammar and its documentation). The front end that
produces the IR is in `Notation/Internal/`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

open Lean
open Lean.Elab Lean.Elab.Command in
@[command_elab kernelFn] meta def elabKernelFn : CommandElab := fun stx => do
  -- the functions are looked up under the static parameters: one may be a function argument, `{p : KFun …}`
  let bs ← liftMacroM (Elab.staticBinders stx[3].getArgs)
  let tbl ← runTermElabM fun _ => Term.elabBinders bs fun _ => Elab.fnTable stx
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
  let tbl ← Elab.fnTable stx
  let (t, info) ← liftMacroM ((expandKernel stx).run { fns := tbl.fns, fnDecls := tbl.decls, procs := tbl.procs })
  let e ← elabTerm t expected?
  -- the editor support must never make a kernel fail
  try Elab.addKernelInfo info catch _ => pure ()
  return e

open Lean.Elab Lean.Elab.Term in
/-- The elaborator of `kernel%`: the IR term from `expandWorkgroup`, and the info nodes for the editor. -/
@[term_elab workgroupTerm] meta def elabWorkgroup : TermElab := fun stx expected? => do
  let tbl ← Elab.fnTable stx
  let (t, info) ← liftMacroM ((expandWorkgroup stx).run { fns := tbl.fns, fnDecls := tbl.decls, procs := tbl.procs })
  let e ← elabTerm t expected?
  try Elab.addKernelInfo info catch _ => pure ()
  return e

end NumLean.KernelLang
