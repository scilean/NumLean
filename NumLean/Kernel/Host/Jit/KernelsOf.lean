/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Collect
public meta import NumLean.Kernel.Host.Jit.Collect

/-!
# `kernels_of%`: the kernels of a library

`kernels_of% p` (or `kernels_of% p without q r`) is the list, of type `List (Lean.Name × Kernel)`, of the closed kernels
that the declarations with the prefix `p` launch, and not those with the prefixes `q`, `r`: each kernel once, with the
first declaration (in the order of the names) that launches it. A test asks each of them for compiled code
(`KernelOps.compiled`, `Host.Jit.kernelCompiled`) or for its text, so that a kernel that would run the interpreter is found
without an entry by hand (`docs/design/kernels.md`, "No silent fall-backs").

The declarations are those that launch kernels of their own (`JitUnfold.coverage`, `JitUnfold.launchesItself`), not those
that are looked through (`@[jit_unfold]`, the call sites of `compile_ofFn`, whose launches are those of their callers), nor
those that only call declarations that launch. Each is read as `@[jit_precompile]` reads it
(`Host.Jit.kernelsOf`, `Host/Jit/Collect.lean`), without a scalar: so a kernel launched by hand is found as one of
`Tensor.ofFnK`, and nothing rests on the names of the call sites. A declaration whose kernels cannot be read closed (a kernel
that depends on its parameters, a definition that cannot be read) is an error that names it: list it after `without`, or
give it an entry by hand. A private declaration is found, and named, by the name it has in the source.

Nothing here is trusted: the list is evaluated when the term is elaborated, and a kernel that is missed is only not tested.
-/

public meta section

namespace NumLean.KernelLang.Host.Jit

open Lean Meta Elab Term

/-- `kernels_of% p without q r`: the closed kernels that the declarations with the prefix `p`, and without the prefixes
`q`, `r`, launch, each with the declaration (see the module documentation): a `List (Lean.Name × Kernel)`. -/
syntax (name := kernelsOfTerm) "kernels_of% " ident (" without" (ppSpace ident)+)? : term

/-- The declarations with the prefix `p`, without those of the prefixes `out`, that launch and are not looked through, in
the order of their names. -/
def launchingUnder (env : Environment) (p : Name) (out : Array Name) : Array Name :=
  let ns := env.constants.fold (init := #[]) fun a n ci =>
    -- a private declaration is matched by the name it has in the source, `_private.<module>.0.<name>` otherwise
    let u := privateToUserName n
    if p.isPrefixOf u && !out.any (·.isPrefixOf u) && ci.hasValue && !u.isInternalDetail &&
        !JitUnfold.isUnfolded env n && (JitUnfold.coverage env n).isSome then a.push n else a
  ns.qsort fun a b => Name.lt (privateToUserName a) (privateToUserName b)

/-- The term of `kernels_of% p without out`. -/
def kernelsUnder (p : Name) (out : Array Name) : TermElabM Lean.Expr := do
  let env ← getEnv
  let names := launchingUnder env p out
  let mut seen : Array Lean.Expr := #[]
  let mut elems : Array Lean.Expr := #[]
  let mut bad : Array MessageData := #[]
  for n in names do
    try
      JitUnfold.checkReadable n
      -- one that only calls declarations that launch: their kernels are theirs
      unless JitUnfold.launchesItself (← getEnv) n do continue
      let (ks, _) ← kernelsOf n none [] [] []
      for (_, k) in ks do
        let k ← instantiateMVars k
        if k.hasFVar || k.hasMVar then throwError "a kernel is not closed:{indentExpr k}"
        unless seen.contains k do
          seen := seen.push k
          elems := elems.push (← mkAppM ``Prod.mk #[toExpr (privateToUserName n), k])
    catch e =>
      bad := bad.push m!"`{.ofConstName n}`: {e.toMessageData}"
  unless bad.isEmpty do
    throwError m!"kernels_of%: the kernels of {bad.size} declarations cannot be read closed; leave them out with `without`, \
      and test their kernels by hand:{indentD (MessageData.joinSep bad.toList Format.line)}"
  mkListLit (← mkAppM ``Prod #[mkConst ``Lean.Name, mkConst ``NumLean.KernelLang.Kernel]) elems.toList

@[term_elab kernelsOfTerm, inherit_doc kernelsOfTerm]
def elabKernelsOf : TermElab := fun stx _ =>
  -- the body of a public definition is elaborated with the exported part of the environment only: read all of it, so that
  -- the private declarations of this module are found too
  withoutExporting <| kernelsUnder stx[1].getId (stx[2][1].getArgs.map (·.getId))

end NumLean.KernelLang.Host.Jit
