/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Collect
public meta import NumLean.Kernel.Host.Jit.Collect
public import NumLean.Kernel.Host.Jit.Register
public meta import NumLean.Kernel.Host.Jit.Register

/-!
# `@[jit_precompile …]`: the kernels that a declaration launches, compiled with the module

```lean
@[jit_precompile Float32, Float64 (d := 2, 3) (p := 1, 2)]     -- code generic in the scalar: every combination
@[jit_precompile Float64 ((d, p) := (2, 1), (3, 2))]           -- these combinations
@[jit_precompile Float64 (_ := 1, 2, 3)]                       -- a number that the launch computes at run time
@[jit_precompile Float64 (B := _)]                             -- the launches that depend on `B` stay with the JIT
@[jit_precompile]                                              -- a declaration at a concrete scalar
@[jit_precompile Float64 (target "default")]                   -- one build only
attribute [jit_precompile Float32, Float64 (op := .axpy) (r := 1, 2) (rowMajor := false)] updN    -- a family of kernels
```

The kernels that the declaration launches (`Host.Jit.kernelsOf`) are compiled with the module as the JIT would compile them, and
registered under the digest of their text when the module is initialised (`Host.Jit.registerEntry`), so their launches need no C compiler where the
program runs. **The declaration is not changed**: the attribute cannot change a result, and a kernel it misses is compiled at
run time. Kernels with equal texts are compiled once, also when they belong to declarations of two modules, one
importing the other. The kernels are evaluated when the module is compiled, so it imports the modules they are defined in
with `public meta import` too.

**Two builds.** Every kernel is compiled for the default target of the package and for `avx2,fma` (`defaultTargets`), and a launch
takes the widest that the CPU runs, as the JIT does. The default one alone can be more than twice as slow as the code of the JIT
where the C compiler makes vectors of integers. `(target "avx2,fma", "default")` gives the builds instead: targets of `Host.Jit.targets`,
with `default` the name of the default one. A registered build is used before the JIT is asked for a wider one (`avx512f`).

A declaration that the body calls, which launches kernels and is neither looked through (`@[jit_unfold]`) nor precompiled at
the scalar, is a warning: its launches are not compiled here. A precompiled one counts as covered at every value of its
parameters, also at one that its attribute does not list; one with a value `_`, or with such a warning of its own, is not covered.

`set_option linter.numlean.jitSites false in` silences this warning. The linter of that name (`Run/JitUnfold.lean`) warns at the
declarations that launch and have neither attribute, nor `@[jit_at_launch]` (their kernels are meant for the JIT).

There are no theorems, and nothing is trusted here beyond the registration (`Host/Jit/Register.lean`).
-/

public meta section

namespace NumLean.KernelLang.Host.Jit

open Lean Meta Elab Term
open NumLean.KernelLang

/-- One choice of the values of several parameters. Not a tuple of Lean: the macros of an attribute are expanded before it is
read, and `(2, 1)` would be `Prod.mk 2 1`. -/
syntax jitRow := "(" term,+ ")"

/-- The values of a parameter that `@[jit_precompile …]` compiles; `_` in the place of the parameter for a number computed at
run time, and in the place of a value for "not compiled with the module". -/
syntax jitValues := "(" (ident <|> hole) " := " term,+ ")"

/-- The values of several parameters together. -/
syntax jitRows := atomic("(" "(") ident,+ ")" " := " jitRow,+ ")"

/-- The targets of the C compiler to build the kernels for. -/
syntax jitTarget := atomic("(" &"target" ppSpace) str,+ ")"

/-- `@[jit_precompile Float32, Float64 (d := 2, 3)]`: see `NumLean/Kernel/Host/Jit/Precompile.lean`. -/
syntax (name := jitPrecompileAttr) "jit_precompile" (ppSpace ident),* (ppSpace (jitRows <|> jitTarget <|> jitValues))* : attr

/-- The scalar of a name, at which the kernels are compiled. -/
def scalarOf (s : Syntax) : MetaM (PrecInfo) := do
  match s.getId with
  | `Float32 => pure ⟨``Prec.f32, ``Float32, "32"⟩
  | `Float64 | `Float => pure ⟨``Prec.f64, ``Float64, "64"⟩
  | n => throwErrorAt s "`@[jit_precompile]`: the host scalars are `Float32` and `Float64`, not `{n}` (another attribute goes \
      before `jit_precompile`)"

/-- The host scalar that the term `R` is, if it is one. -/
def hostScalar? (R : Lean.Expr) : MetaM (Option PrecInfo) := do
  let R ← whnfR R
  if R.isConstOf ``Float32 then return some ⟨``Prec.f32, ``Float32, "32"⟩
  if R.isConstOf ``Float then return some ⟨``Prec.f64, ``Float64, "64"⟩
  return none

/-- The targets that the attribute builds a kernel for when it names none: the widest that the CPUs of the package's flags
commonly have, and the default one. -/
def defaultTargets : List String := ["avx2,fma", ""]

/-- The listed values of an attribute. -/
structure Listed where
  /-- By parameter, or by parameters listed together: the choices, each a value or `none` (`_`) per parameter. -/
  choices : List (List (List (Name × Option Lean.Expr))) := []
  /-- The values of a number computed at run time. -/
  holes : List Nat := []
  /-- The targets to build for; `none` when none is named. -/
  targets : Option (List String) := none

/-- All ways to choose one element of every list. -/
def choices {α : Type} : List (List (List α)) → List (List α)
  | [] => [[]]
  | xs :: r => xs.flatMap fun x => (choices r).map (x ++ ·)

/-- Elaborate the listed values for the declaration `n`. -/
def elabListed (n : Name) (stxs : Array Syntax) : TermElabM Listed := do
  let type := (← getConstInfo n).type
  let names := type.getForallBinderNames
  -- the value `t` of the parameter `x`, at the type of `x` when that depends on no other parameter
  let value (x : TSyntax `ident) (t : Term) : TermElabM (Name × Option Lean.Expr) := do
    let some i := names.findIdx? (· == x.getId)
      | throwErrorAt x "`{.ofConstName n}` has no parameter `{x.getId}`"
    if t.raw.isOfKind ``Lean.Parser.Term.hole then return (x.getId, none)
    let ty ← forallTelescope type fun xs _ => do
      let ty ← inferType xs[i]!
      return if ty.hasFVar || ty.hasLevelParam then none else some ty
    withRef t do
      let e ← elabTermEnsuringType t ty
      synthesizeSyntheticMVarsNoPostponing
      let e ← instantiateMVars e
      if e.hasMVar || e.hasFVar then throwErrorAt t "the value is not closed:{indentExpr e}"
      return (x.getId, some e)
  let mut out : Listed := {}
  for stx in stxs do
    match stx with
    | `(jitValues| ($x:ident := $ts,*)) =>
      out := { out with choices := out.choices ++ [← ts.getElems.toList.mapM fun t => return [← value x t]] }
    | `(jitValues| ($_:hole := $ts,*)) =>
      unless out.holes.isEmpty do throwErrorAt stx "the values of a number computed at run time are listed twice"
      let vs ← ts.getElems.toList.mapM fun t => match t.raw.isNatLit? with
        | some v => pure v
        | none => throwErrorAt t "a number computed at run time: list natural numbers"
      out := { out with holes := vs }
    | `(jitTarget| (target $ts,*)) =>
      if out.targets.isSome then throwErrorAt stx "the targets are listed twice"
      let names ← ts.getElems.toList.mapM fun (t : TSyntax `str) => do
        let name := if t.getString == "default" then "" else t.getString
        unless targets.contains name do
          throwErrorAt t "no launch looks for the target `{t.getString}`; the targets are \
            {", ".intercalate (targets.map fun t => s!"`{if t.isEmpty then "default" else t}`")}"
        return name
      out := { out with targets := some names.eraseDups }
    | `(jitRows| (($xs,*) := $rows,*)) =>
      let xs := xs.getElems
      let rows ← rows.getElems.toList.mapM fun row => do
        let `(jitRow| ($es,*)) := row | throwUnsupportedSyntax
        let es := es.getElems
        unless es.size == xs.size do throwErrorAt row "{xs.size} values expected, one per parameter"
        (xs.zip es).toList.mapM fun (x, e) => value x e
      out := { out with choices := out.choices ++ [rows] }
    | _ => throwUnsupportedSyntax
  return out

/-- **Compile the kernels that the declaration `n` launches with the module** (see the module documentation), at the scalars
named by `scalars`, for every choice of the listed values. Returns the number of builds added. -/
def precompile (n : Name) (scalars : Array Syntax) (values : Array Syntax) : TermElabM Nat := do
  let ci ← getConstInfo n
  let type := ci.type
  -- a definition with an error has its message
  if type.hasSorry || (ci.value?.any (·.hasSorry)) then return 0
  let precs ← scalars.mapM fun s => (scalarOf s : MetaM _)
  let listed ← elabListed n values
  let generic := (← scalarParam? type).isSome
  let isFamily ← forallTelescope type fun _ r => do
    let r ← whnfR r
    return r.isConstOf ``Kernel || r.isAppOf ``ElemKernel || r.isAppOf ``StoreKernel
  if precs.isEmpty && (generic || isFamily) then
    throwError "`{.ofConstName n}` is {if generic then "generic in the scalar" else "a family of kernels"}: list the scalars, \
      `@[jit_precompile Float32, Float64]`"
  let runs : List (Option Lean.Expr) := if generic then precs.toList.map fun p => some (mkConst p.real) else [none]
  let all := choices listed.choices
  let mut added := 0
  let mut called := false
  -- the declarations called whose launches are not compiled at a scalar
  let mut missed : Array (Name × Option Name) := #[]
  -- the scalars at which some launch is left to the JIT
  let mut gaps : Array (Option Name) := #[]
  let builds := listed.targets.getD defaultTargets
  let mut texts : Array (Array Lean.Expr) := #[]
  let mut i := 0
  for R in runs do
    for vals in all do
      let skip := vals.filterMap fun (x, v) => if v.isNone then some x else none
      let vals := vals.filterMap fun (x, v) => v.map (x, ·)
      let S := R.map (·.constName!)
      -- every choice has the heartbeats of a declaration, whatever the choices before it and the texts of their kernels took
      let (ks, calls) ← withCurrHeartbeats <| kernelsOf n R vals skip listed.holes
      texts := texts.push (ks.map (·.2))
      called := called || !calls.isEmpty
      unless skip.isEmpty do gaps := gaps.push S
      for (m, covered) in calls do
        unless covered do
          gaps := gaps.push S
          unless missed.contains (m, S) do missed := missed.push (m, S)
      for (S, k) in ks do
        let at' ← match S with
          | none => pure precs
          | some S => match ← withCurrHeartbeats (hostScalar? S : MetaM _) with
            | some p =>
              unless precs.isEmpty || precs.any (·.real == p.real) do
                throwError "`{.ofConstName n}` launches the kernel{indentExpr k}\nat `{.ofConstName p.real}`, which is not listed"
              pure #[p]
            | none => throwError "`{.ofConstName n}` launches the kernel{indentExpr k}\nat the scalar `{S}`, which is not a host \
                scalar (`Float32`, `Float64`): no code can be compiled for it"
        for p in at' do
          -- a name of the module: two modules may compile kernels of declarations of one name
          let named (i : Nat) (t : String) : MetaM Name := do
            let base := (← getMainModule) ++ privateToUserName n ++ Name.mkSimple s!"jitEntry_{i + 1}"
            return if t.isEmpty then base else base ++ Name.mkSimple (t.map fun c => if c.isAlphanum then c else '_')
          while ← targets.anyM fun t => return (← getEnv).contains ((← named i t) ++ `registered) do
            i := i + 1
          let mut isNew := false
          let noLimit {α : Type} (x : MetaM α) : MetaM α :=
            withTheReader Core.Context (fun ctx => { ctx with maxHeartbeats := 0 }) x
          let pieces ← noLimit (evalPieces k p)
          for t in builds do
            if ← noLimit do registerPieces (← named i t) pieces t then
              isNew := true
              added := added + 1
          if isNew then i := i + 1
  if texts.all (·.isEmpty) && listed.choices.all (·.all (·.all (·.2.isSome))) && !called then
    throwError "`{.ofConstName n}` launches no kernel: no call of a field of `KernelOps` is reached through the constants that are \
      looked through (`@[jit_unfold]`), and no declaration that launches is called"
  let quiet := (← getOptions).get? JitUnfold.linter.numlean.jitSites.name == some false
  unless quiet do
    if all.length > 1 && texts.size > 1 && !texts[0]!.isEmpty && (texts.toList.take all.length).all (· == texts[0]!) then
      logWarning m!"every choice of the listed values gives the same kernels of `{.ofConstName n}`: the parameters that are listed \
        are parameters of the launches, not of the kernels"
    for (m, S) in missed do
      let at' := match S with
        | some S => m!" at `{.ofConstName S}`"
        | none => m!""
      logWarning m!"`{.ofConstName n}` calls `{.ofConstName m}`, which launches kernels that are not compiled with a module{at'}: give \
        it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here"
  -- a family of kernels launches nothing: it is not recorded
  if isFamily then return added
  -- at a concrete scalar the declaration has no scalar to be called at: covered at both, or at none
  let covered := if generic then (precs.map (·.real)).toList.filter fun S => !gaps.contains (some S)
    else if gaps.isEmpty then [``Float32, ``Float64] else []
  modifyEnv fun env => JitUnfold.precompiledExt.addEntry env (n, covered)
  return added

initialize registerBuiltinAttribute {
  name := `jitPrecompileAttr
  descr := "compile the kernels that the declaration launches with the module"
  applicationTime := .afterCompilation
  add := fun n stx kind => do
    unless kind == .global do throwError "`@[jit_precompile]` is a global attribute"
    unless stx.isOfKind ``jitPrecompileAttr do throwUnsupportedSyntax
    -- the body may be one that the module does not expose
    discard <| withoutExporting <| (precompile n stx[1].getSepArgs stx[2].getArgs).run'.run' }

end NumLean.KernelLang.Host.Jit
