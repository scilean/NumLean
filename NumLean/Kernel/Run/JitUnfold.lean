/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Lean
public meta import Lean

/-!
# Which declarations launch kernels, and `@[jit_unfold]`

`@[jit_precompile …]` (`Kernel/Host/Jit/Precompile.lean`) compiles the kernels that a declaration launches. It reads the
definition of the declaration and looks through the constants tagged

```lean
@[jit_unfold] def myRun (k : ElemKernel .real) … := … k.run …
```

down to the fields of `KernelOps`. The launches of NumLean (`Kernel.run`, `ElemKernel.run`, `Tensor.ofFnK`, …) and the
operations of `Kernel/Ops/` are tagged. On a method of a class (`KernelElem.run`) the tag says that the method of the
instance is looked through. A recursive definition is refused: its launches could not be read.

**Which declarations launch** is recorded for every module that imports this one (`coverage`): the definitions that mention a
field of `KernelOps`, or a constant that launches, each with the scalars at which modules compile the kernels (`Coverage`). The
record is made when the module is written, from the definitions and not from the compiled code, so it needs no attribute, and a
module of another package can ask it. Types, proofs and instances in a definition are not read. An importing module sees the
launches of a helper also where it does not see the body.

What is not recorded: a launch behind the method of a class that is not tagged (the instance is recorded, not its use),
one in a function known at run time only, and which values of its parameters a precompiled declaration lists: a call at
another value counts as compiled. An attribute that a later module adds does not change the record of the modules between:
a declaration there that calls the constant stays uncovered.

**The linter** `linter.numlean.jitSites` warns at a definition that launches kernels itself (`launchesItself`) and has neither
attribute, nor `@[jit_at_launch]`: the kernels of the definition are meant to compile at their first launch (a definition that
launches no kernel of its own is an error of that attribute). It is the silencer of one definition that says why; `set_option
linter.numlean.jitSites false in` also silences the warnings of `@[jit_precompile …]` about its calls. It is off by default, and on inside NumLean (`lakefile.lean`). It is here, below the attribute `@[jit_precompile …]`, so
that it also checks the modules of NumLean that the attribute is made of.
-/

public meta section

namespace NumLean.KernelLang.JitUnfold

open Lean

/-- The fields of `KernelOps` that launch a kernel. -/
def launchFields : List Name :=
  [`NumLean.KernelLang.KernelOps.launch, `NumLean.KernelLang.KernelOps.launchNew,
    `NumLean.KernelLang.KernelOps.launchPre, `NumLean.KernelLang.KernelOps.launchNewPre,
    `NumLean.KernelLang.KernelOps.launchOperands]

/-- The constants tagged `@[jit_unfold]`, and the call sites that `compile_ofFn` declares. -/
initialize unfoldExt : SimplePersistentEnvExtension Name NameSet ←
  registerSimplePersistentEnvExtension {
    addEntryFn := fun s n => s.insert n
    addImportedFn := fun es => es.foldl (fun s e => e.foldl (·.insert ·) s) {} }

/-- **The declarations with `@[jit_precompile …]`, and the scalars at which all their launches are compiled** with a module: none when a
value is `_`, or when a call of another declaration is not covered. -/
initialize precompiledExt : SimplePersistentEnvExtension (Name × List Name) (NameMap (List Name)) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := fun m (n, ss) => m.insert n (ss ++ (m.find? n).getD [])
    addImportedFn := fun es => es.foldl (fun m e => e.foldl (fun m (n, ss) => m.insert n (ss ++ (m.find? n).getD [])) m) {} }

/-- **The definitions whose kernels are meant to compile at their first launch** (`@[jit_at_launch]`): the linter
`linter.numlean.jitSites` passes over them. -/
initialize atLaunchExt : SimplePersistentEnvExtension Name NameSet ←
  registerSimplePersistentEnvExtension {
    addEntryFn := fun s n => s.insert n
    addImportedFn := fun es => es.foldl (fun s e => e.foldl (·.insert ·) s) {} }

/-- The kernels of `n` are meant to compile at their first launch (`@[jit_at_launch]`). -/
def isAtLaunch (env : Environment) (n : Name) : Bool := (atLaunchExt.getState env).contains n

/-- The constant `n` is looked through. -/
def isUnfolded (env : Environment) (n : Name) : Bool := (unfoldExt.getState env).contains n

/-- The scalars at which all launches of `n` are compiled; `none` when `n` does not have `@[jit_precompile …]`. -/
def precompiled? (env : Environment) (n : Name) : Option (List Name) := (precompiledExt.getState env).find? n

/-- **Where the kernels that a constant launches are compiled with modules.** -/
inductive Coverage where
  /-- At the scalars of the list, the host scalars by the names `Float32` and `NumLean.Float64`. -/
  | at (scalars : List Name)
  /-- At every scalar at which it launches: the calls that launch name their scalar, and are covered there. -/
  | everywhere
  deriving Inhabited

namespace Coverage

/-- The scalars at which both are covered; `none` for a constant that launches nothing. -/
def meet : Option Coverage → Option Coverage → Option Coverage
  | none, b => b
  | a, none => a
  | some .everywhere, b => b
  | a, some .everywhere => a
  | some (.at ss), some (.at ts) => some (.at (ss.filter ts.contains))

/-- Nothing is covered. -/
def isOpen : Option Coverage → Bool
  | some (.at []) => true
  | _ => false

/-- The host scalar that a constant is, by the name that the attribute records. -/
def hostScalar? : Lean.Expr → Option Name
  | .const ``Float _ | .const `NumLean.Float64 _ => some `NumLean.Float64
  | .const ``Float32 _ => some ``Float32
  | _ => none

/-- The positions of the parameters of a declaration of the type `type` that may be its scalar: the types that are an argument
of one of its instances, as `R` of `{R Rs : Type} [RealModelOps R Rs]`. -/
def scalarPositions (type : Lean.Expr) : List Nat := go type 0 [] []
where
  /-- `i` binders were passed, of which `types` are types, and `used` of those occur in an instance. -/
  go (e : Lean.Expr) (i : Nat) (types used : List Nat) : List Nat := match e with
    | .forallE _ t b bi =>
      if t.isSort then go b (i + 1) (types ++ [i]) used
      else if bi.isInstImplicit then
        go b (i + 1) types (used ++ types.filter fun j => !used.contains j && t.getAppArgs.contains (.bvar (i - 1 - j)))
      else go b (i + 1) types used
    | _ => used

/-- **The host scalar at which the constant `n` is called with the arguments `args`**: the argument at the scalar of `n`, reduced,
since it need not be written as the constant (inside the parameters of a launch it is `Ty.denote Float64 .real`). `none` when
the scalar is a variable, and for a constant without one. -/
def scalarOf? (env : Environment) (n : Name) (args : Array Lean.Expr) : Option Name := do
  let c ← env.find? n
  (scalarPositions c.type).findSome? fun i => do
    let a ← args[i]?
    if let some S := hostScalar? a.consumeMData then return S
    if a.hasLooseBVars || a.hasFVar || a.hasMVar then none
    else (Kernel.whnf env {} a).toOption.bind hostScalar?

/-- The coverage of the call with the arguments `args` of the constant `n` with the coverage `c`. -/
def call (env : Environment) (n : Name) (c : Coverage) (args : Array Lean.Expr) : Coverage := match c with
  | .everywhere | .at [] => c
  | .at ss => match scalarOf? env n args with
    | some S => if ss.contains S then .everywhere else .at []
    | none => c

end Coverage

/-- The state of a search: the answers for the constants of the module, and the terms that were read. -/
structure Search where
  /-- The answer by constant; `none` while the constant is read. -/
  known : NameMap (Option Coverage) := {}
  /-- The terms read. -/
  seen : Std.HashSet Lean.Expr := {}

/-- The coverage of `e`, where `p` is that of a constant: the meet over the constants that `e` applies. Types of binders, proofs
by a theorem and instances are not read. -/
partial def coverageOf (env : Environment) (p : Name → StateM Search (Option Coverage)) (e : Lean.Expr) :
    StateM Search (Option Coverage) := do
  match e with
  | .lam _ _ b _ | .mdata _ b | .proj _ _ b => coverageOf env p b
  | .letE _ _ v b _ => return Coverage.meet (← coverageOf env p v) (← coverageOf env p b)
  | .const n _ => p n
  | .app .. => do
    if (← get).seen.contains e then return none
    modify fun s => { s with seen := s.seen.insert e }
    let f := e.getAppFn
    let args := e.getAppArgs
    let mut c : Option Coverage := none
    if let .const n _ := f then
      if (env.findAsync? n).any (·.kind matches .thm) || Meta.isInstanceCore env n then return none
      c := (← p n).map (Coverage.call env n · args)
    else c ← coverageOf env p f
    for a in args do
      if Coverage.isOpen c then return c
      if let .const n _ := a.getAppFn then
        if Meta.isInstanceCore env n then continue
      c := Coverage.meet c (← coverageOf env p a)
    return c
  | _ => return none

/-- The terms of the definition `n` that the search reads: its value, and that of the compiled code of a `partial` one. -/
def values (env : Environment) (n : Name) : List Lean.Expr :=
  let value (n : Name) : List Lean.Expr := match env.find? n with
    | some (.defnInfo d) => [d.value]
    | some (.opaqueInfo d) => [d.value]
    | _ => []
  value n ++ value (Compiler.mkUnsafeRecName n)

/-- The constant `n` is a method of a class that is looked through: which instance it calls is not known here. -/
def isMethod (env : Environment) (n : Name) : Bool := isUnfolded env n && env.isProjectionFn n

/-- The coverage of the constant `n`; `imported` has those of the other modules. -/
partial def coverageM (env : Environment) (imported : NameMap Coverage) (n : Name) : StateM Search (Option Coverage) := do
  if launchFields.contains n || isMethod env n then return some (.at [])
  if let some ss := precompiled? env n then return some (.at ss)
  if (env.getModuleIdxFor? n).isSome then return imported.find? n
  if let some c := (← get).known.find? n then return c
  let seen := (← get).seen
  modify fun s => { s with known := s.known.insert n none }
  let mut c : Option Coverage := none
  for v in values env n do
    -- most definitions mention no constant that launches, which is quicker to see than where they mention one
    if ← v.getUsedConstants.anyM fun m => return (← coverageM env imported m).isSome then
      modify fun s => { s with seen := {} }
      c := Coverage.meet c (← coverageOf env (coverageM env imported) v)
  modify fun s => { s with known := s.known.insert n c, seen }
  return c

/-- **The constants that launch kernels, with their coverage**: every module writes its own, the state holds those of the
imports. -/
initialize launchExt : PersistentEnvExtension (Name × Coverage) (Name × Coverage) (NameMap Coverage) ←
  registerPersistentEnvExtension {
    mkInitial := pure {}
    addImportedFn := fun es => pure <| es.foldl (fun s e => e.foldl (fun s (n, c) => s.insert n c) s) {}
    addEntryFn := fun s _ => s
    exportEntriesFnEx := fun env imported => .uniform <| StateT.run' (s := {}) (m := Id) do
      let env := env.setExporting false
      let names := env.constants.foldStage2 (fun (ns : Array Name) n c =>
        if c matches .defnInfo _ | .opaqueInfo _ then ns.push n else ns) #[]
      names.filterMapM fun n => return (← coverageM env imported n).map (n, ·) }

/-- **The coverage of the constant `n`**; `none` when it launches nothing. -/
def coverage (env : Environment) (n : Name) : Option Coverage :=
  StateT.run' (s := {}) (m := Id) <| coverageM env (launchExt.getState env) n

/-- The definition `n` of this module launches kernels itself that are compiled at no scalar: in its own text, in a function
local to it, or through a constant that is looked through. A call of another declaration that launches does not count. -/
def launchesItself (env : Environment) (n : Name) : Bool :=
  Coverage.isOpen <| StateT.run' (s := {}) (m := Id) <| own n
where
  /-- The search through the constants local to `n`. -/
  own (m : Name) : StateM Search (Option Coverage) := do
    let mut c : Option Coverage := none
    for v in values env m do
      set ({} : Search)
      c := Coverage.meet c (← coverageOf env (through (launchExt.getState env) m) v)
    return c
  /-- A constant that `n` mentions. -/
  through (imported : NameMap Coverage) (m c : Name) : StateM Search (Option Coverage) := do
    if c == m || c == Compiler.mkUnsafeRecName m then return none
    unless launchFields.contains c || isUnfolded env c || n.isPrefixOf c do return none
    coverageM env imported c

/-- **Fail when the definition of `n` cannot be read** for its launches: a recursive one (Lean keeps it as a recursor, and a
`partial` one as a constant without its body), one without a body, or one of another module that does not expose the body. -/
def checkReadable (n : Name) : CoreM Unit := do
  let env ← getEnv
  if (← Meta.isRecursiveDefinition n) || env.contains (Compiler.mkUnsafeRecName n) then
    throwError "`{.ofConstName n}` is recursive, and its launches are not collected: make one step a definition of its own, \
      and give it the attribute"
  if env.isProjectionFn n then return
  let some c := env.find? n | throwError "unknown constant `{n}`"
  if c matches .opaqueInfo _ then
    throwError "`{.ofConstName n}` is `partial` (or `opaque`), and its launches are not collected: make one step a definition of its \
      own, and give it the attribute"
  unless c.hasValue do
    if let some i := env.getModuleIdxFor? n then
      throwError "`{.ofConstName n}` has no definition to read its launches from: `{env.header.moduleNames[i]!}` does not expose the \
        body. Add `@[expose]` there, or give it the attribute in that module"
    throwError "`{.ofConstName n}` has no definition to read its launches from"

initialize registerBuiltinAttribute {
  name := `jit_unfold
  descr := "a helper that `@[jit_precompile]` looks through to find the launches of kernels"
  applicationTime := .afterTypeChecking
  add := fun n stx kind => do
    Attribute.Builtin.ensureNoArgs stx
    unless kind == .global do throwError "`@[jit_unfold]` is a global attribute"
    checkReadable n
    let env := (← getEnv).setExporting true
    unless env.isProjectionFn n || (env.find? (privateToUserName n)).all (·.hasValue) do
      throwError "the module does not expose the body of `{.ofConstName n}`, so no other module could look through it: add `@[expose]`"
    modifyEnv (unfoldExt.addEntry · n) }

initialize registerBuiltinAttribute {
  name := `jit_at_launch
  descr := "the kernels that the definition launches are meant to compile at their first launch (the JIT): the linter \
    `linter.numlean.jitSites` passes over it"
  applicationTime := .afterTypeChecking
  add := fun n stx kind => do
    Attribute.Builtin.ensureNoArgs stx
    unless kind == .global do throwError "`@[jit_at_launch]` is a global attribute"
    let env ← getEnv
    unless launchesItself env n do
      throwError "`{.ofConstName n}` launches no kernel itself that is compiled at its first launch: `@[jit_at_launch]` would \
        say nothing (a call of another declaration that launches is that declaration's)"
    modifyEnv (atLaunchExt.addEntry · n) }

/-! ### The linter -/

open Elab Command

register_option linter.numlean.jitSites : Bool := {
  defValue := false
  descr := "warn at the definitions that launch kernels which are not compiled with a module (`@[jit_precompile …]`) and \
    are not looked through (`@[jit_unfold]`)"
}

/-- The declarations that a command made, each with its name in the source. -/
def newDecls (t : InfoTree) : List (Name × Syntax) :=
  t.collectNodesBottomUp fun _ i _ acc => match i with
    | .ofTermInfo ti => if ti.isBinder && ti.expr.isConst then (ti.expr.constName!, ti.stx) :: acc else acc
    | _ => acc

/-- **The linter** `linter.numlean.jitSites` (see the module documentation). -/
def jitSitesLinter : Linter where
  run := withSetOptionIn fun _ => do
    unless linter.numlean.jitSites.get (← getOptions) && (← getInfoState).enabled do return
    if (← get).messages.hasErrors then return
    let env ← getEnv
    let mut news : Array (Name × Syntax) := #[]
    for t in ← getInfoTrees do
      for (n, ref) in newDecls t do
        unless news.any (·.1 == n) do news := news.push (n, ref)
    for (n, ref) in news do
      -- a function local to another definition of the command is a part of that definition
      if news.any (fun (m, _) => m != n && m.isPrefixOf n) then continue
      if isUnfolded env n || (precompiled? env n).isSome || isAtLaunch env n then continue
      if launchesItself env n then
        Linter.logLint linter.numlean.jitSites ref m!"`{.ofConstName n}` launches kernels that are not compiled with the module: at \
          `Float32` and `Float64` the first launch compiles them (the JIT). Compile them with `@[jit_precompile Float32, Float64]`, \
          leave them to its callers with `@[jit_unfold]`, or say that the JIT is meant with `@[jit_at_launch]`"

initialize addLinter jitSitesLinter

end NumLean.KernelLang.JitUnfold
