/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Launch
public import NumLean.Kernel.Run.ElemKernel
public import NumLean.Kernel.Run.StoreKernel
public meta import NumLean.Kernel.Host.Jit.Launch
public meta import NumLean.Kernel.Run.ElemKernel
public meta import NumLean.Kernel.Run.StoreKernel

/-!
# Kernels compiled with a module, and registered when it is initialised

```lean
kernel_precompile k₁, k₂ at Float64, Float32                 -- closed kernels, for the default target
kernel_precompile k₁ at Float64 (target "avx2,fma")          -- and for wider vectors
```

compiles the text of a kernel (`Host.Jit.text k p t`) with the module, and puts the entry into the table of the JIT
(`Host.Jit.register`) under the digest of that text (`Host.Jit.textKey`) when the module is initialised: the text itself is
not kept in the program. A launch does not change: it looks the digest of the text of its kernel up in the table
before the disk and the compiler (`Host.Jit.findEntry`), under every target that the CPU runs, the widest first, also
with `NUMLEAN_JIT=off`. The targets are those of `Host.Jit.targets`; any other is refused. So a program whose kernels
are registered needs no compiler where it runs. `Host.Jit.registerEntry` is the same for a kernel term and one
precision, and `Host.Jit.registerPieces` for the texts of one that are made already, for a command that finds the
kernels of a declaration and compiles each for several targets.

**What a module gets**, under a name `base`: the two pieces of the text as inline `extern`s, each in an exported function
of a name of its own (`base.body`, `base.entry`), the address of the entry (`base.addr`), and the constant
`base.registered`, whose evaluation is the registration.

**Trusted**, next to what the JIT trusts: the functions of the module are the functions of the text. The pieces are the
same strings (`Host.bodyText`, `Host.Jit.entryPiece`) compiled with the flags of the package in the place of
`Host.Jit.flags` (the guards of the text refuse the flags that change its arithmetic); what differs is the prelude
(`lean.h` in the place of `Host.Jit.prelude`) and the name of the function of the body. The elementary functions are
those of the C library that the program is linked with, whose addresses a library of the JIT is handed; the text hides their
operands and results from the C compiler (`Dialect.hostElementary`), which would compute one of a constant itself, with other
bits (`Tests/Kernel/Host/JitRegister.lean`, `caseElementary`).

**Everything that has or takes an address is `unsafe`**: the functions of the module, the address, and the
registration. No safe declaration can fill the table (`Tests/Kernel/Host/JitAttacks.lean`): an address under the digest of the text of
a kernel that is not its code would run in every launch of that kernel, and neither the kernel of Lean nor
`#print axioms` would show it.

**Native code only.** The registration is an `unsafe` constant without arguments, not an `[init]` declaration. The
initializer of a compiled module evaluates such a constant; the interpreter evaluates it when it is used, and nothing
uses it. So a module without native code (in the editor, and under `lake env lean`) registers nothing and runs nothing:
asking the interpreter for the address of a C function would end the process. Its launches are resolved as without the
registration.

**Equal texts.** A text whose digest the module or an import registered is not compiled again (`registered`). Two modules that
do not import each other may both compile it; the first one initialised serves the launches.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

/-- **Register the entry at the address `entry` for the text with the key `key`** (`textKey`: the SHA-256 digest of the text for
the default target) at the target `t`. The value has no meaning: a module has an `unsafe` constant defined as a call of it, whose
evaluation when the module is initialised is the registration.

**Trusted**: every launch whose text has this digest runs this entry, and the text is not compared, as a program does not hold
it. So it is believed that no two different texts of kernels have one SHA-256 digest (no collision of SHA-256 is known), and that
`Host.Jit.sha256`, which computes it here and in the launch, is SHA-256 (`Tests/Kernel/Host/Digest.lean`). A digest without that
property would not do: of the 64-bit hash of strings of the runtime collisions can be built, and two kernels with one key
would give `native_decide` a proof of a false statement. `unsafe` as `Host.Jit.register`: the address must be that of the entry
of the text. -/
@[noinline, never_extract] unsafe def registerDigest (key t : String) (entry : USize) : UInt8 :=
  unsafeBaseIO (do register (tableKey key t) entry; pure 1)

/-- What a module that compiles the text of `k` at `p` needs, each piece made once, whatever the targets: the key of the text
(`textKey`), its body, its entry for a body of the C name `bodyName`, and the reasons why the kernel has no text (empty: it has
one). -/
@[noinline] def pieces (k : Kernel) (p : Prec) : List String :=
  -- the bounds analysis, once for the body, the entry and the texts that `textIssues` looks at
  let c := k.guardedConds
  let body := bodyText k p .i64 [] (.pure c)
  let entry := entryPiece k (Plan.of k c) p bodyName
  [textKey (bindHoles body) (bindHoles entry), body, entry, "; ".intercalate (textIssues k (.pure c))]

end NumLean.KernelLang.Host.Jit

public meta section

namespace NumLean.KernelLang.Host.Jit

open Lean Meta Elab Command

/-- The value of a closed term of type `α`, by the interpreter. Code of the elaborator: it runs when a module is
compiled, never in a program. It implements `evalAs`, an action without a logical definition (`opaque`);
`evalExpr` checks that the term has the type `toTypeExpr α` before it is run, which is what makes reading the
result as an `α` sound, under the assumption that the `ToExpr α` instance's `toTypeExpr` is the type `α` itself
(as for the instances of `String` and `List` that it is used with). -/
unsafe def evalAsImpl (α : Type) [ToExpr α] (e : Lean.Expr) : MetaM α := evalExpr α (toTypeExpr α) e

/-- The value of a closed term of type `α`. -/
@[implemented_by evalAsImpl]
opaque evalAs (α : Type) [ToExpr α] (e : Lean.Expr) : MetaM α

/-- A precision: its constructor of `Prec`, its scalar type, and its tag in the names. -/
structure PrecInfo where
  /-- The constructor of `Prec`. -/
  prec : Name
  /-- The scalar type. -/
  real : Name
  /-- `32` or `64`, in the names of the declarations. -/
  tag : String

/-- The text of an expression that makes the C compiler compile the functions defined after it for the target `t` (`avx512f`,
`avx2,fma`, …: the string of the attribute `target` of GNU C), by a `#pragma` spelled `_Pragma(…)`: an inline `extern` cannot
contain `#`. -/
def pushTarget (t : String) : String :=
  "({ _Pragma(\"clang attribute push(__attribute__((target(\\\"" ++ t ++ "\\\"))), apply_to=function)\") (uint8_t)1; })"

/-- The text of an expression that ends the effect of `pushTarget`. -/
def popTarget : String := "({ _Pragma(\"clang attribute pop\") (uint8_t)1; })"

/-- The keys of the texts that the modules registered, with the target (`tableKey`). -/
initialize registered : SimplePersistentEnvExtension String (Std.HashSet String) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := fun s k => s.insert k
    addImportedFn := fun es => es.foldl (fun s e => e.foldl (·.insert ·) s) {} }

/-- **The text `text` of an inline `extern` (of the C type `ty`) compiled once.** Lean writes the text of an `extern` twice: into
the function that calls it, and before that into a version of the `extern` on boxed values, which nothing calls. The first place
gets a trap and the second the text, by a macro named after the symbol `sym` (`%:` is `#`, which is the placeholder of an inline
`extern`). Were the order another one, the call would end the process. -/
def onceText (sym ty text : String) : String :=
  "({\n%:ifndef " ++ sym ++ "_seen\n%:define " ++ sym ++ "_seen\n__builtin_trap(); (" ++ ty ++ ")0;\n%:else\n" ++ text ++
    ";\n%:endif\n})"

/-- Add the `unsafe` constant `name` whose compiled code is the inline C `text`; `value` is its logical value. -/
def addUnsafeExtern (name : Name) (type value : Lean.Expr) (text doc : String) : MetaM Unit := do
  addDecl (.opaqueDecl { name, levelParams := [], type, value, isUnsafe := true, all := [name] })
  addDocStringCore name doc
  setEnv (← ofExcept (externAttr.setParam (← getEnv) name { entries := [.inline `c text] }))
  compileDecls #[name]

/-- Add the `unsafe` function `name` of the type `type` that calls `raw` on its arguments, not inlined: the one compiled function
that contains the text of the inline `extern` `raw`. With `sym` it is the C function of that name (`@[export]`). -/
def addUnsafeFunction (name raw : Name) (type : Lean.Expr) (sym : Option String) (doc : String) : MetaM Unit := do
  let value ← forallTelescope type fun xs _ => mkLambdaFVars xs (mkAppN (Lean.mkConst raw) xs)
  addDecl (.defnDecl (mkDefinitionValEx name [] type value .opaque .unsafe [name]))
  addDocStringCore name doc
  setEnv (← ofExcept (Compiler.setInlineAttribute (← getEnv) name .noinline))
  if let some sym := sym then setEnv (← ofExcept (exportAttr.setParam (← getEnv) name (Name.mkSimple sym)))
  compileDecls #[name]

/-- **Whether code evaluated by this module may run the constant `c`**: `c` is of this module, or of a module imported
with `meta import` (or with all its code), or `meta`. A definition of a module imported without `meta import` is not:
its code is there for programs only (`Lean.getIRPhases` is `runtime`), and code that the interpreter runs at
elaboration may not refer to it (`Invalid meta definition …, 'f' is not accessible here`). -/
def interpHasCode (env : Environment) (c : Name) : Bool :=
  (env.getModuleIdxFor? c).isNone || getIRPhases env c != .runtime

/-- Whether the definition `c` is kept as it is by `inlineUncompiled`, whatever its phase: its body is not what runs
(`@[implemented_by]`, `@[extern]`), it is not safe (`unsafe`, the implementation of a `partial` one), or it is recursive
(its body refers to itself, or is a `brecOn`, `binductionOn` or `WellFounded.fix`: written out, the code generator would
reject it, or the rewrite would not stop); matchers and auxiliary recursors are kept too. -/
def keepsDefinition (env : Environment) (c : Name) (d : DefinitionVal) : MetaM Bool := do
  if (← Meta.isMatcher c) || isAuxRecursor env c || isNoConfusion env c then return true
  if (Compiler.getImplementedBy? env c).isSome || isExtern env c || d.safety != .safe then return true
  return d.value.getUsedConstants.any fun n =>
    n == c || n == ``WellFounded.fix ||
      match n with
      | .str _ "brecOn" | .str _ "binductionOn" => true
      | _ => false

/-- **The kernel term `k` with the definitions that the interpreter may not run written out** (`interpHasCode`): a
definition of a module imported without `meta import` (such as a kernel function, a `kernel_fn` of a package, that the
kernel calls) is replaced by its body, and so is a definition of this module whose body leads to one. The interpreter
that evaluates the kernel then runs it (otherwise: `Could not find native implementation of external declaration 'f'`,
or `'f' is not accessible here`), and the term is the same kernel: only definitions whose body is what runs are written
out. Kept as they are (`keepsDefinition`): `@[implemented_by]` and `@[extern]` definitions, `unsafe` ones, recursive
ones, matchers and auxiliary recursors; and a definition whose body is not exposed. When one of them is needed and the
interpreter may not run it, the attribute reports it as before. -/
def inlineUncompiled (k : Lean.Expr) : MetaM Lean.Expr := do
  let env ← getEnv
  let cache ← IO.mkRef ({} : NameMap Bool)
  let visiting ← IO.mkRef ({} : NameSet)
  -- whether `c` is written out, and whether the answer met a definition that was being looked at (a cycle): such an
  -- answer is not cached, since it may depend on where the walk entered the cycle
  let rec needs (fuel : Nat) (c : Name) : MetaM (Bool × Bool) := do
    if let some b := (← cache.get).find? c then return (b, false)
    if (← visiting.get).contains c then return (false, true)
    let some (.defnInfo d) := env.find? c | return (false, false)
    if ← keepsDefinition env c d then
      cache.modify (·.insert c false)
      return (false, false)
    visiting.modify (·.insert c)
    let (b, cyc) ← match fuel, interpHasCode env c, env.getModuleIdxFor? c with
      | _, false, _ => pure (true, false)
      | fuel + 1, true, none => do
        let mut cyc := false
        let mut b := false
        for n in d.value.getUsedConstants do
          let (bn, cn) ← needs fuel n
          cyc := cyc || cn
          if bn then
            b := true
            break
        pure (b, cyc)
      | _, _, _ => pure (false, false)
    visiting.modify (·.erase c)
    unless cyc do cache.modify (·.insert c b)
    return (b, cyc)
  Meta.transform k (pre := fun e => do
    let .const c us := e.getAppFn | return .continue
    unless (← needs 64 c).1 do return .continue
    let some (.defnInfo d) := env.find? c | return .continue
    return .visit ((d.value.instantiateLevelParams d.levelParams us).beta e.getAppArgs))

/-- **The pieces of the closed kernel `k` at `p`** (`pieces`): the key of its text, its body and its entry. The definitions that
the interpreter has no code of are written out first (`inlineUncompiled`). -/
def evalPieces (k : Lean.Expr) (p : PrecInfo) : MetaM (String × String × String) := do
  if k.hasFVar || k.hasMVar then throwError "kernel_precompile: the kernel is not closed:{indentExpr k}"
  let kIn ← inlineUncompiled k
  let [key, bodyC, entryC, issues] ← evalAs (List String) (mkApp2 (Lean.mkConst ``pieces) kIn (Lean.mkConst p.prec))
    | throwError "kernel_precompile: internal error"
  unless issues.isEmpty do throwError "kernel_precompile: the kernel{indentExpr k}\nhas no C: {issues}"
  return (key, bodyC, entryC)

/-- **Compile the kernel with the given pieces (`evalPieces`) for the target `t` with the module**, under the name `base`, and
register it (see the module documentation). Nothing when the module or an import registered the text. Returns whether it was
added. -/
def registerPieces (base : Name) (pieces : String × String × String) (t : String := "") : MetaM Bool := do
  let (key, bodyC, entryC) := pieces
  unless targets.contains t do
    let known := ", ".intercalate ((targets.filter fun t => !t.isEmpty).map fun t => s!"`{t}`")
    throwError "kernel_precompile: no launch looks for the target `{t}`; the targets are {known}, and the default one without `(target …)`"
  let tk := tableKey key t
  if (registered.getState (← getEnv)).contains tk then return false
  let bodyN := base ++ `body
  let entryN := base ++ `entry
  let bodySym := "numlean_jb_" ++ bodyN.mangle ""
  let entrySym := "numlean_je_" ++ entryN.mangle ""
  let entryC := entryC.replace bodyName bodySym
  let us := Lean.mkConst ``USize
  let words (r : Lean.Expr) : Lean.Expr := mkForall `a .default us (mkForall `b .default us (mkForall `c .default us r))
  let lam (b : Lean.Expr) : Lean.Expr := mkLambda `a .default us (mkLambda `b .default us (mkLambda `c .default us b))
  let bodyTy := words (Lean.mkConst ``UInt8)
  withExporting do
    let pragma (n : Name) (s : String) : MetaM Unit := do
      addUnsafeExtern (n ++ `raw) bodyTy (lam (toExpr (0 : UInt8))) s "A pragma of the C compiler."
      addUnsafeFunction n (n ++ `raw) bodyTy none "A pragma of the C compiler."
    unless t.isEmpty do pragma (base ++ `push) (pushTarget t)
    addUnsafeExtern (bodyN ++ `raw) bodyTy (lam (toExpr (0 : UInt8))) (onceText bodySym "uint8_t" bodyC) "The text of the body of a kernel."
    addUnsafeFunction bodyN (bodyN ++ `raw) bodyTy bodySym "The body of a kernel."
    unless t.isEmpty do pragma (base ++ `pop) popTarget
    addUnsafeExtern (entryN ++ `raw) (words us) (lam (toExpr (0 : USize))) (onceText entrySym "size_t" entryC) "The text of the entry of a kernel."
    addUnsafeFunction entryN (entryN ++ `raw) (words us) entrySym "The entry of a kernel."
    let unit := Lean.mkConst ``Unit
    addUnsafeExtern (base ++ `addr) (mkForall `u .default unit us) (mkLambda `u .default unit (toExpr (0 : USize)))
      s!"(\{ extern size_t {entrySym}(size_t, size_t, size_t); (size_t)&{entrySym}; })" "The address of the entry."
    let regV := mkAppN (Lean.mkConst ``registerDigest)
      #[toExpr key, toExpr t, mkApp (Lean.mkConst (base ++ `addr)) (Lean.mkConst ``Unit.unit)]
    let regN := base ++ `registered
    addAndCompile (.defnDecl (mkDefinitionValEx regN [] (Lean.mkConst ``UInt8) regV .opaque .unsafe [regN]))
    addDocStringCore regN "The registration of the entry of a kernel (`Host.Jit.registerDigest`)."
  modifyEnv fun env => registered.addEntry env tk
  return true

/-- `registerPieces` of the pieces of the closed kernel `k` at `p`. -/
def registerEntry (base : Name) (k : Lean.Expr) (p : PrecInfo) (t : String := "") : MetaM Bool := do
  registerPieces base (← evalPieces k p) t

/-- The precision of the name of a host scalar. -/
def precInfoOf (s : Syntax) : MetaM PrecInfo :=
  match s.getId with
  | `Float32 => pure ⟨``Prec.f32, ``Float32, "32"⟩
  | `Float64 | `Float => pure ⟨``Prec.f64, ``Float64, "64"⟩
  | n => throwErrorAt s "kernel_precompile: the host scalars are `Float32` and `Float64`, not `{n}`"

/-- A kernel term as a term of type `Kernel`: a per-element or a store kernel by its `toKernel`. -/
def asKernel (e : Lean.Expr) : MetaM Lean.Expr := do
  let ty ← whnfR (← inferType e)
  if ty.isConstOf ``Kernel then return e
  else if ty.isAppOf ``ElemKernel then mkAppM ``ElemKernel.toKernel #[e]
  else if ty.isAppOf ``StoreKernel then mkAppM ``StoreKernel.toKernel #[e]
  else throwError "kernel_precompile: not a kernel:{indentExpr e}"

/-- **`kernel_precompile k₁, … at Float64, … (target "avx2,fma")`**: compile the closed kernels (a `Kernel`, an
`ElemKernel` or a `StoreKernel`) with the module at the host scalars, for the default target or the given one, and
register them when the module is initialised: their launches need no compiler where the program runs. -/
syntax (name := kernelPrecompile) "kernel_precompile " term,+ " at " ident,+ (" (" &"target" str ")")? : command

elab_rules : command
  | `(kernel_precompile $ks,* at $ss,* $[(target $t)]?) => liftTermElabM do
    for kS in ks.getElems do
      let e ← Term.elabTerm kS none
      Term.synthesizeSyntheticMVarsNoPostponing
      let e ← asKernel (← instantiateMVars e)
      for s in ss.getElems do
        let p ← precInfoOf s
        -- a name of the module: the namespace may be that of another module
        let n := (registered.getEntries (← getEnv)).length
        let base := (← getCurrNamespace) ++ (← getMainModule) ++ Name.mkSimple s!"jitEntry_{n + 1}"
        unless ← registerEntry base e p ((t.map (·.getString)).getD "") do
          logInfo m!"kernel_precompile: `{kS}` at {p.real} is registered already"

end NumLean.KernelLang.Host.Jit
