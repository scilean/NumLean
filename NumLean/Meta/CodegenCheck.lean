/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public meta import Lean.Compiler.IR.CompilerM
public meta import Lean.Compiler.Specialize
public meta import Lean.Meta.InferType

/-!
# Code-generation checks on the Lean IR

Meta helpers to read the final IR of a declaration (what the compiler hands to the C emitter) and to
assert that it mentions, or does not mention, given needles. Downstream packages import
`NumLean.Meta.CodegenCheck` (both `import` and `meta import`, since the helpers run at elaboration
time) and call them from `run_meta`:

```
run_meta do
  assertIRLacks ``myKernel ["ctor_", "box", "app ", "pap "] (family := true) (boxed := false)
  assertIRHas ``myKernel ["Float.mul"]
```

* `irOf decl` is the IR text of `decl`; `irOfFamily decl` adds the `_spec`, `_redArg` and `_lam_`
  copies of the current module (and the `_boxed` wrappers if `boxed`).
* `assertIRHas` and `assertIRLacks` take the needles and the options `family` and `boxed`.
* `countIn` counts the occurrences of a needle, to pin operation counts.
* `assertHotPath decl (allow := [...])` is the preset for numeric kernels: no `ctor_`, no
  `lean_alloc*`, no `box`/`unbox` of a float, no `app`/`pap`, no `Nat` arithmetic, walking the
  structured IR; `hotPathViolations` returns the offending instructions instead of throwing.
* `unspecializedInstances pkg` goes over **every** instance of the modules of a package, not over names: the instances at
  concrete types whose compiled methods call a `@[specialize]` function that was not specialized, themselves or in a
  definition that they call (`docs/design/instance-methods.md`).

Wrap the code under test in a `@[noinline]` definition so that its IR is not inlined away.
-/

namespace NumLean.CodegenCheck

open Lean

/-- `s` contains `needle` as a substring. -/
public meta def containsStr (s needle : String) : Bool :=
  (s.splitOn needle).length > 1

/-- The final IR text of the declaration `decl`; fails if it has none. -/
public meta def irOf (decl : Name) : CoreM String := do
  let some d := IR.findEnvDecl (← getEnv) decl
    | throwError "no IR for {decl}"
  return toString (format d)

/-- The IR declarations of the family of `decl`: `decl` itself, then every IR declaration of the
current module whose name contains the name of `decl` (the `_spec`, `_redArg` and `_lam_` copies the
compiler emits), without the `_boxed` wrappers unless `boxed` is true and without the `_closed_`
constants (which run once, at initialization) unless `closed` is true. Fails if `decl` itself has no
IR. Only declarations of the current module are seen. -/
public meta def irDeclsOfFamily (decl : Name) (boxed := true) (closed := true) :
    CoreM (Array IR.Decl) := do
  let env ← getEnv
  let some main := IR.findEnvDecl env decl
    | throwError "no IR for {decl}"
  let key := decl.toString
  let copies := (IR.getDecls env).reverse.filter fun d =>
    d.name != decl && containsStr d.name.toString key &&
      (boxed || !d.name.toString.endsWith "._boxed") &&
      (closed || !containsStr d.name.toString "_closed_")
  return #[main] ++ copies.toArray

/-- The IR of `decl` together with the IR of every IR declaration of the current module whose name
contains the name of `decl`: the `_spec`, `_redArg`, `_lam_` and `_closed_` copies the compiler emits,
and the `_boxed` wrappers if `boxed` is true. Fails if `decl` itself has no IR. -/
public meta def irOfFamily (decl : Name) (boxed := true) : CoreM String := do
  let ds ← irDeclsOfFamily decl boxed
  return ds.foldl (init := "") fun acc d =>
    (if acc.isEmpty then "" else acc ++ "\n") ++ toString (format d)

/-- Throws unless the IR of `decl` (its family if `family`, without `_boxed` wrappers unless
`boxed`) contains every needle. -/
public meta def assertIRHas (decl : Name) (needles : List String) (family := false)
    (boxed := true) : CoreM Unit := do
  let ir ← if family then irOfFamily decl boxed else irOf decl
  for s in needles do
    unless containsStr ir s do throwError "IR of {decl} lacks `{s}`:\n{ir}"

/-- Throws if the IR of `decl` (its family if `family`, without `_boxed` wrappers unless `boxed`)
contains one of the needles. -/
public meta def assertIRLacks (decl : Name) (needles : List String) (family := false)
    (boxed := true) : CoreM Unit := do
  let ir ← if family then irOfFamily decl boxed else irOf decl
  for s in needles do
    if containsStr ir s then throwError "IR of {decl} mentions `{s}`:\n{ir}"

/-- The number of occurrences of `needle` in the IR of `decl` (its family if `family`, without
`_boxed` wrappers unless `boxed`). -/
public meta def countIn (decl : Name) (needle : String) (family := true) (boxed := false) :
    CoreM Nat := do
  let ir ← if family then irOfFamily decl boxed else irOf decl
  return (ir.splitOn needle).length - 1

/-! ### The hot-path preset -/

/-- The `let` instructions (as `FnBody` nodes) of a function body: the `vdecl`s of the body, of both
parts of every join point and of every `case` alternative. The other constructors only continue. -/
public meta partial def vdeclsOf (b : IR.FnBody) (acc : Array IR.FnBody := #[]) :
    Array IR.FnBody :=
  match b with
  | .vdecl _ _ _ k => vdeclsOf k (acc.push b)
  | .jdecl _ _ v k => vdeclsOf k (vdeclsOf v acc)
  | .case _ _ _ alts =>
    alts.foldl (init := acc) fun acc alt =>
      match alt with
      | .ctor _ k => vdeclsOf k acc
      | .default k => vdeclsOf k acc
  | .set _ _ _ k | .setTag _ _ k | .uset _ _ _ k | .sset _ _ _ _ _ k | .inc _ _ _ _ k
  | .dec _ _ _ _ k | .del _ k => vdeclsOf k acc
  | .ret _ | .jmp _ _ | .unreachable => acc

/-- The reason why the instruction `let _ : ty := e` is not allowed on a hot path, if it is not. -/
meta def hotPathReason? (env : Environment) (ty : IR.IRType) (e : IR.Expr) : Option String :=
  match e with
  | .ctor i _ => if i.isRef then some "constructor (ctor_)" else none
  | .reuse .. => some "constructor (ctor_)"
  | .reset .. => some "constructor (ctor_)"
  | .fap c _ =>
    if let some n := getExternNameFor env `c c then
      if n.startsWith "lean_alloc" || n.startsWith "lean_mk_" then
        some s!"allocation (`{n}`)"
      else if c.getRoot == `Nat then some "Nat arithmetic" else none
    else if c.getRoot == `Nat then some "Nat arithmetic" else none
  | .box .float _ | .box .float32 _ => some "box of a float"
  | .unbox _ =>
    match ty with
    | .float | .float32 => some "unbox of a float"
    | _ => none
  | .ap .. => some "closure application (app)"
  | .pap .. => some "partial application (pap)"
  | _ => none

/-- The hot-path violations in the IR of `decl`, one message per offending instruction, each naming
the IR declaration containing it, the reason and the instruction. The preset (the standard list for a
numeric kernel) forbids

* constructor objects: `ctor_` with fields, `reuse`, `reset`;
* allocation: a call to an extern whose C name starts with `lean_alloc` or `lean_mk_`;
* `box` of a float, `unbox` to a float;
* `app` and `pap`;
* `Nat` arithmetic: a call to a function whose name is in the namespace `Nat`.

An instruction is exempt if its printed form (`let x_3 : obj := ctor_0[Prod.mk] x_1 x_2`) contains one
of the strings in `allow`: this is how listed cold calls are allowed (`allow := ["Nat.add"]`,
`allow := ["ctor_"]`). The walk is over the structured IR, not its text, because `Expr.box` prints
without its source type. With `family`, the declarations of the family of `decl` are walked (see
`irDeclsOfFamily`; `_boxed` wrappers only if `boxed`); the family also skips the `_closed_`
constants, which run once, at initialization.

Runtime allocations that are invisible in the IR (inside an extern, for instance `lean_array_push`
growing a buffer) belong to the C checker, `scripts/codegen_check.py`. The family only sees
declarations of the current module, so the check must run in the module that defines the kernel. -/
public meta def hotPathViolations (decl : Name) (allow : List String := []) (family := true)
    (boxed := false) : CoreM (Array String) := do
  let env ← getEnv
  let ds ← if family then irDeclsOfFamily decl boxed (closed := false)
    else do
      let some d := IR.findEnvDecl env decl | throwError "no IR for {decl}"
      pure #[d]
  let mut out := #[]
  for d in ds do
    let .fdecl _ _ _ body _ := d | continue
    for i in vdeclsOf body do
      let .vdecl _ ty e _ := i | continue
      let some reason := hotPathReason? env ty e | continue
      let text := toString (IR.formatFnBodyHead i)
      if allow.any (containsStr text) then continue
      out := out.push s!"{d.name}: {reason}: {text}"
  return out

/-- Throws, naming the declaration, the reason and the offending instruction, if `hotPathViolations`
finds a violation: the standard hot-path preset (no `ctor_`, no `lean_alloc*`/`lean_mk_*` call, no
`box`/`unbox` of a float, no `app`/`pap`, no `Nat` arithmetic), with the instructions whose printed form
contains a string of `allow` exempted. See `hotPathViolations` for the exact list, for what the family
covers and for what is left to the C checker. -/
public meta def assertHotPath (decl : Name) (allow : List String := []) (family := true)
    (boxed := false) : CoreM Unit := do
  let vs ← hotPathViolations decl allow family boxed
  unless vs.isEmpty do
    throwError "hot path of {decl} violated:\n{"\n".intercalate vs.toList}"

/-! ### The loops of instances -/

/-- `true` for the code of a part of a definition that is a declaration of the IR of its own: a `fun …` (`_lam_i`) or a closed term
(`_closed_i`, computed once). -/
meta def isLiftedPart (n : Name) : Bool :=
  n.components.any fun c => c.toString.startsWith "_lam_" || c.toString.startsWith "_closed_"

/-- The declaration of the source that a declaration of the IR was compiled for: its name without the suffixes `_redArg`,
`_boxed`, `_lam_…`, `_closed_…`, `_elam…` of the compiler. -/
public meta partial def sourceOf : Name → Name
  | .str p s =>
    if s == "_redArg" || s == "_boxed" || ["_lam_", "_closed_", "_lambda", "_elam"].any (s.startsWith ·) then sourceOf p
    else .str p s
  | .num p n => let q := sourceOf p; if q != p then q else .num p n
  | .anonymous => .anonymous

/-- `decl` is at concrete types: no argument of it is a type or an instance. -/
meta def isConcrete (decl : Name) : MetaM Bool := do
  let some ci := (← getEnv).find? decl | return true
  Meta.forallTelescope ci.type fun xs _ => xs.allM fun x => do
    let ty ← Meta.inferType x
    return !(← x.fvarId!.getBinderInfo).isInstImplicit && !(← Meta.forallTelescope ty fun _ b => return b.isSort)

/-- `decl` has an instance argument that is data: the compiler makes a copy of such a function for a known instance, with
or without `@[specialize]`. -/
meta def hasInstanceArg (decl : Name) : MetaM Bool := do
  let some ci := (← getEnv).find? decl | return false
  Meta.forallTelescope ci.type fun xs _ => xs.anyM fun x => do
    return (← x.fvarId!.getBinderInfo).isInstImplicit && !(← Meta.isProp (← Meta.inferType x))

/-- The functions that the body of `d` calls or puts into a closure. -/
meta def calleesOf (d : IR.Decl) : Array Name := Id.run do
  let .fdecl _ _ _ body _ := d | return #[]
  let mut out := #[]
  for v in vdeclsOf body do
    let .vdecl _ _ e _ := v | continue
    match e with
    | .fap c _ | .pap c _ => out := out.push c
    | _ => pure ()
  return out

/-- The code of `f`, or a function of the compiler for the same declaration that it calls (`_redArg`), calls itself. -/
meta def callsItself (env : Environment) (f : Name) : Bool :=
  let own (g : Name) : Array Name := match IR.findEnvDecl env g with
    | some d => (calleesOf d).filter (sourceOf · == sourceOf f)
    | none => #[]
  (own f).any fun g => g == f || (own g).contains g

/-- **The loops of the instances that are not specialized**: the pairs `(caller, f)` where the compiled code of `caller` calls
`f` as it is, with boxed scalars and closures, and `f` is

* a `@[specialize]` function, or
* a function of the package with instance arguments that has a loop: it calls itself, or it calls a `@[specialize]` function
  or a function with a loop. (The compiler makes a copy of such a function for a known instance too, without any attribute.)
* a function of the package with a type argument, and no instance argument, that calls itself: the compiler never makes a copy.

Not seen: functions of other packages without `@[specialize]`, and a loop of two functions that call each other.

`caller` is an instance-reducible definition at concrete types in a module whose name starts with `pkg`, or a definition at
concrete types of these modules that the methods of such an instance call, directly or not. (The compiler does not specialize
inside an instance-reducible definition, so there is such a call whenever the body of a method has a loop; and in a plain
definition when an argument that the loop names, `@[specialize f]`, captures a variable.) The modules are those the
current one imports (`meta import` them); the current one is not looked at. -/
public meta def unspecializedInstances (pkg : Name) : MetaM (Array (Name × Name)) := do
  let env ← getEnv
  let inPkg (c : Name) : Bool := match env.getModuleIdxFor? c with
    | some i => pkg.isPrefixOf env.header.moduleNames[i.toNat]!
    | none => false
  -- a function to look at, and the definition whose code it is
  let mut todo : Array (Name × IR.Decl) := #[]
  for h : i in [0:env.header.moduleNames.size] do
    unless pkg.isPrefixOf env.header.moduleNames[i] do continue
    for d in IR.declMapExt.getModuleIREntries env i do
      let inst := sourceOf d.name
      if isInstanceReducibleCore env inst then
        if ← isConcrete inst then todo := todo.push (inst, d)
  let mut seen : NameSet := todo.foldl (fun s (_, d) => s.insert d.name) {}
  let mut out := #[]
  -- the functions with instance arguments, and whether a loop is reached from them
  let mut loops : NameMap Bool := {}
  while !todo.isEmpty do
    let (caller, d) := todo.back!
    todo := todo.pop
    for f in calleesOf d do
      -- equal parts of two definitions are compiled once, under the name of the first: the code tells what it is
      if isLiftedPart f then
        if !seen.contains (caller ++ f) then
          seen := seen.insert (caller ++ f)
          -- a closure is made of the version with boxed arguments, which calls the function itself
          let g := if f.getString! == "_boxed" then f.getPrefix else f
          if let some d := IR.findEnvDecl env g then todo := todo.push (caller, d)
        continue
      let c := sourceOf f
      if Compiler.hasSpecializeAttribute env c then
        if !out.contains (caller, c) then out := out.push (caller, c)
        continue
      unless inPkg f do continue
      if ← hasInstanceArg c then
        let hasLoop ← match loops.find? f with
          | some b => pure b
          | none => do
            let mut b := false
            let mut below := #[f]
            let mut met : NameSet := NameSet.empty.insert f
            while !b && !below.isEmpty do
              let g := below.back!
              below := below.pop
              let some e := IR.findEnvDecl env g | continue
              for k in calleesOf e do
                if k == g || Compiler.hasSpecializeAttribute env (sourceOf k) then b := true
                else if inPkg k && !met.contains k then
                  met := met.insert k
                  below := below.push k
            pure b
        loops := loops.insert f hasLoop
        if hasLoop && !out.contains (caller, c) then out := out.push (caller, c)
      else if ← isConcrete c then
        if !seen.contains f then
          seen := seen.insert f
          if let some d := IR.findEnvDecl env f then todo := todo.push (c, d)
      else if callsItself env f then
        if !out.contains (caller, c) then out := out.push (caller, c)
  return out

end NumLean.CodegenCheck
