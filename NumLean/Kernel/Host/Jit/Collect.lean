/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.JitUnfold
public meta import NumLean.Kernel.Run.JitUnfold
public import NumLean.Kernel.Run.Launch
public import NumLean.Kernel.Run.StoreKernel

/-!
# The kernels that a declaration launches

`Host.Jit.kernelsOf n R vals holes` is the list of the closed kernels that the declaration `n` launches, for the command and the
attribute that compile them with a module (`Host/Jit/Precompile.lean`):

1. `withApplied`: the declaration applied to the scalar `R`, the listed values `vals` of its parameters, the instances found
   at them, and variables for the rest;
2. `collect`: its definition is read through the constants that are looked through (`@[jit_unfold]`, the functions local to
   the declaration, the call sites of `compile_ofFn`) down to the fields of `KernelOps`. The arguments of a launch are read
   too, since an input may be the result of another launch, and so is every branch of an `if` or a `match` that the listed
   values do not decide. What is known beside a launch is used (`match (d + 1, k.run …) with`, a step of a method that
   returns its level and its tensor): a number, a `Bool` or an enumeration that a `match`, an `if` or a kernel needs is
   computed (`valueOf?`), through any function and through several steps. Not computed, so that all branches are read, are
   * a number that needs a recursion deeper than `maxRecDepth` or more than a hundredth of `maxHeartbeats`;
   * arithmetic and comparisons with a number that is not known, also where the result does not depend on it (`m * 0`, `m - m`,
     `m ≤ m` for a size `m`);
   * a number behind an irreducible definition;
   * an `Option` or another inductive type that a function makes which is not looked through.

   A call of another declaration that launches (`JitUnfold.coverage`) is reported, with whether its kernels
   are compiled at the scalar of the call;
3. `closeKernel`: the kernel of a launch must be closed now. What it depends on otherwise is named in the message, or is the one
   number computed at run time whose values are listed (`holes`).

The definition is read, not the compiled code: what `@[csimp]` and `implemented_by` put in its place launches an equal kernel,
whose text is the same. Nothing here is trusted: a kernel that is missed is compiled at run time, and one too many is never
launched.
-/

public meta section

namespace NumLean.KernelLang.Host.Jit

open Lean Meta
open NumLean.KernelLang

/-- A launch that was found: the scalar and the kernel, and where. -/
structure Launch where
  /-- The scalar. -/
  scalar : Lean.Expr
  /-- The kernel, a term of type `Kernel`. -/
  kernel : Lean.Expr
  /-- The variables of the binders around the launch, which the kernel may mention. -/
  lctx : LocalContext
  /-- The instances among them. -/
  insts : LocalInstances

/-- What `collect` found. -/
structure Found where
  /-- The launches. -/
  launches : Array Launch := #[]
  /-- The calls of other declarations that launch and are not looked through: the declaration, and whether the kernels that it
  launches are compiled at the scalar of the call. -/
  calls : Array (Name × Bool) := #[]
  /-- The terms that were read, and whether each launches. -/
  seen : ExprMap Bool := {}
  /-- A launch, or a call of a declaration that launches, was met since this was last set to `false`. -/
  met : Bool := false

/-- What is known of the terms that mention a variable: each is computed once, also when many terms share it. -/
structure Known where
  /-- The values (`Value.value?`). -/
  values : ExprMap (Option Lean.Expr) := {}
  /-- The terms reduced at their heads (`Value.head`). -/
  heads : ExprMap Lean.Expr := {}

/-- The programs that compute values. -/
abbrev ValueM : Type → Type := StateRefT Known MetaM

/-- The programs that read a declaration. -/
abbrev CollectM : Type → Type := StateRefT Found ValueM

/-- The position of the scalar and of the kernel among the arguments of the fields of `KernelOps`. -/
def launchPositions : MetaM (Nat × Nat) := do
  let names := (← getConstInfo ``KernelOps.launch).type.getForallBinderNames
  return (names.idxOf `R, names.idxOf `k)

/-- **The scalar of a declaration**: the number of its first parameter that is a type with the operations of a scalar (`ROps`)
among its instances; `none` at a concrete scalar. -/
def scalarParam? (type : Lean.Expr) : MetaM (Option Nat) :=
  forallTelescope type fun xs _ => do
    for h : i in [0:xs.size] do
      if (← inferType xs[i]).isSort && (← isDefEq (← inferType xs[i]) (mkSort 1)) then
        if (← synthInstance? (← mkAppM ``ROps #[xs[i]])).isSome then return some i
    return none

/-- **The call of `n` with the arguments `args` launches compiled kernels only**, for the coverage `c` of `n`: at the scalar that
`args` has for the scalar of `n`. Where no host scalar is found, it must be covered at both. -/
def covers (n : Name) (c : JitUnfold.Coverage) (args : Array Lean.Expr) : MetaM Bool := do
  let .at ss := c | return true
  if ss.isEmpty then return false
  let S ← match (← scalarParam? (← getConstInfo n).type).bind (args[·]?) with
    | some a => return (JitUnfold.Coverage.hostScalar? (← whnf a)).elim (bothIn ss) ss.contains
    | none => pure (JitUnfold.Coverage.scalarOf? (← getEnv) n args)
  return S.elim (bothIn ss) ss.contains
where
  /-- Both host scalars are in the list. -/
  bothIn (ss : List Name) : Bool := ss.contains ``Float32 && ss.contains ``Float64

/-! ### Known numbers beside variables

`whnf` computes no `/` or `%` on a term with a variable, although the value may not depend on it (`(8, x).1 / 2`), and computes
a term again wherever it occurs. So a term with variables is reduced here one definition at a time, the arguments that are
numbers first, and a term without any is left to `whnf`. Every step is one of `whnf`, so a value is definitionally equal to its term. -/

/-- The position of the first field among the arguments of `e` when it is a constructor with all its arguments. -/
def fieldsOfConstructor? (e : Lean.Expr) : MetaM (Option Nat) := do
  let .const n _ := e.getAppFn | return none
  let some (.ctorInfo c) := (← getEnv).find? n | return none
  return if e.getAppNumArgs == c.numParams + c.numFields then some c.numParams else none

/-- `e` with the value `value?` of each part that mentions a variable and has one: `(d + 1, x).1`. -/
def replaceValues (value? : Lean.Expr → ValueM (Option Lean.Expr)) (e : Lean.Expr) : ValueM Lean.Expr := do
  if !e.hasFVar then return e
  Meta.transform e (pre := fun e => do
    if !e.hasFVar then return .done e
    unless e.isApp || e.isProj do return .continue
    return (← value? e).elim .continue .done)

namespace Value

/-- The operations and comparisons of numbers that `whnf` computes on numerals. With another operand they are unknown: unfolded, they
would take a constant apart one by one (`m + 4096 ≤ 65536` for a size `m`). -/
def natOps : List Name := [``Nat.add, ``Nat.sub, ``Nat.mul, ``Nat.div, ``Nat.mod, ``Nat.pow, ``Nat.gcd, ``Nat.log2, ``Nat.land, ``Nat.lor,
  ``Nat.xor, ``Nat.shiftLeft, ``Nat.shiftRight, ``Nat.beq, ``Nat.ble, ``Nat.decEq, ``Nat.decLe, ``Nat.decLt]

mutual

/-- The numeral that the term `e` of type `Nat` computes to, or the constructor for an enumeration (`Bool`); `none` when it is not
known, and for another type. Fails at the depth of the recursion and at the limit of heartbeats (`valueOf?` does not). -/
partial def value? (e : Lean.Expr) : ValueM (Option Lean.Expr) := do
  let .const T _ ← whnfR (← inferType e) | return none
  unless T == ``Nat || (← isEnumType T) do return none
  if e.hasFVar then if let some v := (← get).values[e]? then return v
  let v ← withIncRecDepth do
    let v ← head e
    if T == ``Nat then return (← nat? 0 v).map mkNatLit
    return if v.isConst && (← isConstructorApp v) then some v else none
  if e.hasFVar then modify fun s => { s with values := s.values.insert e v }
  return v

/-- `k + e` as a number, `e` reduced at its head. -/
partial def nat? (k : Nat) (e : Lean.Expr) : ValueM (Option Nat) := do
  if let some n := e.rawNatLit? then return some (k + n)
  if e.isConstOf ``Nat.zero then return some k
  if e.isAppOfArity ``Nat.succ 1 then return ← nat? (k + 1) (← head e.appArg!)
  if e.isAppOfArity ``OfNat.ofNat 3 then return ← nat? k (← head e.appFn!.appArg!)
  return none

/-- `e` reduced at its head, definitions unfolded, as far as what is known goes. -/
partial def head (e : Lean.Expr) : ValueM Lean.Expr := do
  if !e.hasFVar then return ← whnf e
  if let some v := (← get).heads[e]? then return v
  let mut v := e
  repeat
    Core.checkSystem "the value of a term"
    let some v' ← step? v | break
    v := v'
    if !v.hasFVar then
      v ← whnf v
      break
  modify fun s => { s with heads := s.heads.insert e v }
  return v

/-- One step at the head of `e`, which mentions a variable. -/
partial def step? (e : Lean.Expr) : ValueM (Option Lean.Expr) := do
  match e with
  | .mdata _ b => return some b
  | .letE _ _ v b _ => return some (b.instantiate1 v)
  | .proj .. => project? e #[]
  | .app .. | .const .. => do
    let f := e.getAppFn
    let args := e.getAppArgs
    if f.isLambda then return some e.headBeta
    if f.isProj then return ← project? f args
    unless f.isConst do return none
    if (← fieldsOfConstructor? e).isSome then return none
    if (e.isAppOf ``ite || e.isAppOf ``dite || e.isAppOf ``cond) && args.size ≥ 4 then return ← branch? decided? e
    if let some m ← matchMatcherApp? e then
      match ← reduceMatcher? { m with discrs := ← m.discrs.mapM fields }.toExpr with
      | .reduced e' => return some e'
      | _ => return none
    -- the numbers among the arguments first, as in a program: `/` and a recursion need them
    let args' ← args.mapM fun a => do if a.hasFVar then return (← value? a).getD a else return a
    let e := if args' == args then e else mkAppN f args'
    if !e.hasFVar then return some e
    if natOps.any e.isAppOf then return none
    if let some e' ← unfoldDefinition? e then return some e'
    let e' ← whnfCore e
    return if e' == e then none else some e'
  | _ => return none

/-- The field `p` of a structure that reduces to a constructor, applied to `args`. -/
partial def project? (p : Lean.Expr) (args : Array Lean.Expr) : ValueM (Option Lean.Expr) := do
  let .proj _ i s := p | return none
  let s ← head s
  let some k ← fieldsOfConstructor? s | return none
  return some (s.getAppArgs[k + i]!.beta args)

/-- A discriminant with its constructor, the numbers in it, and those in the tuples in it. -/
partial def fields (e : Lean.Expr) : ValueM Lean.Expr := do
  if !e.hasFVar then return e
  if let some v ← value? e then return v
  let v ← head e
  let some k ← fieldsOfConstructor? v | return v
  let args := v.getAppArgs
  let known ← (args.drop k).mapM fun a => do
    if ← isProof a then return a
    let ty ← whnfR (← inferType a)
    if [``Prod, ``MProd, ``PProd].any ty.isAppOf then fields a else return (← value? a).getD a
  return mkAppN v.getAppFn (args.take k ++ known)

/-- The value of the condition `e` of type `Bool`. -/
partial def decided? (e : Lean.Expr) : ValueM (Option Bool) := do
  let e ← replaceValues value? e
  if e.hasFVar || e.hasMVar then return none
  let v ← whnf e
  return if v.isConstOf ``Bool.true then some true else if v.isConstOf ``Bool.false then some false else none

/-- The branch of an `if` or a `bif` at the head of `e`, where the condition is decided by `decided?`. -/
partial def branch? (decided? : Lean.Expr → ValueM (Option Bool)) (e : Lean.Expr) : ValueM (Option Lean.Expr) := do
  let args := e.getAppArgs
  if (e.isAppOf ``ite || e.isAppOf ``dite) && args.size ≥ 5 then
    let (p, inst) := (args[1]!, args[2]!)
    let some b ← decided? (mkApp2 (mkConst ``Decidable.decide) p inst) | return none
    let branch := if b then args[3]! else args[4]!
    if e.isAppOf ``ite then return some (mkAppN branch (args.drop 5)).headBeta
    let proof := mkApp3 (mkConst (if b then ``of_decide_eq_true else ``of_decide_eq_false)) p inst (← mkEqRefl (toExpr b))
    return some (mkAppN branch (#[proof] ++ args.drop 5)).headBeta
  if e.isAppOf ``cond && args.size ≥ 4 then
    let some b ← decided? args[1]! | return none
    return some (mkAppN (if b then args[2]! else args[3]!) (args.drop 4)).headBeta
  return none

end

/-- `x`, or `none` where it is too deep to compute: a value decides which kernels are left out, and none has to be. -/
def orUnknown {α : Type} (x : ValueM (Option α)) : ValueM (Option α) :=
  tryCatchRuntimeEx x fun ex => if ex.isMaxRecDepth then return none else throw ex

/-- `x` with definitions unfolded; `none` where it is too deep, or takes more than a hundredth of `maxHeartbeats` (of its default where there is
no limit): a program may count to a large number, which is not worth the time here. -/
def bounded {α : Type} (x : ValueM (Option α)) : ValueM (Option α) := do
  let limit := (← readThe Core.Context).maxHeartbeats
  let limit := (if limit == 0 then 200000 * 1000 else limit) / 100
  let start ← IO.getNumHeartbeats
  let x := withTheReader Core.Context (fun c => { c with initHeartbeats := start, maxHeartbeats := max 1 limit }) (withTransparency .default x)
  let v? ← tryCatchRuntimeEx (some <$> orUnknown x) fun ex => if ex.isMaxHeartbeat then return none else throw ex
  -- the limit of the declaration itself is no unknown value
  if v?.isNone then Core.checkSystem "the value of a term"
  return v?.join

end Value

/-- **The value of `e`**, a number, a `Bool` or a constructor of an enumeration, where it is known (`Value.value?`) and not too long to compute. -/
def valueOf? (e : Lean.Expr) : ValueM (Option Lean.Expr) := do
  let v ← Value.bounded (Value.value? e)
  if v.isNone && e.hasFVar then modify fun s => { s with values := s.values.insert e none }
  return v

/-- The value of the condition `e` of type `Bool` when it is known. -/
def condition? (e : Lean.Expr) : ValueM (Option Bool) := Value.bounded (Value.decided? e)

/-- The term with a decided `if` or `bif`, or a `match` on constructors, at its head reduced. -/
def reduceHead? (e : Lean.Expr) : ValueM (Option Lean.Expr) := do
  if let some e' ← Value.branch? condition? e then return some e'
  if (← isMatcherApp e) then
    return ← Value.orUnknown do
      match ← reduceMatcher? e with
      | .reduced e' => return some e'
      | _ => return none
  return none

/-- **`e` with the numbers in it that are known** (`valueOf?`): `e` itself, or the fields of the structure that it is, also of one that is not made
here (`(2, (f p).2)` for the pair `f p`). -/
partial def withKnownFields (e : Lean.Expr) : ValueM Lean.Expr := do
  if let some v ← valueOf? e then return v
  let e' ← whnfR e
  if let .const n us := e'.getAppFn then
    if let some (.ctorInfo c) := (← getEnv).find? n then
      if e'.getAppNumArgs == c.numParams + c.numFields then
        let args := e'.getAppArgs
        let fields ← (args.drop c.numParams).mapM fun a => do if ← isProof a then return a else withKnownFields a
        return mkAppN (mkConst n us) (args.take c.numParams ++ fields)
  let ty ← whnfR (← inferType e)
  let .const S us := ty.getAppFn | return e
  let env ← getEnv
  unless isStructure env S && !isClass env S && !(← isProp ty) do return e
  let some (.inductInfo info) := env.find? S | return e
  if info.isRec || info.numIndices != 0 then return e
  let c := getStructureCtor env S
  let projs := Array.ofFn fun i : Fin c.numFields => Lean.Expr.proj S i.val e
  let fields ← projs.mapM fun a => do if ← isProof a then return a else withKnownFields a
  return if fields == projs then e else mkAppN (mkConst c.name us) (ty.getAppArgs ++ fields)

/-- **Read `e`** for the launches of the declaration `root` at the scalar `R` (see the module documentation). -/
partial def collect (root : Name) (pos : Nat × Nat) (e : Lean.Expr) : CollectM Unit := do
  if let some b := (← get).seen[e]? then
    if b then modify fun s => { s with met := true }
    return
  let before := (← get).met
  modify fun s => { s with met := false }
  collectNew e
  modify fun s => { s with seen := s.seen.insert e s.met, met := before || s.met }
where
  /-- `collect` of a term that was not read before. -/
  collectNew (e : Lean.Expr) : CollectM Unit := do
    if let some e' ← step? e then return ← collect root pos e'
    match e with
    | .lam n t b bi => withLocalDecl n bi t fun x => collect root pos (b.instantiate1 x)
    | .proj _ _ b => collect root pos b
    | .const .. | .app .. => do
      let args := e.getAppArgs
      let .const n _ := e.getAppFn | do
        collect root pos e.getAppFn
        for a in args do visit a
      if JitUnfold.launchFields.contains n && pos.2 < args.size then
        let l : Launch := ⟨args[pos.1]!, args[pos.2]!, ← getLCtx, ← getLocalInstances⟩
        modify fun s => { s with launches := s.launches.push l, met := true }
        for a in args.eraseIdx! pos.2 do visit a
        return
      let env ← getEnv
      if let some info := env.getProjectionFnInfo? n then
        if h : info.fromClass ∧ info.numParams < args.size then
          -- a method that is not looked through, of an instance that launches
          if let .const i _ := args[info.numParams].getAppFn then
            unless ← isPlainMethod e do call root i args[info.numParams].getAppArgs
      unless isInside env n do call root n args
      for a in args do visit a
    | _ => return
  /-- The constant `n` is looked through, or is local to `root`. -/
  isInside (env : Environment) (n : Name) : Bool := JitUnfold.isUnfolded env n || (root != n && root.isPrefixOf n)
  /-- **One step at the head of `e`**: `e` without a binder of a value, a `match` or an `if` that is decided, a field of a
  structure that is made here, the method of an instance (`KernelElem.run`), the definition of a constant that is
  looked through. `none` when there is none, also at a launch, which is never unfolded. -/
  step? (e : Lean.Expr) : CollectM (Option Lean.Expr) := do
    match e with
    | .letE _ _ v b _ => return some (b.instantiate1 v)
    | .mdata _ b => return some b
    | .const .. | .app .. => do
      let f := e.getAppFn
      if f.isLambda then return some e.headBeta
      if let some e' ← stepMatch? e then return some e'
      if let some e' ← reduceHead? e then return some e'
      let args := e.getAppArgs
      let .const n us := f | return none
      let env ← getEnv
      if JitUnfold.launchFields.contains n && pos.2 < args.size then return none
      if let some info := env.getProjectionFnInfo? n then
        if info.numParams < args.size && !(info.fromClass && !JitUnfold.isUnfolded env n) then
          -- no definition is unfolded below the projection: `(ops.launchNewPre …).1` would become the body of the instance
          let e' ← unfoldMethod e
          unless e' == e || e'.getAppFn.isProj do return some e'
      if isInside env n && (JitUnfold.isUnfolded env n || (JitUnfold.coverage env n).isSome) && !env.isProjectionFn n then
        JitUnfold.checkReadable n
        let some v := ((env.find? n).bind (·.value?)) | throwError "`{.ofConstName n}` has no definition"
        let ci ← getConstInfo n
        return some ((v.instantiateLevelParams ci.levelParams us).beta args)
      return none
    | _ => return none
  /-- **A `match`**, also one with discriminants that launch, `let (a, b, ()) := k.runAll …; …` or `match d, k.run … with`, reduced where
  what is known decides it. The discriminants that launch are read, and brought to constructors as far as they go (`expose`). What
  still launches in them is hidden in variables while the `match` is reduced, since the reduction would unfold a launch to a
  field of `KernelOps` that is no call which is recognised; then it is put back, so no variable is left in the result. Where
  that decides nothing, the numbers are computed (`withKnownFields`: `match f (d, k.run …) with | (2, y) => …`). `none` for a `match` that
  is not decided, of which all alternatives are read. -/
  stepMatch? (e : Lean.Expr) : CollectM (Option Lean.Expr) := do
    let some m ← matchMatcherApp? e | return none
    let discrs ← m.discrs.mapM fun d => do if ← launches d then expose d else return d
    if let some e' ← reduce m discrs then return some e'
    let known ← discrs.mapM fun d => withKnownFields d
    if known == discrs then return none
    reduce m known
  /-- The `match` with the discriminants `discrs` reduced, where what launches in them is hidden. -/
  reduce (m : MatcherApp) (discrs : Array Lean.Expr) : CollectM (Option Lean.Expr) := do
    let hidden := (← discrs.mapM parts).flatten.toList.eraseDups.toArray
    let decls : Array (Name × (Array Lean.Expr → CollectM Lean.Expr)) := hidden.map fun t => (`x, fun _ => inferType t)
    withLocalDeclsD decls fun xs => do
      -- all at once: one of them may be an operand of another
      let discrs := discrs.map (·.replace fun s => (hidden.idxOf? s).map (xs[·]!))
      return (← reduceHead? { m with discrs }.toExpr).map (·.replaceFVars xs hidden)
  /-- Read the argument `a`; whether it launches. -/
  launches (a : Lean.Expr) : CollectM Bool := do
    let before := (← get).met
    modify fun s => { s with met := false }
    visit a
    modifyGet fun s => (s.met, { s with met := before || s.met })
  /-- **The value of the term `e`, which launches, as far as it is known**: the steps of `step?` at its head, and in the fields of the
  constructor that they lead to. A launch is left as it is. -/
  expose (e : Lean.Expr) : CollectM Lean.Expr := do
    if let some e' ← step? e then return ← again e'
    if let some k ← fieldsOfConstructor? e then
      let mut args := e.getAppArgs
      for i in [k:args.size] do
        if ← launches args[i]! then args := args.set! i (← expose args[i]!)
      return mkAppN e.getAppFn args
    -- a field of a structure
    let field (s : Lean.Expr) (i : Nat) (rest : Array Lean.Expr) : CollectM (Option Lean.Expr) := do
      let s' ← if ← launches s then expose s else pure s
      let some k ← fieldsOfConstructor? s' | return none
      return some ((s'.getAppArgs[k + i]!).beta rest)
    if let .proj _ i s := e.getAppFn then
      if let some e' ← field s i e.getAppArgs then return ← again e'
    if let .const n _ := e.getAppFn then
      let env ← getEnv
      if JitUnfold.launchFields.contains n || (JitUnfold.coverage env n).isSome || (← isMatcherApp e) then return e
      if let some info := env.getProjectionFnInfo? n then
        let args := e.getAppArgs
        if h : info.numParams < args.size then
          if !info.fromClass then
            if let some e' ← field args[info.numParams] info.i (args.extract (info.numParams + 1) args.size) then return ← again e'
          else if ← isPlainMethod e then return ← again (← unfoldMethod e)
      else if let some e' ← withReducible (unfoldDefinition? e) then return ← again e'
    return e
  /-- `expose` after a step to `e`, which need not launch any more. -/
  again (e : Lean.Expr) : CollectM Lean.Expr := do if ← launches e then expose e else return e
  /-- The parts of a term from `expose` that launch, below its constructors. -/
  parts (e : Lean.Expr) : CollectM (Array Lean.Expr) := do
    unless ← launches e do return #[]
    let some k ← fieldsOfConstructor? e | return #[e]
    let args := e.getAppArgs
    return (← (args.extract k args.size).mapM parts).flatten
  /-- An argument: types, instances and proofs launch nothing. -/
  visit (a : Lean.Expr) : CollectM Unit := do
    unless a.isApp || a.isLambda || a.isLet || a.isConst || a.isMData || a.isProj do return
    let ty ← inferType a
    unless ty.isSort || (← isProp ty) || (← isClass? ty).isSome do collect root pos a
  /-- The method or field `e` with its instance or structure unfolded, as far as instances go; `e` itself, or a projection, when that is
  no value. -/
  unfoldMethod (e : Lean.Expr) : MetaM Lean.Expr := withReducibleAndInstances do
    let some e' ← unfoldDefinition? e | return e
    withConfig (fun c => { c with proj := .yes }) (whnfCore e')
  /-- The method `e` of an instance has, in that instance, a value that mentions no launch (`KernelElem.bufSize`). -/
  isPlainMethod (e : Lean.Expr) : CollectM Bool := do
    let e' ← unfoldMethod e
    if e' == e || e'.getAppFn.isProj then return false
    let env ← getEnv
    return e'.getUsedConstants.all fun n => !JitUnfold.launchFields.contains n && (JitUnfold.coverage env n).isNone
  /-- Report the call of the constant `n` with the arguments `args` when it launches. -/
  call (root n : Name) (args : Array Lean.Expr) : CollectM Unit := do
    if n == root then return
    if let some c := JitUnfold.coverage (← getEnv) n then
      let x := (n, ← covers n c args)
      modify fun s => { s with calls := if s.calls.contains x then s.calls else s.calls.push x, met := true }

/-! ### The declaration at given values -/

/-- A kernel term as a term of type `Kernel`: a per-element or a store kernel by its `toKernel`; `none` for another type. -/
def asKernel? (e : Lean.Expr) : MetaM (Option Lean.Expr) := do
  let ty ← whnfR (← inferType e)
  if ty.isConstOf ``Kernel then return e
  else if ty.isAppOf ``ElemKernel then return ← mkAppM ``ElemKernel.toKernel #[e]
  else if ty.isAppOf ``StoreKernel then return ← mkAppM ``StoreKernel.toKernel #[e]
  else return none

/-- **Run `x` on the declaration `n` applied** to the scalar `R` (nothing at a concrete scalar), the values `vals` of its
parameters, by name, the instances found at them, and variables for the rest, which `x` is given. -/
partial def withApplied {α : Type} (n : Name) (R : Option Lean.Expr) (vals : List (Name × Lean.Expr))
    (x : Array Lean.Expr → Lean.Expr → MetaM α) : MetaM α := do
  let ci ← getConstInfo n
  let us ← ci.levelParams.mapM fun _ => mkFreshLevelMVar
  let type := ci.type.instantiateLevelParams ci.levelParams us
  let (ms, bis, _) ← forallMetaTelescope type
  let names := ci.type.getForallBinderNames.toArray
  if let some R := R then
    let some i ← scalarParam? type | throwError "internal error: no scalar"
    unless ← isDefEq ms[i]! R do throwError "`{.ofConstName n}` does not take the scalar `{R}`"
  for (y, v) in vals do
    let some i := names.idxOf? y | throwError "`{.ofConstName n}` has no parameter `{y}`"
    unless ← isDefEq (← inferType ms[i]!) (← inferType v) <&&> isDefEq ms[i]! v do
      throwError "the parameter `{y}` of `{.ofConstName n}` has the type{indentExpr (← inferType ms[i]!)}\nand not the value{indentExpr v}"
  -- the instances that are determined by now; the others stay variables
  for (m, bi) in ms.zip bis do
    if bi.isInstImplicit then
      let ty ← instantiateMVars (← inferType m)
      if let some inst ← observing? (synthInstance ty) then
        let _ ← isDefEq m inst
  let rec go (i : Nat) (ys : Array Lean.Expr) : MetaM α := do
    if h : i < ms.size then
      let m ← instantiateMVars ms[i]
      if m.isMVar then
        withLocalDecl (names.getD i `x) (bis.getD i .default) (← instantiateMVars (← inferType m)) fun v => do
          m.mvarId!.assign v
          go (i + 1) (ys.push v)
      else go (i + 1) ys
    else x ys (← instantiateMVars (mkAppN (mkConst n us) ms))
  go 0 #[]

/-! ### The kernel of a launch, closed -/

/-- The run-time numbers of an open kernel term (its maximal open subterms of type `Nat`), and the open variables outside
them. -/
partial def openParts (e : Lean.Expr) : StateRefT (Array Lean.Expr × Array Lean.Expr) MetaM Unit := do
  if !e.hasFVar then return
  match e with
  | .lam n t b bi => withLocalDecl n bi t fun x => do
      openParts (b.instantiate1 x)
      modify fun (a, b) => (a.filter (!·.containsFVar x.fvarId!), b.filter (· != x))
  | .letE _ _ v b _ => openParts (b.instantiate1 v)
  | .mdata _ b | .proj _ _ b => openParts b
  | .fvar _ | .app .. => do
    let ty ← inferType e
    if ← isProp ty then return
    if (← whnfR ty).isConstOf ``Nat then
      unless (← get).1.contains e do modify fun (a, b) => (a.push e, b)
      return
    if e.isFVar then
      unless (← get).2.contains e do modify fun (a, b) => (a, b.push e)
    else do
      unless e.getAppFn.isConst do openParts e.getAppFn
      for a in e.getAppArgs do openParts a
  | _ => return

/-- `(d := …), (p := …)` for the variables `xs`. -/
def listHint (xs : Array Lean.Expr) : MetaM MessageData := do
  return MessageData.joinSep (← xs.toList.mapM fun x => do return m!"({← x.fvarId!.getUserName} := …)") m!" "

/-- A field of a structure that is made in place (`{ kernel := k, … }.kernel`, the kernel of a `Tensor.ofFnK`) as the value that it
was given. -/
def fieldOfMk? (e : Lean.Expr) : MetaM (Option Lean.Expr) := do
  let .const n _ := e.getAppFn | return none
  let some info := (← getEnv).getProjectionFnInfo? n | return none
  let args := e.getAppArgs
  let some s := args[info.numParams]? | return none
  let s ← whnfR s
  unless s.isAppOf info.ctorName do return none
  let some v := s.getAppArgs[info.numParams + info.i]? | return none
  return some (v.beta (args.extract (info.numParams + 1) args.size))

/-- **The closed kernels of the launch of `k`** in the declaration `n`, whose parameters without a value are `params`: the kernel
itself, or one per value of `holes` when it depends on one number computed at run time, also one computed from the parameters; none when it depends on a parameter
of `skip` (listed as `(B := _)`). Fails with what it depends on otherwise. -/
def closeKernel (n : Name) (params : Array Lean.Expr) (skip : List Name) (holes : List Nat) (k : Lean.Expr) :
    ValueM (Array Lean.Expr) := do
  let k₀ ← instantiateMVars k
  -- what it depends on may go by computing it (`Kernel.built`, `Kernel.memo`, a projection of a pair, the level of a state)
  let k ← replaceValues valueOf? k₀
  let k ← if k.hasFVar then whnfR k else pure k
  let k ← if k.hasFVar then Meta.transform k (pre := fun e => do return (← fieldOfMk? e).elim .continue .visit) else pure k
  let k ← replaceValues valueOf? k
  if !k.hasFVar then return #[k]
  let ((), nats, vars) ← (openParts k).run (#[], #[])
  let used := params.filter fun p => (nats ++ vars).any (·.containsFVar p.fvarId!)
  if ← used.anyM fun p => return skip.contains (← p.fvarId!.getUserName) then return #[]
  -- shown as it is written, without the term that keeps the kernel object built once
  let shown := if k₀.isAppOfArity ``Kernel.built 3 then k₀.getAppArgs[0]! else k₀
  let what := m!"`{.ofConstName n}` launches the kernel{indentExpr shown}\n"
  -- a parameter of a type without variables, of which values can be listed; the other numbers are computed at run time
  let listable ← used.filterM fun p => return !(← inferType p).hasFVar && !(← whnfR (← inferType p)).isSort
  let isListed (e : Lean.Expr) : Bool := (collectFVars {} e).fvarIds.all fun f => listable.contains (mkFVar f)
  let (named, rest) := nats.partition isListed
  let (namedVars, vars) := vars.partition isListed
  let toList := listable.filter fun p => (named ++ namedVars).any (·.containsFVar p.fvarId!)
  -- a parameter itself has its values listed by name; a number computed from the parameters may have them listed as `(_ := …)`
  let computed := named.filter (!·.isFVar)
  let byHole := !holes.isEmpty && nats.size == 1 && computed.size == 1 && namedVars.isEmpty && vars.isEmpty
  unless toList.isEmpty || byHole do
    if computed.size == 1 && nats.size == 1 && namedVars.isEmpty then
      throwError "{what}which depends on {toList.toList} through the number{indentExpr computed[0]!}\nlist the values of this number, \
        (_ := …), or those of the parameters, {← listHint toList}, or `_` as the value to leave the launch to the JIT at run time"
    throwError "{what}which depends on {toList.toList}: list the values to compile, {← listHint toList}, or `_` as the value to \
      leave the launch to the JIT at run time"
  unless vars.isEmpty do
    throwError "{what}which depends on {vars.toList}, known at run time only: give the attribute to the family of the kernel"
  let rest := if byHole then computed else rest
  let some num := rest[0]? | throwError "{what}which is not closed"
  if holes.isEmpty then
    throwError "{what}which depends on the run-time number{indentExpr num}\nlist the values to compile, (_ := …), or give \
      the attribute to the family of the kernel"
  if rest.size > 1 then
    throwError "{what}which depends on {rest.size} run-time numbers, {rest.toList}: give the attribute to the family of the kernel"
  holes.toArray.mapM fun v => do
    let k' := k.replace fun t => if t == num then some (mkNatLit v) else none
    if k'.hasFVar then throwError "{what}which depends on the run-time number{indentExpr num}\nalso inside a binder: give the \
      attribute to the family of the kernel"
    return k'

/-- **The closed kernels of the declaration `n`** at the scalar `R` with the values `vals` (see the module documentation), each with
its scalar (`none` for a family of kernels, which has none), and the calls of other declarations that launch (`Found.calls`):
the kernels it launches, each once, or the kernel itself when `n` is a family of kernels. -/
def kernelsOf (n : Name) (R : Option Lean.Expr) (vals : List (Name × Lean.Expr)) (skip : List Name) (holes : List Nat) :
    MetaM (Array (Option Lean.Expr × Lean.Expr) × Array (Name × Bool)) :=
  withApplied n R vals fun params e => do
    if let some k ← asKernel? e then
      unless params.isEmpty do
        throwError "`{.ofConstName n}` is a family of kernels with the open parameters {params.toList}: list the values to \
          compile, {← listHint params}"
      return (#[(none, k)], #[])
    JitUnfold.checkReadable n
    let some e' ← delta? e | throwError "`{.ofConstName n}` has no definition"
    let read : ValueM (Array (Option Lean.Expr × Lean.Expr) × Array (Name × Bool)) := do
      let ((), found) ← (collect n (← launchPositions) e'.headBeta).run {}
      let mut out := #[]
      for l in found.launches do
        for k in ← withLCtx l.lctx l.insts <| closeKernel n params skip holes l.kernel do
          -- the launches of one kernel, on several paths or with other arguments, are one entry
          unless out.contains (some l.scalar, k) do out := out.push (some l.scalar, k)
      return (out, found.calls)
    read.run' {}

end NumLean.KernelLang.Host.Jit
