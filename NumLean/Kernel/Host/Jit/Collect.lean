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
   values do not decide. A call of another declaration that launches (`JitUnfold.coverage`) is reported, with whether its kernels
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

/-- A launch that was found: the scalar and the kernel. -/
structure Launch where
  /-- The scalar. -/
  scalar : Lean.Expr
  /-- The kernel, a term of type `Kernel`. -/
  kernel : Lean.Expr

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

/-- The programs that read a declaration. -/
abbrev CollectM : Type → Type := StateRefT Found MetaM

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

/-- The term with a decided `if`, a `match` on a constructor or a projection of a structure at its head reduced. -/
def reduceHead? (e : Lean.Expr) : MetaM (Option Lean.Expr) := do
  if e.isAppOfArity ``ite 5 || e.isAppOfArity ``dite 5 then
    let args := e.getAppArgs
    if args[1]!.hasFVar || args[1]!.hasMVar then return none
    let d ← withAtLeastTransparency .default (whnf args[2]!)
    if d.isAppOfArity ``Decidable.isTrue 2 then
      return some (if e.isAppOf ``ite then args[3]! else (mkApp args[3]! d.appArg!).headBeta)
    if d.isAppOfArity ``Decidable.isFalse 2 then
      return some (if e.isAppOf ``ite then args[4]! else (mkApp args[4]! d.appArg!).headBeta)
    return none
  if (← isMatcherApp e) then
    match ← reduceMatcher? e with
    | .reduced e' => return some e'
    | _ => return none
  return none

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
  collectNew (e : Lean.Expr) : CollectM Unit := do match e with
    | .lam n t b bi => withLocalDecl n bi t fun x => collect root pos (b.instantiate1 x)
    | .letE _ _ v b _ => collect root pos (b.instantiate1 v)
    | .mdata _ b | .proj _ _ b => collect root pos b
    | .const .. | .app .. => do
      let f := e.getAppFn
      if f.isLambda then return ← collect root pos e.headBeta
      if ← matchOnLaunch e then return
      if let some e' ← reduceHead? e then return ← collect root pos e'
      let args := e.getAppArgs
      let .const n us := f | do
        collect root pos f
        for a in args do visit a
      let env ← getEnv
      if JitUnfold.launchFields.contains n && pos.2 < args.size then
        modify fun s => { s with launches := s.launches.push ⟨args[pos.1]!, args[pos.2]!⟩, met := true }
        for a in args.eraseIdx! pos.2 do visit a
        return
      -- a field of a structure that is made here, or the method of an instance (`KernelElem.run`)
      if let some info := env.getProjectionFnInfo? n then
        if h : info.numParams < args.size then
          unless info.fromClass && !JitUnfold.isUnfolded env n do
            -- no definition is unfolded below the projection: `(ops.launchNewPre …).1` would become the body of the instance
            let e' ← withReducibleAndInstances do
              match ← unfoldDefinition? e with
              | some e' => withConfig (fun c => { c with proj := .yes }) (whnfCore e')
              | none => return e
            unless e' == e || e'.getAppFn.isProj do return ← collect root pos e'
          if info.fromClass then
            -- a method that is not looked through, of an instance that launches
            if let .const i _ := args[info.numParams].getAppFn then
              unless ← isPlainMethod e do call root i args[info.numParams].getAppArgs
      if JitUnfold.isUnfolded env n || (root != n && root.isPrefixOf n) then
        if ← pure (JitUnfold.isUnfolded env n) <||> pure (JitUnfold.coverage env n).isSome then
          unless env.isProjectionFn n do
            JitUnfold.checkReadable n
            let some v := ((env.find? n).bind (·.value?)) | throwError "`{.ofConstName n}` has no definition"
            let ci ← getConstInfo n
            return ← collect root pos ((v.instantiateLevelParams ci.levelParams us).beta args)
      else call root n args
      for a in args do visit a
    | _ => return
  /-- **A `match` with discriminants that launch**, `let (a, b, ()) := k.runAll …; …`: these discriminants are read, and the `match`
  goes on with a variable in the place of each. So it is reduced where the others decide it (`match d, k.run … with` at a listed
  `d`: the alternatives that are not taken are not read), or by the projections of a tuple, and read with all its
  alternatives where nothing decides it. The launch itself is not reduced: that would unfold it to a field of `KernelOps`
  that is no call which is recognised. Whether it was such a `match`. -/
  matchOnLaunch (e : Lean.Expr) : CollectM Bool := do
    let some m ← matchMatcherApp? e (alsoCasesOn := true) | return false
    let before := (← get).met
    let mut launching := #[]
    for d in m.discrs do
      modify fun s => { s with met := false }
      visit d
      launching := launching.push (← get).met
    let some i₀ := launching.idxOf? true | do
      modify fun s => { s with met := before }
      return false
    modify fun s => { s with met := true }
    let rec go (i : Nat) (ds : Array Lean.Expr) : CollectM Unit := do
      if h : i < ds.size then
        if launching[i]! then
          withLocalDeclD `x (← inferType ds[i]) fun x => go (i + 1) (ds.set i x)
        else go (i + 1) ds
      else
        if let some e' ← reduceHead? { m with discrs := ds }.toExpr then return ← collect root pos e'
        for a in m.alts ++ m.remaining do visit a
    go i₀ m.discrs
    return true
  /-- An argument: types, instances and proofs launch nothing. -/
  visit (a : Lean.Expr) : CollectM Unit := do
    unless a.isApp || a.isLambda || a.isLet || a.isConst || a.isMData || a.isProj do return
    let ty ← inferType a
    unless ty.isSort || (← isProp ty) || (← isClass? ty).isSome do collect root pos a
  /-- The method `e` of an instance has, in that instance, a value that mentions no launch (`KernelElem.bufSize`). -/
  isPlainMethod (e : Lean.Expr) : CollectM Bool := do
    let e' ← withReducibleAndInstances do
      let some e' ← unfoldDefinition? e | return e
      withConfig (fun c => { c with proj := .yes }) (whnfCore e')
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
    MetaM (Array Lean.Expr) := do
  let k₀ ← instantiateMVars k
  -- what it depends on may go by computing it (`Kernel.built`, `Kernel.memo`, a projection of a pair)
  let k ← if k₀.hasFVar then whnfR k₀ else pure k₀
  let k ← if k.hasFVar then Meta.transform k (pre := fun e => do return (← fieldOfMk? e).elim .continue .visit) else pure k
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
    let ((), found) ← (collect n (← launchPositions) e'.headBeta).run {}
    let mut out := #[]
    for l in found.launches do
      for k in ← closeKernel n params skip holes l.kernel do
        -- the launches of one kernel, on several paths or with other arguments, are one entry
        unless out.contains (some l.scalar, k) do out := out.push (some l.scalar, k)
    return (out, found.calls)

end NumLean.KernelLang.Host.Jit
