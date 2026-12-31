/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Lean
public import NumLean.Meta.NumLit
public meta import NumLean.Meta.NumLit
public import NumLean.Kernel.OfFn
public import NumLean.Kernel.OfFn.Internal.ComplexRules
public import NumLean.Kernel.OfFn.Internal.Rules
public import NumLean.Kernel.OfFn.Internal.Lookup

/-!
# The translator of `compile_ofFn`

`compileOfFn` proves a goal `OfFnKernel R f`: it translates the body of `f` to the IR of a per-element kernel and
proves, with the step lemmas of `Kernel/OfFn/Internal/Rules.lean`, that the work item `j` computes `f j`.

**Two passes.** The signature of the kernel (its parameters and its input buffers) is known only when the whole
body has been read, and every IR term mentions it. So the first pass reads the body and returns, for each node,
an `Emit`: a function that builds the IR term and its proof once the signature is known. The first pass also
collects the parameters (the closed scalar and natural subterms, computed by the caller) and the buffers (the
captured tensors that the body reads).

**Encodings** (see `Rules.lean`): a scalar is itself, a natural number `n` is `(n : Int)`, an index `t` is the
position `((toFin t).val : Int)`, a decidable proposition `p` is `decide p`. An index of a product is kept as its
two components (`IdxRep.pair`) until a load needs its position.

**Binders.** The work item `j`, the variables of the `let`s of the body and the hypotheses of the `dite`s are free
variables of the first pass; the second pass runs with the same local declarations (`withExistingLocalDecls`), so
the proofs can abstract them.
-/

public section

namespace NumLean.KernelLang.Compile

open Lean Meta Elab

/-- What the second pass needs: the signature and the context of the work item. -/
structure ECtx where
  /-- The scalar, its `ROps` instance, the family of small tensors and its instance. -/
  ctx4 : Array Lean.Expr := #[]
  /-- The signature `Sig.mk params bufs []`. -/
  S : Lean.Expr
  /-- The context `Ctx.mk params views gid odims` of the work item. -/
  c : Lean.Expr
  /-- The tuple of the parameters. -/
  params : Lean.Expr
  /-- The views of the buffers. -/
  views : Lean.Expr
  /-- The extents of the axes of the launch, `sh.toList`. -/
  odims : Lean.Expr
  /-- The IR types of the parameters, in order. -/
  paramTys : List Lean.Expr
  /-- The IR types of the buffers, in order. -/
  bufTys : List Lean.Expr

/-- The second pass of one node: its IR term and the proof that it evaluates to the encoding of the Lean term. -/
abbrev Emit := ECtx → MetaM (Lean.Expr × Lean.Expr)

/-- A captured value: a parameter of the kernel. -/
structure Param where
  /-- The value, of the IR type `ty` in the model. -/
  val : Lean.Expr
  /-- The IR type, `Ty.real` or `Ty.int`. -/
  ty : Lean.Expr

/-- A complex scalar over `R`: its type and the instances `RCOps R K` and `ComplexPairMapArith R K`. -/
structure Complex where
  K : Lean.Expr
  instRC : Lean.Expr
  instArith : Lean.Expr

/-- The state of the first pass. -/
structure St where
  params : Array Param := #[]
  /-- The captured tensors, by position. -/
  bufs : Array Lean.Expr := #[]
  /-- Per buffer: its input (an `AnyBuf` term) and its IR type. A buffer of reals is a captured tensor `x`, its
  input `AnyBuf.ofTensor (flatT x)`; a buffer of integers is a lookup table, its input `AnyBuf.ofLookupMap`. -/
  bufIns : Array (Lean.Expr × Lean.Expr) := #[]
  /-- The local declarations the first pass introduced, in order. -/
  decls : Array LocalDecl := #[]
  /-- The types that were asked whether they are complex scalars over `R`, with their instances. -/
  complexTys : Array (Lean.Expr × Option Complex) := #[]

/-- The scope of a node: the locals of the IR and their environment. -/
structure Scope where
  /-- The IR types of the locals, innermost first. -/
  tys : List Lean.Expr := []
  /-- The `let`-bound free variables, innermost first, with their IR types. -/
  vars : List FVarId := []
  /-- The environment, `(y₀, (y₁, …, ()))`. -/
  ρ : Lean.Expr

/-- The index of the work item and the facts of the goal. -/
structure Info where
  R : Lean.Expr
  /-- The storage of the scalar. -/
  Rs : Lean.Expr
  instROps : Lean.Expr
  Rt : Lean.Expr
  instST : Lean.Expr
  /-- The free variables bound by the first pass: a term without them is closed (a parameter). -/
  locals : Array FVarId
  /-- The representation of the index of the work item. -/
  item : FVarId
  /-- The IR type of the element the kernel returns: `Ty.real`, or `Ty.arr s` for a small tensor. -/
  outTy : Lean.Expr := mkConst ``Ty.real
  /-- For a small tensor result: its rank and shape and its number of components. -/
  outShape : Option (Lean.Expr × Lean.Expr × Nat) := none

/-- An index as the first pass keeps it. -/
inductive IdxRep where
  /-- An index with its position. -/
  | leaf (e : Emit)
  /-- A pair `t`, as its two components: `t.1` and `t.2`, of the index type `A × B` with `nB` indices in `B`. -/
  | pair (t nB : Lean.Expr) (a b : IdxRep)

abbrev CM := ReaderT (Info × Scope) (StateRefT St MetaM)

meta section

/-! ### Building terms -/

def tyReal : Lean.Expr := mkConst ``Ty.real
def tyInt : Lean.Expr := mkConst ``Ty.int

def listTy : List Lean.Expr → Lean.Expr
  | [] => mkApp (mkConst ``List.nil [0]) (mkConst ``Ty)
  | x :: xs => mkApp3 (mkConst ``List.cons [0]) (mkConst ``Ty) x (listTy xs)

/-- The proof `pf` with its type stated as `ty` (a proposition): `@id ty pf`. -/
def hint (pf ty : Lean.Expr) : Lean.Expr := mkApp2 (mkConst ``id [Level.zero]) ty pf

/-- The variable number `i` (innermost first) of the context `tys`, of type `Var tys τ`. -/
def mkVar : List Lean.Expr → Nat → MetaM Lean.Expr
  | τ :: tail, 0 => pure (mkApp2 (mkConst ``Var.here) τ (listTy tail))
  | σ :: tail, i + 1 => do
    let v ← mkVar tail i
    let τ := (tail[i]?).getD tyReal
    pure (mkApp4 (mkConst ``Var.there) τ σ (listTy tail) v)
  | [], _ => throwError "compile_ofFn: internal error: a variable out of its context"

/-- `e.eval c ρ = rhs`. -/
def evalEq (ec : ECtx) (ρ e rhs : Lean.Expr) : MetaM Lean.Expr := do
  -- `e : Expr S Γ τ`, built directly: no unification
  let ty ← inferType e
  let Γ := ty.getAppArgs[1]!; let τ := ty.getAppArgs[2]!
  let lhs := mkAppN (mkConst ``Expr.eval) (ec.ctx4 ++ #[ec.S, Γ, ec.c, ρ, τ, e])
  let denote := mkApp4 (mkConst ``Ty.denote) ec.ctx4[0]! ec.ctx4[2]! ec.ctx4[3]! τ
  return mkApp3 (mkConst ``Eq [1]) denote lhs rhs

/-- `((n : Nat) : Int)`. -/
def natEnc (n : Lean.Expr) : Lean.Expr := mkApp3 (mkConst ``Nat.cast [0]) (mkConst ``Int) (mkConst ``instNatCastInt) n

/-- `((toFin t).val : Int)`. -/
def idxEnc (t : Lean.Expr) : MetaM Lean.Expr := do
  return natEnc (← mkAppM ``Fin.val #[← mkAppM ``IndexType.toFin #[t]])

/-- A proof by reflexivity of `e.eval c ρ = rhs`: the IR term evaluates to `rhs` by unfolding. -/
def rflEval (ec : ECtx) (ρ e rhs : Lean.Expr) : MetaM Lean.Expr := do
  return hint (← mkEqRefl rhs) (← evalEq ec ρ e rhs)

/-! ### The first pass -/

def scope : CM Scope := return (← read).2
def info : CM Info := return (← read).1

/-- The type is the scalar `R`, up to reducible unfolding (a small tensor is not unfolded: at a float its
storage is a family of types that is expensive to reduce). -/
def isScalar (t : Lean.Expr) : CM Bool := do
  if t.isAppOf ``SmallTensor || t.isAppOf ``Tensor then return false
  withReducible (isDefEq t (← info).R)

/-- The type `t` is a complex scalar over `R`: not `R` itself, with instances of `RCOps R t` and
`ComplexPairMapArith R t`. -/
def complex? (t : Lean.Expr) : CM (Option Complex) := do
  let t ← instantiateMVars t
  if t.hasLooseBVars || t.isForall || t.isSort then return none
  let c := t.getAppFn
  if [``SmallTensor, ``Tensor, ``Fin, ``Nat, ``Int, ``Bool, ``Prod].any c.isConstOf then return none
  if let some (_, r) := (← get).complexTys.find? (·.1 == t) then return r
  let i ← info
  let r ← (do
    unless (← inferType t).isSort do return none
    if ← withReducible (isDefEq t i.R) then return none
    try
      let fieldOps ← mkAppOptM ``ROps.toFieldOps #[i.R, i.instROps]
      let .some rc ← trySynthInstance (← mkAppOptM ``RCOps #[i.R, t, fieldOps]) | return none
      let .some ar ← trySynthInstance (← mkAppOptM ``ComplexPairMapArith #[i.R, t, i.instROps, rc]) | return none
      return some { K := t, instRC := rc, instArith := ar : Complex }
    catch _ => return none)
  modify fun st => { st with complexTys := st.complexTys.push (t, r) }
  return r

/-- No variable of the first pass occurs in `e`: it is computed by the caller. -/
def isClosed (e : Lean.Expr) : CM Bool := do
  let l := (← info).locals
  return !e.hasAnyFVar (fun fv => l.contains fv)

/-- Under a new local declaration of the first pass. -/
def withLocal {α : Type} (n : Name) (ty : Lean.Expr) (k : Lean.Expr → CM α) : CM α := do
  withLocalDeclD n ty fun x => do
    let d ← x.fvarId!.getDecl
    modify fun st => { st with decls := st.decls.push d }
    withReader (fun (i, s) => ({ i with locals := i.locals.push x.fvarId! }, s)) (k x)

/-- A parameter with the value `val` of the IR type `ty`: an `Emit` of `param i`, by reflexivity. -/
def addParam (val ty : Lean.Expr) : CM Emit := do
  let st ← get
  let i ← match st.params.findIdx? (fun p => p.val == val) with
    | some i => pure i
    | none => do
      set { st with params := st.params.push { val, ty } }
      pure st.params.size
  let sc ← scope
  return fun ec => do
    let v ← mkVar ec.paramTys i
    let e := mkApp4 (mkConst ``Expr.param) ec.S (listTy sc.tys) ty v
    return (e, ← rflEval ec sc.ρ e val)

def addBufWith (key any ty : Lean.Expr) : CM Nat := do
  let st ← get
  match st.bufs.findIdx? (· == key) with
  | some i => pure i
  | none =>
    set { st with bufs := st.bufs.push key, bufIns := st.bufIns.push (any, ty) }
    pure st.bufs.size

/-- A captured tensor of reals as a buffer. -/
def addBuf (x : Lean.Expr) : CM Nat := do
  addBufWith x (← mkAppM ``AnyBuf.ofTensor #[← mkAppM ``flatT #[x]]) tyReal

def unsupported {α : Type} (what : String) (e : Lean.Expr) : CM α :=
  throwError "compile_ofFn: unsupported {what}{indentExpr e}\nThe body of the function may use: `let`, \
    `if`/`dite`, `+ - * /`, unary `-`, `x ^ n` (a literal `n : Nat`), \
    `ROps.exp`/`log`/`sqrt`/`sin`/`cos`/`tanh`/`abs`/`min`/`max`, `RCOps.cexp`, numeric literals, \
    reads `x[t]` of captured tensors of scalars, and on indices `Fin.val`, `Fin.succ`, `Fin.castSucc`, \
    `Fin.mk`, pairs and their projections (of a branch of pairs too), natural numbers with `+ - * / %`, comparisons, `¬ ∧ ∨`, \
    folds `Fin.foldl`, small tensors of literal shapes; closed subterms are computed by the caller. Other \
    definitions are unfolded."

/-- `e` with its head definition unfolded, if it has one. A field of an instance that is a variable (`ROps.tanh`
of a generic scalar) is not unfolded: there is nothing to translate. -/
def unfold? (e : Lean.Expr) : MetaM (Option Lean.Expr) := do
  let e' := e.headBeta
  if e' != e then return some e'
  -- a `match` on a literal, a projection of a constructor
  let e' ← whnfCore e
  if e' != e then return some e'
  let r ← match ← unfoldProjInst? e with
    | some e'' => pure (some e''.headBeta)
    | none => do return (← unfoldDefinition? e).map (·.headBeta)
  match r with
  | some e'' => if e''.getAppFn.isProj || e''.getAppFn.isFVar then return none else return some e''
  | none => return none

initialize arityCache : IO.Ref (Std.HashMap Name Nat) ← IO.mkRef {}

/-- The number of arguments of a constant (cached: the step lemmas are fixed). -/
def arity (n : Name) : MetaM Nat := do
  if let some a := (← arityCache.get).get? n then return a
  let a ← forallTelescope (← getConstInfo n).type fun xs _ => return xs.size
  arityCache.modify (·.insert n a)
  return a

/-- A node built from one step lemma: the IR term `mk irs` and the proof `lemma proofs`, the context of the lemma
given explicitly. -/
def node (lemmaName : Name) (mk : ECtx → List Lean.Expr → MetaM Lean.Expr) (args : List Emit) : CM Emit := do
  let sc ← scope
  let n ← arity lemmaName
  return fun ec => do
    let rs ← args.mapM (· ec)
    let ir ← mk ec (rs.map (·.1))
    -- the context of every step lemma, given: `{R} [ROps R] {Rt} [SmallTensorOps R Rt] {S} {Γ} {c} {ρ}`
    let pre : Array (Option Lean.Expr) :=
      (ec.ctx4 ++ #[ec.S, listTy sc.tys, ec.c, sc.ρ]).map some
    let hyps := (rs.map (·.2)).toArray.map some
    let mid := Array.replicate (n - pre.size - hyps.size) none
    let pf ← mkAppOptM lemmaName (pre ++ mid ++ hyps)
    return (ir, pf)

def irRBin (op : Name) : ECtx → List Lean.Expr → MetaM Lean.Expr := fun ec xs => do
  let Γ ← pure (← inferType xs[0]!).getAppArgs[1]!
  return mkApp5 (mkConst ``Expr.rbin) ec.S Γ (mkConst op) xs[0]! xs[1]!

def irRUn (op : Name) : ECtx → List Lean.Expr → MetaM Lean.Expr := fun ec xs => do
  let Γ ← pure (← inferType xs[0]!).getAppArgs[1]!
  return mkApp4 (mkConst ``Expr.runa) ec.S Γ (mkConst op) xs[0]!

def irIBin (op : Name) : ECtx → List Lean.Expr → MetaM Lean.Expr := fun ec xs => do
  let Γ ← pure (← inferType xs[0]!).getAppArgs[1]!
  return mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst op) xs[0]! xs[1]!

def irCmp (ctor op : Name) : ECtx → List Lean.Expr → MetaM Lean.Expr := fun ec xs => do
  let Γ ← pure (← inferType xs[0]!).getAppArgs[1]!
  return mkApp5 (mkConst ctor) ec.S Γ (mkConst op) xs[0]! xs[1]!

/-- The call of a primitive of one real. -/
def irPrim (prim : Name) (τ : Lean.Expr) : ECtx → List Lean.Expr → MetaM Lean.Expr := fun ec xs => do
  let Γ ← pure (← inferType xs[0]!).getAppArgs[1]!
  let ea := mkApp4 (mkConst ``Prod.mk [2, 2]) (mkApp3 (mkConst ``Expr) ec.S Γ tyReal) (mkConst ``PUnit [3])
    xs[0]! (mkConst ``PUnit.unit [3])
  return mkAppN (mkConst ``Prim.call) #[listTy [tyReal], τ, mkConst prim, ec.S, Γ, ea]

/-- `thm` with the explicit arguments `args` in order and the implicit arguments `named` by name; instances are
synthesized and the rest is found by unification. -/
def applyNamed (thm : Name) (named : List (Name × Lean.Expr)) (args : List Lean.Expr) : MetaM Lean.Expr := do
  let (binders, _) ← forallTelescope (← getConstInfo thm).type fun xs _ => do
    return (← xs.mapM fun x => do let d ← x.fvarId!.getDecl; return (d.userName, d.binderInfo), ())
  let mut rest := args
  let mut opts : Array (Option Lean.Expr) := #[]
  for (n, bi) in binders do
    if bi.isExplicit then
      match rest with
      | a :: as => opts := opts.push (some a); rest := as
      | [] => throwError "compile_ofFn: internal error: the arguments of {thm}"
    else opts := opts.push (named.lookup n)
  mkAppOptM thm opts

def irLitInt (S Γ : Lean.Expr) (n : Int) : Lean.Expr := mkApp3 (mkConst ``Expr.litInt) S Γ (toExpr n)

/-- A natural literal `n` as an integer node. -/
def natLit (n : Nat) : CM Emit := do
  let sc ← scope
  return fun ec => do
    let e := irLitInt ec.S (listTy sc.tys) n
    return (e, ← rflEval ec sc.ρ e (natEnc (mkRawNatLit n)))

/-- The operations of `ROps` with a step lemma: the lemma, the IR operation, binary or not. -/
def rops : List (Name × Name × Bool) :=
  [(``Lemmas.exp, ``RUn.exp, false), (``Lemmas.log, ``RUn.log, false), (``Lemmas.sqrt, ``RUn.sqrt, false),
   (``Lemmas.sin, ``RUn.sin, false), (``Lemmas.cos, ``RUn.cos, false), (``Lemmas.abs, ``RUn.abs, false),
   (``Lemmas.min, ``RBin.min, true), (``Lemmas.max, ``RBin.max, true)]

initialize headCache : IO.Ref (Std.HashMap Name (Option (Name × Nat))) ← IO.mkRef {}

/-- The head constant and the arity of the right side of a step lemma (cached). -/
def ropsHead? (lem : Name) : MetaM (Option (Name × Nat)) := do
  if let some h := (← headCache.get).get? lem then return h
  let h ← ropsHeadRaw? lem
  headCache.modify (·.insert lem h)
  return h

where ropsHeadRaw? (lem : Name) : MetaM (Option (Name × Nat)) := do
  let info ← getConstInfo lem
  forallTelescope info.type fun _ concl => do
    let some (_, _, rhs) := concl.eq? | return none
    return rhs.getAppFn.constName?.map (·, rhs.getAppNumArgs)

/-- The extents of a literal shape `s` (`h(3)`, `h(2, 2)`), by reduction; `none` if one is not a literal. -/
partial def shapeDims (sh : Lean.Expr) : MetaM (Option (List Nat)) := do
  let rec go (l : Lean.Expr) : MetaM (Option (List Nat)) := do
    let l ← whnf l
    if l.isAppOfArity ``List.nil 1 then return some []
    if l.isAppOfArity ``List.cons 3 then
      let some a := (← whnf l.appFn!.appArg!).rawNatLit? | return none
      let some t ← go l.appArg! | return none
      return some (a :: t)
    return none
  go (← mkAppM ``HTuple.toList #[sh])

/-- A small tensor type `SmallTensor R s` with a literal shape: its extents. -/
def smallDims? (ty : Lean.Expr) : MetaM (Option (List Nat)) := do
  let ty ← instantiateMVars ty
  unless ty.isAppOf ``SmallTensor do return none
  shapeDims ty.appArg!

/-- The literal value of a natural number, by reduction. -/
def natVal? (e : Lean.Expr) : MetaM (Option Nat) := do
  return (← whnf e).rawNatLit?

/-- **An `if` whose condition is closed and decided by reduction** (`4 * 3 < 13`, `(⟨1, _⟩ : Fin 3).val = 0`): the branch
it takes, the same term up to the reduction of `ite`/`dite` and of the instance of the condition, which the proofs of the
translation leave to the kernel of Lean. `none` for every other term. -/
def decideIte? (e : Lean.Expr) : CM (Option Lean.Expr) := do
  unless e.isAppOfArity ``ite 5 || e.isAppOfArity ``dite 5 do return none
  let args := e.getAppArgs
  let p := args[1]!; let inst := args[2]!
  unless ← isClosed p do return none
  let d ← whnfD (mkApp2 (mkConst ``Decidable.decide) p inst)
  let b ← if d.isConstOf ``Bool.true then pure true else if d.isConstOf ``Bool.false then pure false else return none
  let br := if b then args[3]! else args[4]!
  if e.isAppOfArity ``ite 5 then return some br
  let lit := mkConst (if b then ``Bool.true else ``Bool.false)
  let h := mkApp3 (mkConst (if b then ``of_decide_eq_true else ``of_decide_eq_false)) p inst
    (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) lit)
  return some (mkApp br h).headBeta

/-- The proof of `k < n` by `decide`, built directly (the kernel of Lean checks it). -/
def ltProof (k : Nat) (n : Lean.Expr) : Lean.Expr :=
  let lt := mkApp4 (mkConst ``LT.lt [0]) (mkConst ``Nat) (mkConst ``instLTNat) (mkNatLit k) n
  mkApp3 (mkConst ``of_decide_eq_true) lt (mkApp2 (mkConst ``Nat.decLt) (mkNatLit k) n)
    (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true))

/-- The position `⟨k, _⟩ : Fin N`. -/
def finLit (N k : Nat) : MetaM Lean.Expr := do
  -- the bound by `decide`, built directly (the kernel of Lean checks it)
  let lt := mkApp4 (mkConst ``LT.lt [0]) (mkConst ``Nat) (mkConst ``instLTNat) (mkNatLit k) (mkNatLit N)
  let pf := mkApp3 (mkConst ``of_decide_eq_true) lt (mkApp2 (mkConst ``Nat.decLt) (mkNatLit k) (mkNatLit N))
    (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true))
  return mkApp3 (mkConst ``Fin.mk) (mkNatLit N) (mkNatLit k) pf

/-- The IR `vofFn` of the components of the small tensor `x` (of `N` components, shape `sh` of rank `rk`), and the
proof that it evaluates to `x` (`Lemmas.vofFn`). -/
def vecOf (ec : ECtx) (sc : Scope) (comps : Array Emit) (x rk sh : Lean.Expr) (N : Nat) :
    MetaM (Lean.Expr × Lean.Expr) := do
  let rs ← comps.mapM (· ec)
  let Γ := listTy sc.tys
  let exprTy := mkApp3 (mkConst ``Expr) ec.S Γ tyReal
  let l ← mkListLit exprTy (rs.map (·.1)).toList
  let mut all : Lean.Expr := mkConst ``True.intro
  for (_, pk) in rs.reverse do
    all ← mkAppM ``And.intro #[pk, all]
  let allTy ← mkAppOptM ``AllComp #[none, none, none, none, ec.S, Γ, rk, sh, ec.c, sc.ρ, x, mkNatLit 0, l]
  let numel ← mkAppM ``HTuple.numel #[sh]
  let hl := hint (← mkEqRefl (mkNatLit N)) (← mkEq (← mkAppM ``List.length #[l]) numel)
  let pv ← mkAppM ``Lemmas.vofFn #[l, hl, hint all allTy]
  let fn ← mkAppOptM ``listExpr #[ec.S, Γ, numel, l]
  return (mkApp5 (mkConst ``Expr.vofFn) ec.S Γ rk sh fn, pv)

/-- `(a, b).1` is `a` and `(a, b).2` is `b`, through nested projections. -/
partial def reduceProjMk (e : Lean.Expr) : Lean.Expr :=
  let e := e.consumeMData
  if e.isAppOfArity ``Prod.fst 3 || e.isAppOfArity ``Prod.snd 3 then
    let p := reduceProjMk e.appArg!
    if p.isAppOfArity ``Prod.mk 4 then
      reduceProjMk (if e.isAppOfArity ``Prod.fst 3 then p.appFn!.appArg! else p.appArg!)
    else e
  else e

/-- A component of a branch of pairs, `(if c then a else b).1`: the branch of the components, `if c then a.1 else b.1`, with
the equality (`apply_ite`, `apply_dite`). -/
partial def projIte? (e : Lean.Expr) : MetaM (Option (Lean.Expr × Lean.Expr)) := do
  let some (fn, p) := (match e.consumeMData with
    | .proj ``Prod 0 a => some (``Prod.fst, a)
    | .proj ``Prod 1 a => some (``Prod.snd, a)
    | e => if e.isAppOfArity ``Prod.fst 3 then some (``Prod.fst, e.appArg!)
      else if e.isAppOfArity ``Prod.snd 3 then some (``Prod.snd, e.appArg!) else none) | return none
  let p := p.consumeMData
  let isIte := p.isAppOfArity ``ite 5
  unless isIte || p.isAppOfArity ``dite 5 do
    -- a component of a component, `(if c then a else b).2.1`: the inner one first
    let some (p', hp) ← projIte? p | return none
    let e₁ ← mkAppM fn #[p']
    let h₁ ← mkCongrArg (← withLocalDeclD `p (← inferType p) fun x => do mkLambdaFVars #[x] (← mkAppM fn #[x])) hp
    let some (e₂, h₂) ← projIte? e₁ | return none
    return some (e₂, ← mkEqTrans h₁ h₂)
  let args := p.getAppArgs
  let f ← withLocalDeclD `p args[0]! fun x => do mkLambdaFVars #[x] (← mkAppM fn #[x])
  let h ← mkAppOptM (if isIte then ``apply_ite else ``apply_dite)
    #[none, none, some f, some args[1]!, some args[2]!, some args[3]!, some args[4]!]
  let some (_, _, rhs) := (← inferType h).eq? | return none
  return some (← Core.betaReduce rhs, h)

mutual

/-- A natural number: an `int` node with the value `(e : Int)`. -/
partial def compileNat (e : Lean.Expr) : CM Emit := do
  let e := reduceProjMk e
  if let some n := NumLit.natLit? e then return ← natLit n
  if ← isClosed e then
    -- a closed number that reduces to a literal (`4 * 3`, `(toFin1 t).val`, a constant) is that literal
    if let some n ← natVal? e then
      let lit ← natLit n
      let sc ← scope
      return fun ec => do
        let (ir, pf) ← lit ec
        return (ir, hint pf (← evalEq ec sc.ρ ir (natEnc e)))
    return ← addParam (natEnc e) tyInt
  if let some e' ← decideIte? e then
    let em ← compileNat e'
    let sc ← scope
    return fun ec => do
      let (ir, pf) ← em ec
      return (ir, hint pf (← evalEq ec sc.ρ ir (natEnc e)))
  let bin (lem op : Name) : CM Emit := do
    let a ← compileNat e.appFn!.appArg!
    let b ← compileNat e.appArg!
    node lem (irIBin op) [a, b]
  if e.isAppOfArity ``HAdd.hAdd 6 then return ← bin ``Lemmas.natAdd ``IBin.add
  if e.isAppOfArity ``HMul.hMul 6 then return ← bin ``Lemmas.natMul ``IBin.mul
  if e.isAppOfArity ``HDiv.hDiv 6 then return ← bin ``Lemmas.natDiv ``IBin.div
  if e.isAppOfArity ``HMod.hMod 6 then return ← bin ``Lemmas.natMod ``IBin.mod
  -- a node of its own, not the selection that it unfolds to: the bounds analysis takes both arguments as bounds
  if e.isAppOfArity ``Min.min 4 || e.isAppOfArity ``Nat.min 2 then return ← bin ``Lemmas.natMin ``IBin.min
  if e.isAppOfArity ``Max.max 4 || e.isAppOfArity ``Nat.max 2 then return ← bin ``Lemmas.natMax ``IBin.max
  if e.isAppOfArity ``HSub.hSub 6 then
    let a ← compileNat e.appFn!.appArg!
    let b ← compileNat e.appArg!
    let sc ← scope
    return fun ec => do
      let (ea, ha) ← a ec
      let (eb, hb) ← b ec
      let Γ := listTy sc.tys
      let ir := mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.max)
        (mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.sub) ea eb) (irLitInt ec.S Γ 0)
      return (ir, ← mkAppM ``Lemmas.natSub #[ha, hb])
  if e.isAppOfArity ``Fin.val 2 then
    -- the position of an index of `Fin n` is its value
    let t := e.appArg!
    let emit ← linearize (← compileIdx t)
    let sc ← scope
    return fun ec => do
      let (ir, pf) ← emit ec
      return (ir, hint pf (← evalEq ec sc.ρ ir (natEnc e)))
  if e.isAppOfArity ``ite 5 then
    let args := e.getAppArgs
    let hc ← compileProp args[1]! args[2]!
    let a ← compileNat args[3]!
    let b ← compileNat args[4]!
    return ← node ``Lemmas.iteNat (fun ec xs => do
      let Γ := (← inferType xs[1]!).getAppArgs[1]!
      return mkApp6 (mkConst ``Expr.select) ec.S Γ tyInt xs[0]! xs[1]! xs[2]!) [hc, a, b]
  match ← unfold? e with
  | some e' => compileNat e'
  | none => unsupported "natural number" e

/-- An index `t : I`. -/
partial def compileIdx (t : Lean.Expr) : CM IdxRep := do
  let t := reduceProjMk t
  let i ← info
  if t.isFVarOf i.item then return ← itemRep
  -- the variable of a loop: an `int` local with the position of the index
  if let .fvar fv := t then
    let sc ← scope
    if let some k := sc.vars.idxOf? fv then
      return .leaf fun ec => do
        let v ← mkVar sc.tys k
        let ir := mkApp4 (mkConst ``Expr.var) ec.S (listTy sc.tys) tyInt v
        return (ir, ← rflEval ec sc.ρ ir (← idxEnc t))
  if ← isClosed t then
    return .leaf (← addParam (← idxEnc t) tyInt)
  -- an entry of a lookup map: a load of its table, a buffer of integers (`Lemmas.lookupGet`)
  if t.isAppOfArity ``Tensor.LookupMap.get 4 then
    let map := t.appFn!.appArg!
    unless ← isClosed map do unsupported "lookup map that the body computes" t
    let i0 ← info
    let any ← mkAppOptM ``AnyBuf.ofLookupMap #[i0.R, none, i0.Rt, i0.instST, none, none, none, none, map]
    let b ← addBufWith map any tyInt
    let off ← linearize (← compileIdx t.appArg!)
    let sc ← scope
    return .leaf fun ec => do
      let (eo, ho) ← off ec
      let bv ← mkVar ec.bufTys b
      let ir := mkApp5 (mkConst ``Expr.load) ec.S (listTy sc.tys) tyInt bv eo
      let lhs ← mkAppM ``Bufs.get #[bv, ← mkAppM ``Ctx.bufs #[ec.c]]
      let view ← mkAppM ``AnyBuf.view #[any]
      let hb := hint (← mkEqRefl view) (← mkEq lhs view)
      let ho := hint ho (← evalEq ec sc.ρ eo (natEnc (← mkAppM ``Fin.val #[t.appArg!])))
      return (ir, ← mkAppOptM ``Lemmas.lookupGet #[none, none, none, none, none, none, none, ec.S, listTy sc.tys,
        ec.c, sc.ρ, none, none, bv, map, hb, none, none, ho])
  if t.isAppOfArity ``Prod.mk 4 then
    let ty ← whnfR (← inferType t)
    let B := ty.appArg!
    let nB ← cardOf B
    return .pair t nB (← compileIdx t.appFn!.appArg!) (← compileIdx t.appArg!)
  if t.isAppOfArity ``Prod.fst 3 || t.isAppOfArity ``Prod.snd 3 then
    let fst := t.isAppOfArity ``Prod.fst 3
    let p := t.appArg!
    match ← compileIdx p with
    | .pair _ _ a b => return if fst then a else b
    | .leaf e =>
      let pty ← whnfR (← inferType p)
      let nB ← compileNat (← cardOf pty.appArg!)
      return .leaf (← node (if fst then ``Lemmas.fstOfPos else ``Lemmas.sndOfPos)
        (irIBin (if fst then ``IBin.div else ``IBin.mod)) [e, nB])
  if t.isAppOfArity ``Fin.succ 2 then
    let a ← linearize (← compileIdx t.appArg!)
    let sc ← scope
    return .leaf fun ec => do
      let (ea, ha) ← a ec
      let Γ := listTy sc.tys
      let ir := mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.add) ea (irLitInt ec.S Γ 1)
      let pf ← mkAppM ``Lemmas.finSucc #[ha]
      return (ir, hint pf (← evalEq ec sc.ρ ir (← idxEnc t)))
  if t.isAppOfArity ``Fin.castSucc 2 || t.isAppOfArity ``Fin.mk 3 then
    -- the same position: `(castSucc i).val = i.val`, `(⟨n, h⟩ : Fin m).val = n`
    let a ← if t.isAppOfArity ``Fin.mk 3 then compileNat t.appFn!.appArg!
      else linearize (← compileIdx t.appArg!)
    let sc ← scope
    return .leaf fun ec => do
      let (ir, pf) ← a ec
      return (ir, hint pf (← evalEq ec sc.ρ ir (← idxEnc t)))
  -- a branch whose condition is closed: the branch it takes
  if let some t' ← decideIte? t then
    let a ← linearize (← compileIdx t')
    let sc ← scope
    return .leaf fun ec => do
      let (ir, pf) ← a ec
      return (ir, hint pf (← evalEq ec sc.ρ ir (← idxEnc t)))
  if t.isAppOfArity ``ite 5 || t.isAppOfArity ``dite 5 then
    let dep := t.isAppOfArity ``dite 5
    let args := t.getAppArgs
    let hc ← compileProp args[1]! args[2]!
    let (a, b) ← branches dep args[1]! args[3]! args[4]! fun x => do linearize (← compileIdx x)
    return .leaf (← node (if dep then ``Lemmas.diteIdx else ``Lemmas.iteIdx) (fun ec xs => do
      let Γ := (← inferType xs[1]!).getAppArgs[1]!
      return mkApp6 (mkConst ``Expr.select) ec.S Γ tyInt xs[0]! xs[1]! xs[2]!) [hc, a, b])
  match ← unfold? t with
  | some t' => compileIdx t'
  | none => unsupported "index" t

/-- The two branches of an `ite` or a `dite`, each compiled by `k`; under the hypothesis for a `dite`, whose
proofs then quantify over it. -/
partial def branches (dep : Bool) (p a b : Lean.Expr) (k : Lean.Expr → CM Emit) : CM (Emit × Emit) := do
  if !dep then return (← k a, ← k b)
  let br (f : Lean.Expr) (hyp : Lean.Expr) : CM Emit := do
    withLocal `h hyp fun h => do
      let e ← k (f.beta #[h]).headBeta
      return fun ec => do
        let (ir, pf) ← e ec
        return (ir, ← mkLambdaFVars #[h] pf)
  return (← br a p, ← br b (mkNot p))

/-- The position of an index: a pair is made one position (`Lemmas.linPair`). -/
partial def linearize : IdxRep → CM Emit
  | .leaf e => pure e
  | .pair t nB a b => do
    -- the work item itself: its position is `gid` (a load there is at the own element, `Body.ownLoads`)
    if t.isFVarOf (← info).item then
      let sc ← scope
      return fun ec => do
        let e := mkApp2 (mkConst ``Expr.gid) ec.S (listTy sc.tys)
        return (e, ← rflEval ec sc.ρ e (← idxEnc t))
    let ea ← linearize a
    let eb ← linearize b
    let en ← compileNat nB
    let sc ← scope
    return fun ec => do
      let (xa, ha) ← ea ec
      let (xb, hb) ← eb ec
      let ha := hint ha (← evalEq ec sc.ρ xa (← idxEnc (← mkAppM ``Prod.fst #[t])))
      let hb := hint hb (← evalEq ec sc.ρ xb (← idxEnc (← mkAppM ``Prod.snd #[t])))
      let (xn, hn) ← en ec
      let Γ := listTy sc.tys
      let ir := mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.add) xb
        (mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.mul) xn xa)
      return (ir, ← mkAppM ``Lemmas.linPair #[ha, hb, hn])

/-- The index of the work item: its components along the axes of the launch. -/
partial def itemRep : CM IdxRep := do
  let i ← info
  let j := mkFVar i.item
  let J ← inferType j
  let leaves ← leafPaths J j
  let r := leaves.size
  let sc ← scope
  if r == 1 then
    return .leaf fun ec => do
      let e := mkApp2 (mkConst ``Expr.gid) ec.S (listTy sc.tys)
      return (e, ← rflEval ec sc.ρ e (← idxEnc j))
  let rec build (J t : Lean.Expr) (k : Nat) : CM (IdxRep × Nat) := do
    let J ← whnfR J
    if J.isAppOfArity ``Prod 2 then
      let (a, k) ← build J.appFn!.appArg! (← mkAppM ``Prod.fst #[t]) k
      let (b, k) ← build J.appArg! (← mkAppM ``Prod.snd #[t]) k
      return (.pair t (← cardOf J.appArg!) a b, k)
    let leaf : Emit := fun ec => do
      let e := mkApp4 (mkConst ``Expr.gaxis) ec.S (listTy sc.tys) (mkRawNatLit r) (mkRawNatLit k)
      let hr := hint (← mkEqRefl (mkRawNatLit r)) (← mkEq (← mkAppM ``List.length #[ec.odims]) (mkRawNatLit r))
      let hk ← mkDecideProof (← mkAppM ``LT.lt #[mkRawNatLit k, mkRawNatLit r])
      let pf ← mkAppOptM ``Lemmas.gaxis #[none, none, none, none, ec.S, listTy sc.tys, sc.ρ, none, none, none,
        none, none, none, none, ec.params, ec.views, j, mkRawNatLit r, mkRawNatLit k, hr, hk]
      return (e, hint pf (← evalEq ec sc.ρ e (← idxEnc t)))
    return (.leaf leaf, k + 1)
  return (← build J j 0).1

/-- The leaves of a product index type, with the projections to them. -/
partial def leafPaths (J t : Lean.Expr) : MetaM (Array Lean.Expr) := do
  let J ← whnfR J
  if J.isAppOfArity ``Prod 2 then
    return (← leafPaths J.appFn!.appArg! (← mkAppM ``Prod.fst #[t])) ++
      (← leafPaths J.appArg! (← mkAppM ``Prod.snd #[t]))
  return #[t]

/-- The number of indices of an index type: the `n` of its `IndexType I n`. -/
partial def cardOf (I : Lean.Expr) : MetaM Lean.Expr := do
  let n ← mkFreshExprMVar (mkConst ``Nat)
  let inst ← mkAppM ``IndexType #[I, n]
  let _ ← synthInstance inst
  instantiateMVars n

/-- A decidable proposition `p` with the instance `inst`: a `bool` node with the value `@decide p inst`. -/
partial def compileProp (p inst : Lean.Expr) : CM Emit := do
  let p ← whnfR p.consumeMData
  let e ← compilePropCanon p
  let sc ← scope
  -- the same value at the instance of the term
  return fun ec => do
    let (ir, pf) ← e ec
    let ty ← inferType pf
    let some (_, _, rhs) := ty.eq? | throwError "compile_ofFn: internal error: a condition without its value"
    let ip := rhs.appArg!
    let p' := rhs.appFn!.appArg!
    let iff ← mkAppM ``Iff.refl #[p']
    let pf' ← mkAppOptM ``Lemmas.decCongr #[none, none, none, none, none, none, none, none, ir, p', p, ip, pf,
      iff, inst]
    let _ := sc
    return (ir, pf')

/-- A proposition, with the value `decide` at the instance that the step lemma finds. -/
partial def compilePropCanon (p : Lean.Expr) : CM Emit := do
  let cmp (lem : Name) (ctor op : Name) (k : Lean.Expr → CM Emit) : CM Emit := do
    let a ← k p.appFn!.appArg!
    let b ← k p.appArg!
    node lem (irCmp ctor op) [a, b]
  let isNat (x : Lean.Expr) : CM Bool := do return (← whnfR (← inferType x)).isConstOf ``Nat
  let isFin (x : Lean.Expr) : CM Bool := do return (← whnfR (← inferType x)).isAppOfArity ``Fin 1
  let isR (x : Lean.Expr) : CM Bool := do isScalar (← inferType x)
  let finVal (x : Lean.Expr) : CM Emit := do compileNat (← mkAppM ``Fin.val #[x])
  if p.isAppOfArity ``LT.lt 4 || p.isAppOfArity ``LE.le 4 || p.isAppOfArity ``Eq 3 then
    let x := p.appFn!.appArg!
    let lt := p.isAppOfArity ``LT.lt 4
    let le := p.isAppOfArity ``LE.le 4
    if ← isNat x then
      if lt then return ← cmp ``Lemmas.natLt ``Expr.icmp ``Cmp.lt compileNat
      if le then return ← cmp ``Lemmas.natLe ``Expr.icmp ``Cmp.le compileNat
      return ← cmp ``Lemmas.natEq ``Expr.icmp ``Cmp.eq compileNat
    if ← isFin x then
      -- `i < j` is `i.val < j.val`; `i = j` is equivalent to `i.val = j.val`
      if lt then return ← cmp ``Lemmas.natLt ``Expr.icmp ``Cmp.lt finVal
      if le then return ← cmp ``Lemmas.natLe ``Expr.icmp ``Cmp.le finVal
      let e ← cmp ``Lemmas.natEq ``Expr.icmp ``Cmp.eq finVal
      return fun ec => do
        let (ir, pf) ← e ec
        let iff ← mkAppM ``Iff.symm #[← mkAppM ``Fin.ext_iff #[]]
        let inst ← synthInstance (mkApp (mkConst ``Decidable) p)
        let pf' ← mkAppOptM ``Lemmas.decCongr #[none, none, none, none, none, none, none, none, ir, none, p, none,
          pf, iff, inst]
        return (ir, pf')
    if ← isR x then
      if lt then return ← cmp ``Lemmas.realLt ``Expr.rcmp ``Cmp.lt compileReal
      if le then return ← cmp ``Lemmas.realLe ``Expr.rcmp ``Cmp.le compileReal
  -- `b = true` of a boolean
  if p.isAppOfArity ``Eq 3 && (← whnfR p.getAppArgs[0]!).isConstOf ``Bool && p.appArg!.isConstOf ``Bool.true then
    return ← node ``Lemmas.boolEqTrue (fun _ xs => pure xs[0]!) [← compileBool p.appFn!.appArg!]
  if p.isAppOfArity ``Not 1 then
    let a ← compilePropCanon (← whnfR p.appArg!)
    return ← node ``Lemmas.not (fun ec xs => do
      let Γ := (← inferType xs[0]!).getAppArgs[1]!
      return mkApp3 (mkConst ``Expr.not) ec.S Γ xs[0]!) [a]
  if p.isAppOfArity ``And 2 || p.isAppOfArity ``Or 2 then
    let a ← compilePropCanon (← whnfR p.appFn!.appArg!)
    let b ← compilePropCanon (← whnfR p.appArg!)
    let and := p.isAppOfArity ``And 2
    return ← node (if and then ``Lemmas.and else ``Lemmas.or) (fun ec xs => do
      let Γ := (← inferType xs[0]!).getAppArgs[1]!
      return mkApp4 (mkConst (if and then ``Expr.and else ``Expr.or)) ec.S Γ xs[0]! xs[1]!) [a, b]
  unsupported "condition" p

/-- A boolean: a `bool` node with the value `b` (`isNaN`, `isInf`, `==` on scalars, `decide p`, `!`, `&&`, `||`). -/
partial def compileBool (b : Lean.Expr) : CM Emit := do
  let b := b.consumeMData
  let bin (lem ctor : Name) (x y : Emit) : CM Emit := node lem (fun ec xs => do
    let Γ := (← inferType xs[0]!).getAppArgs[1]!
    return mkApp4 (mkConst ctor) ec.S Γ xs[0]! xs[1]!) [x, y]
  let test (lem prim : Name) : CM Emit := do node lem (irPrim prim (mkConst ``Ty.bool)) [← compileReal b.appArg!]
  -- a boolean that the caller computes: the parameter `b.toNat`, compared with `1`
  if ← isClosed b then
    let pv ← addParam (natEnc (mkApp (mkConst ``Bool.toNat) b)) tyInt
    return ← node ``Lemmas.boolOfNat (irCmp ``Expr.icmp ``Cmp.eq) [pv, ← natLit 1]
  match b.getAppFn.constName?, b.getAppNumArgs with
  | some ``ROps.isNaN, 3 => test ``Lemmas.boolIsNaN ``CMap.isNaNPrim
  | some ``ROps.isInf, 3 => test ``Lemmas.boolIsInf ``CMap.isInfPrim
  | some ``Bool.or, 2 => bin ``Lemmas.boolOr ``Expr.or (← compileBool b.appFn!.appArg!) (← compileBool b.appArg!)
  | some ``Bool.and, 2 => bin ``Lemmas.boolAnd ``Expr.and (← compileBool b.appFn!.appArg!) (← compileBool b.appArg!)
  | some ``Bool.not, 1 => node ``Lemmas.boolNot (fun ec xs => do
      let Γ := (← inferType xs[0]!).getAppArgs[1]!
      return mkApp3 (mkConst ``Expr.not) ec.S Γ xs[0]!) [← compileBool b.appArg!]
  | some ``Decidable.decide, 2 => compileProp b.appFn!.appArg! b.appArg!
  | some ``BEq.beq, 4 =>
    unless ← isScalar b.getAppArgs[0]! do unsupported "boolean" b
    node ``Lemmas.boolBeq (irCmp ``Expr.rcmp ``Cmp.eq) [← compileReal b.appFn!.appArg!, ← compileReal b.appArg!]
  | _, _ =>
    match ← unfold? b with
    | some b' => compileBool b'
    | none => unsupported "boolean" b

/-- **A part of a complex scalar** `z : K`: a scalar node with the value `RCOps.re z` (`im = false`) or `RCOps.im z`. -/
partial def compileComplex (cx : Complex) (z : Lean.Expr) (im : Bool) : CM Emit := do
  let z := z.consumeMData
  let i ← info
  let sc ← scope
  let pick (re' im' : Name) : Name := if im then im' else re'
  let fieldOps ← mkAppOptM ``ROps.toFieldOps #[i.R, i.instROps]
  let partFn : Lean.Expr := mkAppN (mkConst (pick ``RCOps.re ``RCOps.im) [0, 0]) #[i.R, cx.K, fieldOps, cx.instRC]
  let target := mkApp partFn z
  -- a step lemma with the operands `ops` and the proofs of their parts; its statement is restated at `z`
  let step (lem : Name) (ops : List Lean.Expr) (mk : ECtx → List Lean.Expr → MetaM Lean.Expr) (args : List Emit) :
      CM Emit := return fun ec => do
    let rs ← args.mapM (· ec)
    let ir ← mk ec (rs.map (·.1))
    let named : List (Name × Lean.Expr) :=
      [(`R, i.R), (`K, cx.K), (`S, ec.S), (`Γ, listTy sc.tys), (`c, ec.c), (`ρ, sc.ρ), (`Rt, i.Rt)]
    let pf ← applyNamed lem named (ops ++ rs.map (·.2))
    return (ir, hint pf (← evalEq ec sc.ρ ir target))
  let same : ECtx → List Lean.Expr → MetaM Lean.Expr := fun _ xs => pure xs[0]!
  -- a closed scalar: its parts are parameters
  if ← isClosed z then return ← addParam target tyReal
  -- a pair of the kernel
  if z.isAppOf ``Cx.ofPair then
    let p := z.appArg!
    return ← step (pick ``Lemmas.cxReOfPair ``Lemmas.cxImOfPair) [cx.K, p] same [← compileSmallComp p (if im then 1 else 0)]
  let un (re' im' : Name) (neg : Bool) : CM Emit := do
    let x := z.appArg!
    step (pick re' im') [x] (if neg then irRUn ``RUn.neg else same) [← compileComplex cx x im]
  let bin (re' im' op : Name) : CM Emit := do
    let x := z.appFn!.appArg!; let y := z.appArg!
    step (pick re' im') [x, y] (irRBin op) [← compileComplex cx x im, ← compileComplex cx y im]
  if z.isAppOfArity ``HAdd.hAdd 6 then return ← bin ``Lemmas.cxReAdd ``Lemmas.cxImAdd ``RBin.add
  if z.isAppOfArity ``HSub.hSub 6 then return ← bin ``Lemmas.cxReSub ``Lemmas.cxImSub ``RBin.sub
  if z.isAppOfArity ``Neg.neg 3 then return ← un ``Lemmas.cxReNeg ``Lemmas.cxImNeg true
  if z.isAppOfArity ``Star.star 3 then return ← un ``Lemmas.cxReStar ``Lemmas.cxImStar im
  if z.isAppOfArity ``HMul.hMul 6 then
    let x := z.appFn!.appArg!; let y := z.appArg!
    let args ← [(x, false), (x, true), (y, false), (y, true)].mapM fun (t, b) => compileComplex cx t b
    return ← step (pick ``Lemmas.cxReMul ``Lemmas.cxImMul) [x, y] (fun ec xs => do
      let m (a b : Nat) := irRBin ``RBin.mul ec [xs[a]!, xs[b]!]
      if im then irRBin ``RBin.add ec [← m 0 3, ← m 1 2] else irRBin ``RBin.sub ec [← m 0 2, ← m 1 3]) args
  if z.isAppOfArity ``HSMul.hSMul 6 && (← isScalar z.getAppArgs[0]!) then
    let r := z.appFn!.appArg!; let x := z.appArg!
    return ← step (pick ``Lemmas.cxReSMul ``Lemmas.cxImSMul) [r, x] (irRBin ``RBin.mul)
      [← compileReal r, ← compileComplex cx x im]
  -- a complex function without a formula on the parts: its value at a float is computed by functions the kernels do not have
  -- (`atan2`, `sinh`, the sign bit), so it is not unfolded
  if [``RCOps.csin, ``RCOps.ccos, ``RCOps.cpow, ``RCOps.clog, ``RCOps.csqrt, ``RCOps.ctan, ``RCOps.csinh, ``RCOps.ccosh,
      ``RCOps.ctanh].any z.isAppOf then
    unsupported "complex function (of the complex functions only `RCOps.cexp` has a formula on the parts)" z
  if z.isAppOfArity ``RCOps.cexp 5 then
    let x := z.appArg!
    -- the formula on the parts is a law of the scalar (`ComplexPairExpArith`), which a scalar may not have
    unless (← trySynthInstance (← mkAppOptM ``ComplexPairExpArith #[i.R, cx.K, i.instROps, cx.instRC])) matches .some _ do
      unsupported "complex exponential (the scalar has no instance of `ComplexPairExpArith`)" z
    return ← step (pick ``Lemmas.cxReExp ``Lemmas.cxImExp) [x] (fun ec xs => do
      let Γ := (← inferType xs[0]!).getAppArgs[1]!
      let ex := mkApp4 (mkConst ``Expr.runa) ec.S Γ (mkConst ``RUn.exp) xs[0]!
      let tr := mkApp4 (mkConst ``Expr.runa) ec.S Γ (mkConst (if im then ``RUn.sin else ``RUn.cos)) xs[1]!
      return mkApp5 (mkConst ``Expr.rbin) ec.S Γ (mkConst ``RBin.mul) ex tr)
      [← compileComplex cx x false, ← compileComplex cx x true]
  if z.isAppOfArity ``RCOps.make 6 then
    let x := z.appFn!.appArg!; let y := z.appArg!
    return ← step (pick ``Lemmas.cxReMake ``Lemmas.cxImMake) [x, y] same [← compileReal (if im then y else x)]
  -- an entry of a captured tensor: a load of its flat storage
  if z.isAppOfArity ``GetElem.getElem 8 then
    let args := z.getAppArgs
    let coll ← whnfR args[0]!
    if coll.isAppOf ``Tensor then
      if !(← withReducible (isDefEq (← inferType args[6]!) coll.getAppArgs[1]!)) then
        if let some z' ← unfoldProjInst? z then return ← compileComplex cx z'.headBeta im
      let x := args[5]!
      unless ← isClosed x do unsupported "read of a tensor that the body computes" z
      let any ← try applyNamed ``AnyBuf.ofComplex [(`R, i.R), (`Rs, i.Rs), (`Ks, coll.getArg! 2), (`K, cx.K), (`Rt, i.Rt)] [x]
        catch ex => throwError "compile_ofFn: the storage of a complex tensor needs `PairStorage`{indentExpr z}\n{ex.toMessageData}"
      let b ← addBufWith x any tyReal
      let off ← linearize (← compileIdx args[6]!)
      return fun ec => do
        let (eo, ho) ← off ec
        let Γ := listTy sc.tys
        let bv ← mkVar ec.bufTys b
        let pos := mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.add)
          (mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.mul) (irLitInt ec.S Γ 2) eo)
          (irLitInt ec.S Γ (if im then 1 else 0))
        let ir := mkApp5 (mkConst ``Expr.load) ec.S Γ tyReal bv pos
        let lhs ← mkAppM ``Bufs.get #[bv, ← mkAppM ``Ctx.bufs #[ec.c]]
        let view ← mkAppM ``AnyBuf.view #[any]
        let hb := hint (← mkEqRefl view) (← mkEq lhs view)
        let pf ← applyNamed (pick ``Lemmas.cxReLoad ``Lemmas.cxImLoad)
          [(`S, ec.S), (`Γ, Γ), (`c, ec.c), (`ρ, sc.ρ), (`e, eo), (`t, args[6]!)] [bv, x, hb, ho]
        return (ir, hint pf (← evalEq ec sc.ρ ir target))
  if z.isAppOfArity ``ite 5 || z.isAppOfArity ``dite 5 then
    let dep := z.isAppOfArity ``dite 5
    let args := z.getAppArgs
    let hc ← compileProp args[1]! args[2]!
    let (a, b) ← branches dep args[1]! args[3]! args[4]! (compileComplex cx · im)
    return ← step (if dep then ``Lemmas.cxDite else ``Lemmas.cxIte) [partFn] (fun ec xs => do
      let Γ := (← inferType xs[1]!).getAppArgs[1]!
      return mkApp6 (mkConst ``Expr.select) ec.S Γ tyReal xs[0]! xs[1]! xs[2]!) [hc, a, b]
  if let .letE _ _ v b _ := z then return ← compileComplex cx (b.instantiate1 v) im
  match ← unfold? z with
  | some z' => compileComplex cx z' im
  | none => unsupported "complex scalar" z

/-- A small tensor with a literal shape: one scalar node per component `k`, with the value `t.getFlat ⟨k, _⟩`. -/
partial def compileSmall (t : Lean.Expr) : CM (Array Emit) := do
  let some dims ← smallDims? (← inferType t) | unsupported "small tensor (its shape must be literal)" t
  (Array.range (dims.foldl (· * ·) 1)).mapM (compileSmallComp t)

/-- **The component `k` of a small tensor** with a literal shape: a scalar node with the value
`t.getFlat ⟨k, _⟩`. Only that component is translated, so a read `x[k]` of a built tensor costs one component. -/
partial def compileSmallComp (t : Lean.Expr) (k : Nat) : CM Emit := do
  let t := t.consumeMData
  let ty ← inferType t
  let some dims ← smallDims? ty | unsupported "small tensor (its shape must be literal)" t
  let N := dims.foldl (· * ·) 1
  let sc ← scope
  let target : MetaM Lean.Expr := do
    let xa := ty.getAppArgs
    return mkAppN (mkConst ``SmallTensor.getFlat) #[xa[0]!, xa[1]!, xa[2]!, xa[3]!, xa[4]!, t, ← finLit N k]
  -- a small local of the kernel
  if let .fvar fv := t then
    if let some j := sc.vars.idxOf? fv then
      let xa := ty.getAppArgs
      let rk := xa[3]!; let sh := xa[4]!
      return fun ec => do
        let Γ := listTy sc.tys
        let v ← mkVar sc.tys j
        let ir := mkApp6 (mkConst ``Expr.comp) ec.S Γ rk sh
          (mkApp4 (mkConst ``Expr.var) ec.S Γ (mkApp2 (mkConst ``Ty.arr) rk sh) v) (irLitInt ec.S Γ k)
        let hk := ltProof k (mkNatLit N)
        let pf := mkAppN (mkConst ``Lemmas.stVar) (ec.ctx4 ++ #[ec.S, Γ, ec.c, sc.ρ, rk, sh, v, mkNatLit k, hk])
        return (ir, hint pf (← evalEq ec sc.ρ ir (← target)))
  -- the pair of a complex scalar
  if t.isAppOf ``Cx.toPair then
    let z := t.appArg!
    if let some cx ← complex? (← inferType z) then
      let e ← compileComplex cx z (k == 1)
      let inf ← info
      return fun ec => do
        let (ir, pf) ← e ec
        let pf' ← applyNamed (if k == 1 then ``Lemmas.cxPairIm else ``Lemmas.cxPairRe)
          [(`Rt, inf.Rt), (`S, ec.S), (`Γ, listTy sc.tys), (`c, ec.c), (`ρ, sc.ρ)] [z, pf]
        return (ir, hint pf' (← evalEq ec sc.ρ ir (← target)))
  -- a closed small tensor: the component is a parameter
  if ← isClosed t then return ← addParam (← target) tyReal
  -- an entry of a captured tensor of small tensors: a load of its flat storage (`Lemmas.stLoad`)
  if t.isAppOfArity ``GetElem.getElem 8 then
    let args := t.getAppArgs
    let coll ← whnfR args[0]!
    if coll.isAppOf ``Tensor then
      if !(← withReducible (isDefEq (← inferType args[6]!) coll.getAppArgs[1]!)) then
        if let some t' ← unfoldProjInst? t then return ← compileSmallComp t'.headBeta k
      let x := args[5]!
      unless ← isClosed x do unsupported "read of a tensor that the body computes" t
      let xflat ← mkAppM ``Tensor.flat #[← mkAppM ``flatT #[x]]
      let b ← addBuf xflat
      let off ← linearize (← compileIdx args[6]!)
      return fun ec => do
        let (eo, ho) ← off ec
        let Γ := listTy sc.tys
        let bv ← mkVar ec.bufTys b
        let pos := mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.add)
          (mkApp5 (mkConst ``Expr.ibin) ec.S Γ (mkConst ``IBin.mul) (irLitInt ec.S Γ N) eo) (irLitInt ec.S Γ k)
        let ir := mkApp5 (mkConst ``Expr.load) ec.S Γ tyReal bv pos
        let lhs ← mkAppM ``Bufs.get #[bv, ← mkAppM ``Ctx.bufs #[ec.c]]
        let view ← mkAppM ``AnyBuf.view #[← mkAppM ``AnyBuf.ofTensor #[xflat]]
        let hb := hint (← mkEqRefl view) (← mkEq lhs view)
        let xa := ty.getAppArgs
        let pf ← mkAppOptM ``Lemmas.stLoad ((ec.ctx4 ++ #[ec.S, Γ, ec.c, sc.ρ, xa[3]!, xa[4]!]).map some
          ++ #[none, none, none, none, none, none, none, none, none, some bv, some x, some hb, none, none, some ho,
            some (mkNatLit k), some (ltProof k (mkNatLit N))])
        return (ir, hint pf (← evalEq ec sc.ρ ir (← target)))
  let zip (lem op : Name) : CM Emit := do
    node lem (irRBin op) [← compileSmallComp t.appFn!.appArg! k, ← compileSmallComp t.appArg! k]
  if t.isAppOfArity ``HAdd.hAdd 6 then return ← zip ``Lemmas.stAdd ``RBin.add
  if t.isAppOfArity ``HSub.hSub 6 then return ← zip ``Lemmas.stSub ``RBin.sub
  if t.isAppOfArity ``Neg.neg 3 then
    return ← node ``Lemmas.stNeg (irRUn ``RUn.neg) [← compileSmallComp t.appArg! k]
  if t.isAppOfArity ``HSMul.hSMul 6 then
    return ← node ``Lemmas.stSMul (irRBin ``RBin.mul)
      [← compileReal t.appFn!.appArg!, ← compileSmallComp t.appArg! k]
  -- builders, `⊞`
  if t.isAppOf ``SmallTensor.ofFn1 then
    let g := t.appArg!
    let e ← compileReal (mkApp g (← finLit N k)).headBeta
    return fun ec => do
      let (ir, pf) ← e ec
      let n := t.getAppArgs[3]!
      let pf' := mkAppN (mkConst ``Lemmas.stOfFn1)
        (ec.ctx4 ++ #[ec.S, listTy sc.tys, ec.c, sc.ρ, n, ir, g, mkNatLit k, ltProof k n, pf])
      return (ir, hint pf' (← evalEq ec sc.ρ ir (← target)))
  if t.isAppOf ``SmallTensor.ofFn2 then
    let g := t.appArg!
    let (m, n) := (dims.getD 0 1, dims.getD 1 1)
    let e ← compileReal (mkApp2 g (← finLit m (k / n)) (← finLit n (k % n))).headBeta
    return fun ec => do
      let (ir, pf) ← e ec
      let lt (a b : Nat) : MetaM Lean.Expr := do mkDecideProof (← mkAppM ``LT.lt #[mkNatLit a, mkNatLit b])
      let pf' ← mkAppOptM ``Lemmas.stOfFn2 #[none, none, none, none, none, none, none, none, none, none,
        ir, g, mkNatLit (k / n), mkNatLit (k % n), ← lt (k / n) m, ← lt (k % n) n,
        hint (← lt k N) (← mkAppM ``LT.lt #[← mkAppM ``HAdd.hAdd #[← mkAppM ``HMul.hMul
          #[mkNatLit (k / n), mkNatLit n], mkNatLit (k % n)], ← mkAppM ``HTuple.numel #[ty.appArg!]]), pf]
      return (ir, hint pf' (← evalEq ec sc.ρ ir (← target)))
  if t.isAppOf ``SmallTensor.const then
    let a ← compileReal t.appArg!
    return fun ec => do
      let (ir, pf) ← a ec
      return (ir, hint (← mkAppM ``Lemmas.stConst #[pf]) (← evalEq ec sc.ρ ir (← target)))
  if t.isAppOfArity ``ite 5 then
    let args := t.getAppArgs
    let hc ← compileProp args[1]! args[2]!
    return ← node ``Lemmas.stIte (fun ec xs' => do
      let Γ := (← inferType xs'[1]!).getAppArgs[1]!
      return mkApp6 (mkConst ``Expr.select) ec.S Γ tyReal xs'[0]! xs'[1]! xs'[2]!)
      [hc, ← compileSmallComp args[3]! k, ← compileSmallComp args[4]! k]
  if let .letE _ _ v b _ := t then return ← compileSmallComp (b.instantiate1 v) k
  match ← unfold? t with
  | some t' => compileSmallComp t' k
  | none => unsupported "small tensor" t

/-- A scalar: a `real` node with the value `e`. -/
partial def compileReal (e : Lean.Expr) : CM Emit := do
  let e := e.consumeMData
  let i ← info
  let sc ← scope
  -- a `let`-bound variable of the body
  if let .fvar fv := e then
    if let some k := sc.vars.idxOf? fv then
      return fun ec => do
        let v ← mkVar sc.tys k
        let ir := mkApp4 (mkConst ``Expr.var) ec.S (listTy sc.tys) tyReal v
        return (ir, ← rflEval ec sc.ρ ir e)
  -- literals
  if e.isAppOfArity ``OfNat.ofNat 3 then
    if let some n := NumLit.natLit? e then
      return fun ec => do
        let ir := mkApp3 (mkConst ``Expr.litNat) ec.S (listTy sc.tys) (mkRawNatLit n)
        return (ir, ← rflEval ec sc.ρ ir e)
  if let some (m, s, x) := NumLit.sciLit? e then
    return fun ec => do
      let ir := mkApp5 (mkConst ``Expr.litSci) ec.S (listTy sc.tys) m s x
      return (ir, ← rflEval ec sc.ρ ir e)
  -- a closed scalar is a parameter
  if ← isClosed e then return ← addParam e tyReal
  -- a component of a branch of pairs is the branch of the components
  if let some (e', h) ← projIte? e then
    let ee ← compileReal e'
    return fun ec => do
      let (ir, pf) ← ee ec
      return (ir, ← mkEqTrans pf (← mkEqSymm h))
  let bin (lem op : Name) : CM Emit := do
    node lem (irRBin op) [← compileReal e.appFn!.appArg!, ← compileReal e.appArg!]
  let un (lem op : Name) : CM Emit := do node lem (irRUn op) [← compileReal e.appArg!]
  if e.isAppOfArity ``HAdd.hAdd 6 then return ← bin ``Lemmas.add ``RBin.add
  if e.isAppOfArity ``HSub.hSub 6 then return ← bin ``Lemmas.sub ``RBin.sub
  if e.isAppOfArity ``HMul.hMul 6 then return ← bin ``Lemmas.mul ``RBin.mul
  if e.isAppOfArity ``HDiv.hDiv 6 then return ← bin ``Lemmas.div ``RBin.div
  if e.isAppOfArity ``Neg.neg 3 then return ← un ``Lemmas.neg ``RUn.neg
  -- a power with a literal natural exponent
  if e.isAppOfArity ``HPow.hPow 6 && (e.getArg! 1).isConstOf ``Nat then
    if let some n ← natVal? e.appArg! then
      let ea ← compileReal e.appFn!.appArg!
      let sc ← scope
      return fun ec => do
        let (a, ha) ← ea ec
        let Γ := (← inferType a).getAppArgs[1]!
        let op := mkApp (mkConst ``RUn.npow) (mkNatLit n)
        let ir := mkApp4 (mkConst ``Expr.runa) ec.S Γ op a
        let pre : Array (Option Lean.Expr) :=
          (ec.ctx4 ++ #[ec.S, listTy sc.tys, ec.c, sc.ρ]).map some
        return (ir, ← mkAppOptM ``Lemmas.npow (pre ++ #[some (mkNatLit n), none, none, some ha]))
  -- the operations of `ROps`, recognised by the head of the right side of their step lemma
  for (lem, op, bin?) in rops do
    if let some (hd, arity) ← ropsHead? lem then
      if e.isAppOfArity hd arity then
        return ← (if bin? then bin lem op else un lem op)
  -- the primitives of the library
  if let some (hd, arity) ← ropsHead? ``Lemmas.tanh then
    if e.isAppOfArity hd arity then
      return ← node ``Lemmas.tanh (irPrim ``Lib.tanh tyReal) [← compileReal e.appArg!]
  -- a part of a complex scalar
  if (e.isAppOfArity ``RCOps.re 5 || e.isAppOfArity ``RCOps.im 5) then
    if let some cx ← complex? (e.getArg! 1) then
      return ← compileComplex cx e.appArg! (e.isAppOfArity ``RCOps.im 5)
  -- a component of a small tensor at a literal index
  if e.isAppOfArity ``GetElem.getElem 8 then
    let args := e.getAppArgs
    if let some dims ← smallDims? args[0]! then
      let idx := args[6]!
      let ity ← whnfR (← inferType idx)
      let k? : Option Nat ← (do
        if ity.isAppOfArity ``Fin 1 then natVal? (← mkAppM ``Fin.val #[idx])
        else if ity.isConstOf ``Nat then natVal? idx
        else if ity.isAppOfArity ``Prod 2 then do
          let some a ← natVal? (← mkAppM ``Fin.val #[← mkAppM ``Prod.fst #[idx]]) | pure none
          let some b ← natVal? (← mkAppM ``Fin.val #[← mkAppM ``Prod.snd #[idx]]) | pure none
          pure (some (a * dims.getD 1 1 + b))
        else pure none)
      let some k := k? | do
        -- an index computed by the kernel: `comp` of the value of the vector (`Lemmas.stComp1`)
        unless dims.length == 1 && ity.isAppOfArity ``Fin 1 do
          unsupported "index of a small tensor (a computed index needs a vector and a `Fin` index)" e
        let x := args[5]!
        let xty ← inferType x
        let xa := xty.getAppArgs
        let N := dims.foldl (· * ·) 1
        let ex ← (do
          if let .fvar fv := x then
            if let some j := sc.vars.idxOf? fv then
              let ev : Emit := fun ec => do
                let v ← mkVar sc.tys j
                let ir := mkApp4 (mkConst ``Expr.var) ec.S (listTy sc.tys) (mkApp2 (mkConst ``Ty.arr) xa[3]! xa[4]!) v
                return (ir, ← rflEval ec sc.ρ ir x)
              return ev
          let comps ← compileSmall x
          let ev : Emit := fun ec => vecOf ec sc comps x xa[3]! xa[4]! N
          return ev)
        let ei ← linearize (← compileIdx idx)
        return fun ec => do
          let (irx, hx) ← ex ec
          let (iri, hi) ← ei ec
          let ir := mkApp6 (mkConst ``Expr.comp) ec.S (listTy sc.tys) xa[3]! xa[4]! irx iri
          let pf ← mkAppM ``Lemmas.stComp1 #[hx, hi]
          return (ir, hint pf (← evalEq ec sc.ρ ir e))
      unless k < dims.foldl (· * ·) 1 do unsupported "index of a small tensor (out of bounds)" e
      let xk ← compileSmallComp args[5]! k
      return fun ec => do
        let (ir, pf) ← xk ec
        return (ir, hint pf (← evalEq ec sc.ρ ir e))
  -- the dot product of small vectors: `x₀ y₀ + x₁ y₁ + …`
  if e.isAppOf ``SmallTensor.dot && e.getAppNumArgs ≥ 2 then
    let x := e.appFn!.appArg!; let y := e.appArg!
    let some [n] ← smallDims? (← inferType x) | unsupported "dot product (of vectors of literal length)" e
    unless 1 ≤ n ∧ n ≤ 16 do unsupported "dot product (of 1 to 16 components)" e
    let xs ← compileSmall x
    let ys ← compileSmall y
    let mut acc ← node ``Lemmas.mul (irRBin ``RBin.mul) [xs[0]!, ys[0]!]
    for k in [1:n] do
      let p ← node ``Lemmas.mul (irRBin ``RBin.mul) [xs[k]!, ys[k]!]
      acc ← node ``Lemmas.add (irRBin ``RBin.add) [acc, p]
    let accF := acc
    return fun ec => do
      let (ir, pf) ← accF ec
      let hdot ← mkAppM ``Lemmas.dot_eq_sumFn #[x, y]
      let some (_, _, sumE) := (← inferType hdot).eq? | throwError "compile_ofFn: internal error: dot"
      let pf := hint pf (← evalEq ec sc.ρ ir sumE)
      return (ir, ← mkEqTrans pf (← mkEqSymm hdot))
  -- a read of a captured tensor
  if e.isAppOfArity ``GetElem.getElem 8 then
    let args := e.getAppArgs
    let x := args[5]!
    let coll ← whnfR args[0]!
    if coll.isAppOf ``Tensor && !(← withReducible (isDefEq (← inferType args[6]!) coll.getAppArgs[1]!)) then
      -- an untyped index (`x[i, 0, j]`): the read at the typed index `UntypedIndex.ofRaw`
      if let some e' ← unfoldProjInst? e then return ← compileReal e'.headBeta
    if coll.isAppOf ``Tensor then
      unless ← isClosed x do unsupported "read of a tensor that the body computes" e
      let b ← addBuf x
      let off ← linearize (← compileIdx args[6]!)
      return fun ec => do
        let (eo, ho) ← off ec
        let bv ← mkVar ec.bufTys b
        let ir := mkApp5 (mkConst ``Expr.load) ec.S (listTy sc.tys) tyReal bv eo
        let lhs ← mkAppM ``Bufs.get #[bv, ← mkAppM ``Ctx.bufs #[ec.c]]
        let ab ← mkAppM ``AnyBuf.ofTensor #[← mkAppM ``flatT #[x]]
        let view ← mkAppM ``AnyBuf.view #[ab]
        let hb := hint (← mkEqRefl view) (← mkEq lhs view)
        let pf ← mkAppOptM ``Lemmas.load #[none, none, none, none, ec.S, listTy sc.tys, ec.c, sc.ρ, none, none, none, none,
          none, none, none, none, none, bv, x, hb, none, none, ho]
        return (ir, pf)
  if let some e' ← decideIte? e then
    let em ← compileReal e'
    return fun ec => do
      let (ir, pf) ← em ec
      return (ir, hint pf (← evalEq ec sc.ρ ir e))
  if e.isAppOfArity ``ite 5 || e.isAppOfArity ``dite 5 then
    let dep := e.isAppOfArity ``dite 5
    let args := e.getAppArgs
    let hc ← compileProp args[1]! args[2]!
    let (a, b) ← branches dep args[1]! args[3]! args[4]! compileReal
    return ← node (if dep then ``Lemmas.dite else ``Lemmas.ite) (fun ec xs => do
      let Γ := (← inferType xs[1]!).getAppArgs[1]!
      return mkApp6 (mkConst ``Expr.select) ec.S Γ tyReal xs[0]! xs[1]! xs[2]!) [hc, a, b]
  if let .letE _ _ v b _ := e then
    return ← compileReal (b.instantiate1 v)
  let _ := i
  match ← unfold? e with
  | some e' => compileReal e'
  | none => unsupported "scalar term" e

end


/-- The environment `(x, ρ)` of the scope with one more local of the IR type `τ`. -/
def pushEnv (τ x : Lean.Expr) (sc : Scope) : CM Lean.Expr := do
  let i ← info
  return mkApp4 (mkConst ``Prod.mk [0, 0]) (mkApp4 (mkConst ``Ty.denote) i.R i.Rt i.instST τ)
    (mkApp4 (mkConst ``Env) i.R i.Rt i.instST (listTy sc.tys)) x sc.ρ

/-- `e` unfolded until its head is `Fin.foldl`, if a few unfoldings get there. -/
def unfoldToFold? (e : Lean.Expr) : MetaM (Option Lean.Expr) := do
  let mut e := e
  for _ in [0:8] do
    if e.isAppOfArity ``Fin.foldl 4 then return some e
    match ← unfold? e with
    | some e' => e := e'
    | none => return none
  return none

/-- `e` with the occurrences of the closed subterm `s` (no loose bound variables) replaced by `x`, syntactically:
`kabstract` would compare subterms up to unfolding, which is expensive on small tensors at a float. -/
def replaceTerm (e s x : Lean.Expr) : Lean.Expr :=
  e.replace fun t => if t == s then some x else none

/-- `let n : t := v; e[s ↦ n]`: the subterm `s` of `e` made a `let`. -/
def letOf (n : Name) (t s e : Lean.Expr) : MetaM Lean.Expr :=
  withLocalDeclD n t fun x => return mkLet n t s ((replaceTerm e s x).abstract #[x])

/-- A `let` inside an expression of the body, floated out: `a + (let t := v; b)` is `let t := v; a + b` (the same
term up to `zeta`). Outermost first; only a `let` that mentions no variable bound between it and the body. -/
def floatLet? (e : Lean.Expr) : MetaM (Option Lean.Expr) := do
  let some s := e.find? (fun s => s.isLet && !s.hasLooseBVars) | return none
  if s == e then return none
  let .letE n t v b _ := s | return none
  withLocalDeclD n t fun x => do
    let e2 := replaceTerm e s (b.instantiate1 x)
    return some (mkLet n t v (e2.abstract #[x]))

/-- The heads the translator knows: they are kept by `prepare`. -/
def primHeads : List Name :=
  [``HAdd.hAdd, ``HSub.hSub, ``HMul.hMul, ``HDiv.hDiv, ``HMod.hMod, ``Neg.neg, ``HSMul.hSMul,
   ``GetElem.getElem, ``OfNat.ofNat, ``OfScientific.ofScientific, ``ite, ``dite, ``Fin.foldl, ``Fin.val,
   ``Fin.succ, ``Fin.castSucc, ``SmallTensor.ofFn1, ``SmallTensor.ofFn2, ``SmallTensor.const,
   ``SmallTensor.dot, ``LT.lt, ``LE.le, ``Eq, ``Not, ``And, ``Or, ``Nat.min, ``Nat.max,
   ``Tensor.LookupMap.get, ``Cx.toPair, ``Cx.ofPair, ``Bool.not, ``Bool.and, ``Bool.or, ``Decidable.decide]

/-- A definition that `prepare` unfolds: a plain definition that is not a known head, an instance, a
projection or a `match`. -/
def unfoldable (c : Name) : MetaM Bool := do
  if primHeads.contains c then return false
  let env ← getEnv
  let some (.defnInfo _) := env.find? c | return false
  if isInstanceCore env c then return false
  if (← isProjectionFn c) then return false
  if (← isMatcher c) then return false
  return true

/-- **The body with the user's definitions inlined** (the same term up to `delta`, `beta` and the reduction of
`match`es on literals): their `let`s become `let`s of the body, which the translator shares. Closed subterms are
left as they are (they are parameters): a subterm is closed when its free variables are all variables of the
caller (`outer`), not the work item nor a variable bound inside the body. -/
def prepare (e : Lean.Expr) (outer : LocalContext) : MetaM Lean.Expr :=
  Meta.transform e (pre := fun s => do
    if !s.hasAnyFVar (fun fv => !outer.contains fv) then return .done s
    let s' ← withConfig (fun cfg => { cfg with zeta := false, zetaDelta := false }) (whnfCore s)
    if s' != s then return .visit s'
    if let .const c _ := s.getAppFn then
      if ← unfoldable c then
        if let some s'' ← unfoldDefinition? s then return .visit s''.headBeta
    return .continue)

/-- A fold of scalars `Fin.foldl n g init` in the body that mentions a variable of the first pass (a closed one is
a parameter), outermost first. -/
def findFold? (e : Lean.Expr) : CM (Option Lean.Expr) := do
  let l := (← info).locals
  return e.find? fun s =>
    s.isAppOfArity ``Fin.foldl 4 && !s.hasLooseBVars && s.hasAnyFVar (fun fv => l.contains fv)


/-- The kind of a value of the body: a scalar (`none`), or a small tensor of a literal shape (`some (rk, sh, N)`). -/
abbrev Kind := Option (Lean.Expr × Lean.Expr × Nat)

/-- The IR type of a kind. -/
def Kind.ty : Kind → Lean.Expr
  | none => mkConst ``Ty.real
  | some (rk, sh, _) => mkApp2 (mkConst ``Ty.arr) rk sh

/-- The IR of the loop `for i in [0:n] do body` over the accumulator, in the context `Γ` of the fold. -/
def loopIR (ec : ECtx) (σ : Lean.Expr) (Γ : List Lean.Expr) (irn irg : Lean.Expr) : Lean.Expr :=
  let Γa := listTy (σ :: Γ)
  mkApp5 (mkConst ``Stmt.forRange) ec.S Γa (irLitInt ec.S Γa 0) irn irg

/-- The kind of a type: the scalar, a small tensor of a literal shape, or neither. -/
def kindOf? (t : Lean.Expr) : CM (Option Kind) := do
  if ← isScalar t then return some none
  if let some dims ← smallDims? t then
    let ta := t.getAppArgs
    return some (some (ta[3]!, ta[4]!, dims.foldl (· * ·) 1))
  return none

/-- Whether a value of type `t` is kept as locals of the kernel: a scalar, a small tensor, or a pair of such. -/
partial def isLocalTy (t : Lean.Expr) : CM Bool := do
  if (← kindOf? t).isSome then return true
  let t ← instantiateMVars t
  if t.isAppOfArity ``Prod 2 then return (← isLocalTy (t.getArg! 0)) && (← isLocalTy (t.getArg! 1))
  return false

/-- **A `let` at the head of the value of a `let`**: `let y := (let r := w; t); b` is `let r := w; let y := t; b` when `y` is kept as
locals (`isLocalTy`), the same term up to `zeta`. So `r` is computed once, as a local of the kernel; the value of a `let` is
compiled entry by entry, with the `let`s in it substituted, and would compute it at each use. -/
def headLet? (e : Lean.Expr) : CM (Option Lean.Expr) := do
  let .letE n t v b _ := e | return none
  let .letE n' t' v' w _ := (← instantiateMVars v).consumeMData | return none
  unless ← isLocalTy t do return none
  return some (← withLocalDeclD n' t' fun x =>
    return mkLet n' t' v' ((mkLet n t (w.instantiate1 x) b).abstract #[x]))

/-- **A `let` of a pair**: `let p : X × Y := v; b` is `let p₁ : X := v.1; let p₂ : Y := v.2; b[p := (p₁, p₂)]` when
`X` and `Y` are kept as locals (`isLocalTy`), the same term up to `zeta`, the eta law of structures and the
projections of a pair, which are reduced in `b`. So each component is computed once, as a local of the kernel, and not
at each use (a pair is no kernel value: without this the `let` is substituted). A value that is a pair `(a, c)` gives
its components; the `let`s at the head of the value are moved out before (`headLet?`), so what the components share is computed
once. Structures other than `Prod` are not split. -/
def pairLet? (e : Lean.Expr) : CM (Option Lean.Expr) := do
  let .letE n t v b _ := e | return none
  let t ← instantiateMVars t
  unless t.isAppOfArity ``Prod 2 do return none
  let X := t.getArg! 0
  let Y := t.getArg! 1
  unless (← isLocalTy X) && (← isLocalTy Y) do return none
  let v := (← instantiateMVars v).consumeMData
  let (v₁, v₂) ← if v.isAppOfArity ``Prod.mk 4 then pure (v.getArg! 2, v.getArg! 3)
    else pure (← mkAppM ``Prod.fst #[v], ← mkAppM ``Prod.snd #[v])
  let n₁ := n.appendAfter "₁"
  let n₂ := n.appendAfter "₂"
  withLocalDeclD n₁ X fun y₁ => withLocalDeclD n₂ Y fun y₂ => do
    let b' := b.instantiate1 (← mkAppM ``Prod.mk #[y₁, y₂])
    -- the projections of the new pair are its components
    let b' ← Meta.transform b' (post := fun s => do
      if (s.isAppOfArity ``Prod.fst 3 || s.isAppOfArity ``Prod.snd 3) && s.appArg!.isAppOfArity ``Prod.mk 4 then
        return .done (if s.isAppOfArity ``Prod.fst 3 then s.appArg!.getArg! 2 else s.appArg!.getArg! 3)
      if let .proj ``Prod i a := s then
        if a.isAppOfArity ``Prod.mk 4 then return .done (a.getArg! (2 + i))
      return .continue)
    return some (mkLet n₁ X v₁ ((mkLet n₂ Y v₂ (b'.abstract #[y₂])).abstract #[y₁]))

/-- A value of a kind: its IR expression and the proof that it evaluates to `x`. -/
def valueOf (ec : ECtx) (sc : Scope) (kind : Kind) (x : Lean.Expr) : (Emit ⊕ Array Emit) → MetaM (Lean.Expr × Lean.Expr)
  | .inl e => e ec
  | .inr comps => match kind with
    | some (rk, sh, N) => vecOf ec sc comps x rk sh N
    | none => throwError "compile_ofFn: internal error: components of a scalar"

/-- The subterms of `e` that satisfy `p`, outermost first, each once. -/
partial def subterms (e : Lean.Expr) (p : Lean.Expr → Bool) : Array Lean.Expr :=
  ((go e).run ({}, #[])).2.2
where
  go (e : Lean.Expr) : StateM (Std.HashSet Lean.Expr × Array Lean.Expr) Unit := do
    if (← get).1.contains e then return
    modify fun (seen, out) => (seen.insert e, if p e then out.push e else out)
    match e with
    | .app f a => go f; go a
    | .lam _ t b _ | .forallE _ t b _ => go t; go b
    | .letE _ t v b _ => go t; go v; go b
    | .mdata _ b => go b
    | .proj _ _ b => go b
    | _ => return

/-- The complex scalars of the body `e` made pairs of the kernel, one step: a body `e'` with the proof `e' = e`.

* A compound operand that a formula reads several times (of a product, a quotient, a modulus) becomes a `let`;
* a quotient and a modulus are rewritten to their real formulas (`Lemmas.cxDiv`, `Lemmas.cxAbs`), whose `let`s are then floated;
* a fold of complex scalars is a fold of pairs (`Lemmas.cxFoldl`);
* `let z : K := v; b` is `let p := Cx.toPair v; b` at `z = Cx.ofPair p`.

`none`: there is nothing to do at the head of `e`. -/
partial def complexStep? (e : Lean.Expr) : CM (Option (Lean.Expr × Lean.Expr)) := do
  let i ← info
  -- what is translated in the scope of `e`: the value of a `let`, else the whole body
  let (here, put) : Lean.Expr × (Lean.Expr → Lean.Expr) := match e with
    | .letE n t v b nd => (v, fun v' => .letE n t v' b nd)
    | _ => (e, id)
  let some (s, cx) ← findComplex? here | do
    -- no formula to prepare: a `let` of a complex scalar
    let .letE n t v b _ := e | return none
    let some cx ← complex? t | return none
    let v := v.consumeMData
    let motive := mkLambda n .default t b
    let fieldOps ← mkAppOptM ``ROps.toFieldOps #[i.R, i.instROps]
    let ofPair (q : Lean.Expr) : MetaM Lean.Expr :=
      mkAppOptM ``Cx.ofPair #[i.R, cx.K, fieldOps, cx.instRC, i.Rt, i.instST, q]
    let (pair, h) ← if v.isAppOf ``Cx.ofPair then pure (v.appArg!, ← mkEqRefl v) else do
      pure (← mkAppOptM ``Cx.toPair #[i.R, cx.K, fieldOps, cx.instRC, i.Rt, i.instST, v],
        ← applyNamed ``Cx.Lemmas.ofPair_toPair [(`R, i.R), (`K, cx.K), (`Rt, i.Rt)] [v])
    let pairTy ← inferType pair
    let e' ← withLocalDeclD n pairTy fun q => return mkLet n pairTy pair ((b.instantiate1 (← ofPair q)).abstract #[q])
    return some (e', ← mkCongrArg motive h)
  -- a compound operand that the formula reads twice
  let operand ← match s.getAppFn.constName? with
    | some ``Fin.foldl => pure none
    | some ``RCOps.cabs => if ← atomic s.appArg! then pure none else pure (some s.appArg!)
    | _ =>
      if !(← atomic s.appFn!.appArg!) then pure (some s.appFn!.appArg!)
      else if !(← atomic s.appArg!) then pure (some s.appArg!)
      else pure none
  if let some o := operand then
    return some (← letOf `z cx.K o e, ← mkEqRefl e)
  -- the equation of the formula, the `let`s of its right side around the body
  let a := s.getAppArgs
  let h ← match s.getAppFn.constName? with
    | some ``HDiv.hDiv => applyNamed ``Lemmas.cxDiv [(`R, i.R), (`K, cx.K)] [a[4]!, a[5]!]
    | some ``RCOps.cabs => applyNamed ``Lemmas.cxAbs [(`R, i.R), (`K, cx.K)] [a[4]!]
    | _ => applyNamed ``Lemmas.cxFoldl [(`R, i.R), (`K, cx.K), (`Rt, i.Rt)] [a[2]!, a[3]!]
  let some (_, _, s') := (← inferType h).eq? | throwError "compile_ofFn: internal error: a complex formula"
  let motive ← withLocalDeclD `x (← inferType s) fun x => mkLambdaFVars #[x] (put (replaceTerm here s x))
  let e' ← around (← Core.betaReduce s') fun w => put (replaceTerm here s w)
  return some (e', ← mkCongrArg motive (← mkEqSymm h))
where
  /-- A scalar that costs nothing to read twice: a local, a closed scalar, an entry of a tensor. -/
  atomic (o : Lean.Expr) : CM Bool := do
    let o := o.consumeMData
    return (← isClosed o) || o.isFVar || o.isAppOfArity ``GetElem.getElem 8 ||
      (o.isAppOf ``Cx.ofPair && o.appArg!.isFVar)
  /-- The first formula of complex scalars to prepare in `e`: a product with a compound operand, a quotient, a modulus,
  a fold. -/
  findComplex? (e : Lean.Expr) : CM (Option (Lean.Expr × Complex)) := do
    let l := (← info).locals
    for s in subterms e fun s => (s.isAppOfArity ``HMul.hMul 6 || s.isAppOfArity ``HDiv.hDiv 6 ||
        s.isAppOfArity ``RCOps.cabs 5 || s.isAppOfArity ``Fin.foldl 4) && !s.hasLooseBVars &&
        s.hasAnyFVar (fun fv => l.contains fv) do
      let t := if s.isAppOfArity ``RCOps.cabs 5 then s.getArg! 1 else s.getArg! 0
      if let some cx ← complex? t then
        if s.isAppOfArity ``HMul.hMul 6 then
          if (← atomic s.appFn!.appArg!) && (← atomic s.appArg!) then continue
        return some (s, cx)
    return none
  /-- The `let`s of `w` around `k` of what is under them. -/
  around (w : Lean.Expr) (k : Lean.Expr → Lean.Expr) : MetaM Lean.Expr := do
    if let .letE n t v b _ := w then
      withLocalDeclD n t fun x => return mkLet n t v ((← around (b.instantiate1 x) k).abstract #[x])
    else return k w

mutual

/-- A body: the `let`s whose value is a scalar are the `let`s of the kernel (the others are substituted), a `let`
of a fold of scalars is a loop, and the returned scalar. A fold inside an expression is first made a `let` (the
same term up to `zeta`). A `Body` node with the value `e`. -/
partial def compileBody (e : Lean.Expr) : CM Emit := do
  let e := e.consumeMData
  if let some e' ← headLet? e then return ← compileBody e'
  if let some e' ← pairLet? e then return ← compileBody e'
  if let some (e', h) ← complexStep? e then
    let eb ← compileBody e'
    return fun ec => do
      let (ir, pf) ← eb ec
      return (ir, ← mkEqTrans pf h)
  if let .letE n t v b _ := e then
    if v.isAppOfArity ``Fin.foldl 4 then
      if (← kindOf? t).isSome then return ← compileFoldLet n v b
    if ← isScalar t then
      let ev ← compileReal v
      let sc ← scope
      return ← withLocal n t fun y => do
        let sc' : Scope := { tys := tyReal :: sc.tys, vars := y.fvarId! :: sc.vars, ρ := ← pushEnv tyReal y sc }
        let eb ← withReader (fun (i, _) => (i, sc')) (compileBody (b.instantiate1 y))
        let outTy := (← info).outTy
        return fun ec => do
          let (irv, hv) ← ev ec
          let (irb, hb) ← eb ec
          let ir := mkApp6 (mkConst ``Body.letMut) ec.S (listTy sc.tys) tyReal outTy irv irb
          let hb' ← mkLambdaFVars #[y] hb
          return (ir, ← mkAppM ``Lemmas.letMut #[hv, hb'])
    if let some dims ← smallDims? t then
      -- a small tensor: one local of the IR type `real[s]`
      let N := dims.foldl (· * ·) 1
      let comps ← compileSmall v
      let sc ← scope
      let ta := t.getAppArgs
      let rk := ta[3]!; let sh := ta[4]!
      let arrTy := mkApp2 (mkConst ``Ty.arr) rk sh
      return ← withLocal n t fun y => do
        let sc' : Scope := { tys := arrTy :: sc.tys, vars := y.fvarId! :: sc.vars, ρ := ← pushEnv arrTy y sc }
        let eb ← withReader (fun (i, _) => (i, sc')) (compileBody (b.instantiate1 y))
        let outTy := (← info).outTy
        return fun ec => do
          let (irv, hv) ← vecOf ec sc comps v rk sh N
          let (irb, hb) ← eb ec
          let ir := mkApp6 (mkConst ``Body.letMut) ec.S (listTy sc.tys) arrTy outTy irv irb
          return (ir, ← mkAppM ``Lemmas.letMut #[hv, ← mkLambdaFVars #[y] hb])
    return ← compileBody (b.instantiate1 v)
  let e ← Core.betaReduce e
  if let some e' ← floatLet? e then return ← compileBody e'
  if let some fold ← findFold? e then
    if (← kindOf? (← inferType fold)).isSome then
      return ← compileBody (← letOf `s (← inferType fold) fold e)
  let sc ← scope
  if let some (rk, sh, N) := (← info).outShape then
    -- a small tensor: `vofFn` of its components (`Lemmas.vofFn`)
    let comps ← compileSmall e
    unless comps.size == N do unsupported "small tensor result (its shape)" e
    let outTy := (← info).outTy
    return fun ec => do
      let (ir, pv) ← vecOf ec sc comps e rk sh N
      return (mkApp4 (mkConst ``Body.ret) ec.S (listTy sc.tys) outTy ir, ← mkAppM ``Lemmas.ret #[pv])
  let er ← compileReal e
  return fun ec => do
    let (ir, pf) ← er ec
    return (mkApp4 (mkConst ``Body.ret) ec.S (listTy sc.tys) tyReal ir, ← mkAppM ``Lemmas.ret #[pf])

/-- The loop of a fold `Fin.foldl n g init` in the current scope: the initial value, the number of iterations (in
the scope of the accumulator), and the body of the loop, a statement that sets the accumulator (`compileStmt`),
whose proof is in the form of `Lemmas.loopFold`. -/
partial def compileFoldParts (fold : Lean.Expr) : CM (Kind × Emit × Emit × Emit) := do
  let args := fold.getAppArgs
  let α := args[0]!; let n := args[1]!; let g := args[2]!; let init := args[3]!
  let some kind ← kindOf? α | unsupported "fold (its accumulator is a scalar or a small tensor)" fold
  let σ := kind.ty
  let sc ← scope
  let evI ← if kind.isSome then Sum.inr <$> compileSmall init else Sum.inl <$> compileReal init
  let ev : Emit := fun ec => valueOf ec sc kind init evI
  let scAcc : Scope := { tys := σ :: sc.tys, vars := (← mkFreshFVarId) :: sc.vars, ρ := ← pushEnv σ init sc }
  let en ← withReader (fun (i, _) => (i, scAcc)) (compileNat n)
  let finN := mkApp (mkConst ``Fin) n
  let eg ← withLocal `i finN fun i => withLocal `acc α fun acc => do
    let scIn : Scope := { tys := σ :: sc.tys, vars := acc.fvarId! :: sc.vars, ρ := ← pushEnv σ acc sc }
    let iEnc := natEnc (← mkAppM ``Fin.val #[i])
    let ρb ← withReader (fun (inf, _) => (inf, scIn)) (pushEnv tyInt iEnc scIn)
    let scB : Scope := { tys := tyInt :: scIn.tys, vars := i.fvarId! :: scIn.vars, ρ := ρb }
    let gb := (mkApp2 g acc i).headBeta
    -- the body sets the accumulator, the variable number `1`
    let es ← withReader (fun (inf, _) => (inf, scB)) (compileStmt gb 1 kind)
    let inf ← info
    return fun ec => do
      let (irs, hs) ← es ec
      let after := mkApp4 (mkConst ``Prod.mk [0, 0]) (mkApp4 (mkConst ``Ty.denote) inf.R inf.Rt inf.instST tyInt)
        (mkApp4 (mkConst ``Env) inf.R inf.Rt inf.instST (listTy scIn.tys)) iEnc
        (mkApp4 (mkConst ``Prod.mk [0, 0]) (mkApp4 (mkConst ``Ty.denote) inf.R inf.Rt inf.instST σ)
          (mkApp4 (mkConst ``Env) inf.R inf.Rt inf.instST (listTy sc.tys)) gb sc.ρ)
      let hs := hint hs (← mkEq (← mkAppM ``Stmt.eval #[ec.c, irs, ρb]) after)
      return (irs, ← mkLambdaFVars #[i, acc] hs)
  return (kind, ev, en, eg)

/-- `let s := Fin.foldl n g init; b`: `let mut acc := init; for i in [0:n] do …`, then `b` with `s` the
accumulator (`Lemmas.foldl`). -/
partial def compileFoldLet (sName : Name) (fold b : Lean.Expr) : CM Emit := do
  let sc ← scope
  let (kind, ev, en, eg) ← compileFoldParts fold
  let σ := kind.ty
  let (eb, sFv) ← withLocal sName (fold.getAppArgs[0]!) fun s' => do
    let sc' : Scope := { tys := σ :: sc.tys, vars := s'.fvarId! :: sc.vars, ρ := ← pushEnv σ s' sc }
    return (← withReader (fun (i, _) => (i, sc')) (compileBody (b.instantiate1 s')), s')
  let outTy := (← info).outTy
  return fun ec => do
    let (irv, hv) ← ev ec
    let (irn, hn) ← en ec
    let (irg, hg) ← eg ec
    let (irb, hb) ← eb ec
    let Γa := listTy (σ :: sc.tys)
    let ir := mkApp6 (mkConst ``Body.letMut) ec.S (listTy sc.tys) σ outTy irv
      (mkApp5 (mkConst ``Body.seq) ec.S Γa outTy (loopIR ec σ sc.tys irn irg) irb)
    return (ir, ← mkAppM ``Lemmas.foldl #[hv, hn, hg, ← mkLambdaFVars #[sFv] hb])

/-- A statement that sets the variable number `k` of the scope, of the kind `kind` (a scalar or a small tensor), to
the value of `e` (with `let`s and folds as in `compileBody`): the proof is `s.eval c ρ = Env.set v e ρ`. -/
partial def compileStmt (e : Lean.Expr) (k : Nat) (kind : Kind) : CM Emit := do
  let e := e.consumeMData
  if let some e' ← headLet? e then return ← compileStmt e' k kind
  if let some e' ← pairLet? e then return ← compileStmt e' k kind
  if let some (e', h) ← complexStep? e then
    let es ← compileStmt e' k kind
    return fun ec => do
      let (ir, pf) ← es ec
      return (ir, ← mkAppM ``Lemmas.stmtCast #[pf, h])
  let sc ← scope
  if let .letE n t v b _ := e then
    if v.isAppOfArity ``Fin.foldl 4 && (← kindOf? t).isSome then
      let (fk, ev, en, eg) ← compileFoldParts v
      let σ := fk.ty
      let (et, sFv) ← withLocal n t fun s' => do
        let sc' : Scope := { tys := σ :: sc.tys, vars := s'.fvarId! :: sc.vars, ρ := ← pushEnv σ s' sc }
        return (← withReader (fun (i, _) => (i, sc')) (compileStmt (b.instantiate1 s') (k + 1) kind), s')
      return fun ec => do
        let (irv, hv) ← ev ec
        let (irn, hn) ← en ec
        let (irg, hg) ← eg ec
        let (irt, ht) ← et ec
        let Γa := listTy (σ :: sc.tys)
        let ir := mkApp5 (mkConst ``Stmt.letMut) ec.S (listTy sc.tys) σ irv
          (mkApp4 (mkConst ``Stmt.seq) ec.S Γa (loopIR ec σ sc.tys irn irg) irt)
        return (ir, ← mkAppM ``Lemmas.stmtFold #[hv, hn, hg, ← mkLambdaFVars #[sFv] ht])
    if let some (some (rk, sh, N)) ← kindOf? t then
      -- a small tensor: one local `real[s]`
      let comps ← compileSmall v
      let arrTy := mkApp2 (mkConst ``Ty.arr) rk sh
      let (es, yFv) ← withLocal n t fun y => do
        let sc' : Scope := { tys := arrTy :: sc.tys, vars := y.fvarId! :: sc.vars, ρ := ← pushEnv arrTy y sc }
        return (← withReader (fun (i, _) => (i, sc')) (compileStmt (b.instantiate1 y) (k + 1) kind), y)
      return fun ec => do
        let (irv, hv) ← vecOf ec sc comps v rk sh N
        let (irs, hs) ← es ec
        let ir := mkApp5 (mkConst ``Stmt.letMut) ec.S (listTy sc.tys) arrTy irv irs
        return (ir, ← mkAppM ``Lemmas.stmtLet #[hv, ← mkLambdaFVars #[yFv] hs])
    if ← isScalar t then
      let ev ← compileReal v
      let (es, yFv) ← withLocal n t fun y => do
        let sc' : Scope := { tys := tyReal :: sc.tys, vars := y.fvarId! :: sc.vars, ρ := ← pushEnv tyReal y sc }
        return (← withReader (fun (i, _) => (i, sc')) (compileStmt (b.instantiate1 y) (k + 1) kind), y)
      return fun ec => do
        let (irv, hv) ← ev ec
        let (irs, hs) ← es ec
        let ir := mkApp5 (mkConst ``Stmt.letMut) ec.S (listTy sc.tys) tyReal irv irs
        return (ir, ← mkAppM ``Lemmas.stmtLet #[hv, ← mkLambdaFVars #[yFv] hs])
    return ← compileStmt (b.instantiate1 v) k kind
  let e ← Core.betaReduce e
  if let some e' ← floatLet? e then return ← compileStmt e' k kind
  if let some fold ← findFold? e then
    if (← kindOf? (← inferType fold)).isSome then
      return ← compileStmt (← letOf `s (← inferType fold) fold e) k kind
  let ev ← if kind.isSome then Sum.inr <$> compileSmall e else Sum.inl <$> compileReal e
  return fun ec => do
    let (ir, pf) ← valueOf ec sc kind e ev
    let v ← mkVar sc.tys k
    let st := mkApp5 (mkConst ``Stmt.assign) ec.S (listTy sc.tys) kind.ty v ir
    return (st, ← mkAppM ``Lemmas.stmtRet #[v, pf])

end

/-- `(x₀, (x₁, …, ()))` of the types `tys`. -/
def mkTuple (tys : List Lean.Expr) (xs : List Lean.Expr) : MetaM Lean.Expr := do
  match tys, xs with
  | τ :: tys, x :: xs => do
    let rest ← mkTuple tys xs
    return mkApp4 (mkConst ``Prod.mk [0, 0]) τ (← inferType rest) x rest
  | _, _ => return mkConst ``Unit.unit

/-- The equations `lhs = rhs` tagged `@[kernel_rewrite]`. -/
initialize kernelRewriteExt : SimpleScopedEnvExtension Name (Array Name) ←
  registerSimpleScopedEnvExtension { addEntry := fun s n => s.push n, initial := #[] }

initialize registerBuiltinAttribute {
  name := `kernel_rewrite
  descr := "an equation `lhs = rhs` that `compile_ofFn` rewrites with before it translates a body: the way to give \
    the translator a function in a form it translates (a fold as `Fin.foldl`)"
  add := fun decl _ kind => kernelRewriteExt.add decl kind
}

/-- The body rewritten by the equations tagged `@[kernel_rewrite]` (`simp only` with them, keeping the `let`s), with
the proof `body = body'`; `none` if none applies. -/
def rewriteBody (e : Lean.Expr) : MetaM (Option (Lean.Expr × Lean.Expr)) := do
  let names := kernelRewriteExt.getState (← getEnv)
  if names.isEmpty then return none
  let mut thms : SimpTheorems := {}
  for n in names do thms ← thms.addConst n
  let mut cfg : Simp.Config := {}
  cfg := { cfg with zeta := false, zetaDelta := false, proj := false, iota := false }
  cfg := { cfg with autoUnfold := false, unfoldPartialApp := false }
  let ctx ← Simp.mkContext (config := cfg) (simpTheorems := #[thms]) (congrTheorems := ← getSimpCongrTheorems)
  let (r, _) ← simp e ctx (simprocs := #[])
  if r.expr == e then return none
  return some (r.expr, ← r.getProof)

/-- **The arguments of a goal `OfFnKernel R f`**, by name, in the order of the binders of `OfFnKernel`:
`@OfFnKernel R Rs _ Rt _ _ _ X Ks K nX _ _ _ ke J nJ _ q sh _ f`. -/
structure GoalArgs where
  R : Lean.Expr
  Rs : Lean.Expr
  instROps : Lean.Expr
  Rt : Lean.Expr
  instST : Lean.Expr
  instFlat : Lean.Expr
  instArr : Lean.Expr
  X : Lean.Expr
  Ks : Lean.Expr
  K : Lean.Expr
  nX : Lean.Expr
  instFlatX : Lean.Expr
  instArrX : Lean.Expr
  instReprX : Lean.Expr
  ke : Lean.Expr
  J : Lean.Expr
  nJ : Lean.Expr
  instIdx : Lean.Expr
  q : Lean.Expr
  sh : Lean.Expr
  instTIT : Lean.Expr
  f : Lean.Expr

/-- The arguments of a goal `OfFnKernel R f` (after `whnfR`); `none` for another goal. The one place that reads
them by position. -/
def GoalArgs.ofGoal? (ty : Lean.Expr) : Option GoalArgs :=
  if ty.isAppOfArity ``OfFnKernel 22 then
    let a := ty.getAppArgs
    some { R := a[0]!, Rs := a[1]!, instROps := a[2]!, Rt := a[3]!, instST := a[4]!, instFlat := a[5]!,
           instArr := a[6]!, X := a[7]!, Ks := a[8]!, K := a[9]!, nX := a[10]!, instFlatX := a[11]!,
           instArrX := a[12]!, instReprX := a[13]!, ke := a[14]!, J := a[15]!, nJ := a[16]!, instIdx := a[17]!,
           q := a[18]!, sh := a[19]!, instTIT := a[20]!, f := a[21]! }
  else none

/-- The scalar and its storage: `R Rs [ROps R] Rt [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
[ArrayType Rs R]`, the first arguments of the launches. -/
def GoalArgs.scalarArgs (g : GoalArgs) : Array Lean.Expr :=
  #[g.R, g.Rs, g.instROps, g.Rt, g.instST, g.instFlat, g.instArr]

/-- The element type and its storage: `X Ks K nX [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
[KernelElem X R]`. -/
def GoalArgs.elemArgs (g : GoalArgs) : Array Lean.Expr :=
  #[g.X, g.Ks, g.K, g.nX, g.instFlatX, g.instArrX, g.instReprX, g.ke]

/-- The index type of the launch: `J nJ [IndexType J nJ] q sh [TensorIndexType J nJ q sh]`. -/
def GoalArgs.indexArgs (g : GoalArgs) : Array Lean.Expr := #[g.J, g.nJ, g.instIdx, g.q, g.sh, g.instTIT]

/-- All the arguments, in the order of `OfFnKernel` (and of the first binders of `OfFnKernel.mk`). -/
def GoalArgs.toArray (g : GoalArgs) : Array Lean.Expr :=
  g.scalarArgs ++ g.elemArgs ++ g.indexArgs ++ #[g.f]

/-- The translation of a goal `OfFnKernel R f`: the arguments of the goal, the kernel, its parameters and its
inputs, and the proof of the field `evalAt_eq`. -/
structure Result where
  goal : GoalArgs
  kernel : Lean.Expr
  params : Lean.Expr
  ins : Lean.Expr
  evalAtEq : Lean.Expr
  /-- The input buffers: the term of each and its IR type. -/
  bufs : List (Lean.Expr × Lean.Expr)

/-- **The translation** for the type `ty`, `OfFnKernel R f` up to reducible unfolding. With `reduce` the body of `f` is a fold
that does not mention the index of the work item: it is the loop of the kernel (without it a closed scalar is a parameter,
computed by the caller). -/
def compileOfFn (ty : Lean.Expr) (reduce : Bool := false) : MetaM Result := do
  let ty ← whnfR (← instantiateMVars ty)
  let some g := GoalArgs.ofGoal? ty | throwError "compile_ofFn: the goal is not `OfFnKernel R f`:{indentExpr ty}"
  let R := g.R; let Rt := g.Rt; let instST := g.instST
  let X := g.X; let J := g.J; let sh := g.sh; let f := g.f
  -- the element: a scalar, or a small tensor of a literal shape
  let (outTy, outShape) ← do
    if X.isAppOf ``SmallTensor then
      let some dims ← smallDims? X | throwError "compile_ofFn: the shape of the small tensors must be literal:{indentExpr X}"
      let xa := X.getAppArgs
      let rk := xa[3]!; let shX := xa[4]!
      pure (mkApp2 (mkConst ``Ty.arr) rk shX, some (rk, shX, dims.foldl (· * ·) 1))
    else pure (tyReal, none)
  let jName := match f with | .lam n .. => n | _ => `j
  let outer ← getLCtx
  let cx? ← ((complex? X).run ({ R, Rs := g.Rs, instROps := g.instROps, Rt, instST, locals := #[], item := ⟨`j⟩ },
    { ρ := mkConst ``Unit.unit })).run' {}
  withLocalDeclD jName J fun j => do
    let body0 := (mkApp f j).headBeta
    -- a complex scalar is returned as its pair
    let (body0, outTy, outShape) ← match cx? with
      | none => pure (body0, outTy, outShape)
      | some cx => do
        let pair ← mkAppOptM ``Cx.toPair #[R, cx.K, none, cx.instRC, Rt, instST, body0]
        let a := (← inferType pair).getAppArgs
        pure (pair, mkApp2 (mkConst ``Ty.arr) a[3]! a[4]!, some (a[3]!, a[4]!, 2))
    -- the equations tagged `@[kernel_rewrite]`, applied first
    let (body, hRw?) ← match ← rewriteBody body0 with
      | some (b, h) => pure (b, some h)
      | none => pure (body0, none)
    let jd ← j.fvarId!.getDecl
    let inf : Info := { R, Rs := g.Rs, instROps := g.instROps, Rt, instST, locals := #[j.fvarId!], item := j.fvarId!, outTy, outShape }
    let sc0 : Scope := { ρ := mkConst ``Unit.unit }
    let body ← prepare body outer
    -- the fold of a reduction is the loop of the work item also where it is closed
    let body := if reduce then .letE `s X body (.bvar 0) false else body
    let (eb, st) ← ((compileBody body).run (inf, sc0)).run {}
    -- the signature
    let paramTys := st.params.toList.map (·.ty)
    let bufTys := st.bufIns.toList.map (·.2)
    let S := mkApp3 (mkConst ``Sig.mk) (listTy paramTys) (listTy bufTys) (listTy [])
    let denote (τ : Lean.Expr) := mkApp4 (mkConst ``Ty.denote) R Rt instST τ
    let params ← mkTuple (paramTys.map denote) (st.params.toList.map (·.val))
    let abs := st.bufIns.toList.map (·.1)
    let anyTys ← abs.mapM inferType
    let ins ← mkTuple anyTys abs
    -- the scalar by name: without an input buffer `ins` does not mention it
    let views ← applyNamed ``Ins.views [(`R, R), (`Rs, g.Rs), (`Rt, Rt)] [listTy bufTys, ins]
    let gid ← mkAppM ``Fin.val #[← mkAppM ``IndexType.toFin #[j]]
    let odims ← mkAppM ``HTuple.toList #[sh]
    let c ← mkAppOptM ``Ctx.mk #[R, Rt, instST, S, params, views, gid, odims]
    let ec : ECtx := { ctx4 := #[R, g.instROps, Rt, instST], S, c, params, views, odims, paramTys, bufTys }
    let (irBody, pf) ← withExistingLocalDecls (jd :: st.decls.toList) (eb ec)
    if irBody.hasFVar then
      throwError "compile_ofFn: internal error: the kernel depends on a variable{indentExpr irBody}"
    let kernel := mkApp3 (mkConst ``ElemKernel.mk) outTy S irBody
    let evalAt ← mkAppM ``ElemKernel.evalAt #[kernel, params, views, gid, odims]
    let pf ← match hRw? with
      | some h => mkEqTrans (hint pf (← mkEq evalAt body)) (← mkEqSymm h)
      | none => pure pf
    let pf ← match cx? with
      | none => pure (hint pf (← mkEq evalAt (mkApp f j)))
      | some cx => applyNamed ``Lemmas.cxOut [(`R, R), (`K, cx.K), (`Rt, Rt), (`z, mkApp f j)] [pf]
    let pfAll ← mkLambdaFVars #[j] pf
    return { goal := g, kernel, params, ins, evalAtEq := pfAll, bufs := st.bufIns.toList }

end

end NumLean.KernelLang.Compile
