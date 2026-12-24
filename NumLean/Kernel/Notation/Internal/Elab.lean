/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Syntax
public meta import Lean

/-!
# The front end of the kernel notation: expressions and statements

Not needed to use the notation. `Elab.elabExpr`, `Elab.elabStmt` and `Elab.elabBody` turn the syntax of
`Notation/Syntax.lean` into terms of the typed IR: they resolve names (`Elab.Scope`), check the kernel types
themselves (`Elab.MTy`) and report a type error at the offending subterm. `Elab.KInfo` collects what the editor
shows (binders, uses, core names). `Elab.anfStmts` turns calls of kernel functions inside expressions into
statements; `Elab.callsKFun`, `Elab.preScope` and `Elab.elabPre` place such statements in a block in front of the
statement of the call (a step of a work-group program, where a declaration is a private variable).
-/

public meta section

namespace NumLean.KernelLang

open NumLean.Tensor

open Lean
namespace Elab

/-- The names of the core functions: the ones that are operations of the IR (an overloaded name has one meaning
per type, see `useOverload`). Every other function is a `Prim` or a `KFun`: a Lean
value in scope, or in the namespace `NumLean.KernelLang.KFun` (the library: `matmul`, `det`, `inv`, …). -/
def builtinNames : List String :=
  ["len", "sqrt", "exp", "log", "sin", "cos", "abs", "min", "max", "real", "select", "dot", "vec", "ivec",
    "extent", "oextent", "prodPow"]


/-- The types as the macro knows them. The dimension of a vector is a Lean term (it may be a variable of the
function that builds the kernel), so the macro checks only that both sides are vectors and leaves the equality of
the dimensions to Lean's elaborator, through the types of the IR. -/
inductive MTy where
  | real
  | int
  | bool
  | vec (n : Term)
  /-- A matrix `real[m, n]`: the IR type is `Ty.mat m n`, a small array of the shape `h(m, n)`, row-major. -/
  | mat (m n : Term)
  /-- `u32` (`false`) or `u64` (`true`). -/
  | uint (b : Bool)
  /-- A vector of integers `int[n]`. -/
  | ivec (n : Term)
  deriving Inhabited

/-- Whether two types have the same form; the sizes of vectors and matrices are not compared (Lean checks them). -/
def MTy.same : MTy → MTy → Bool
  | .real, .real => true
  | .int, .int => true
  | .bool, .bool => true
  | .vec _, .vec _ => true
  | .mat _ _, .mat _ _ => true
  | .uint a, .uint b => a == b
  | .ivec _, .ivec _ => true
  | _, _ => false

/-- Whether the type is a vector of reals. -/
def MTy.isVec : MTy → Bool
  | .vec _ => true
  | _ => false

/-- A vector or a matrix: componentwise arithmetic and broadcast apply. -/
def MTy.isArr : MTy → Bool
  | .vec _ => true
  | .mat _ _ => true
  | _ => false

/-- A name for the indices of the work item along a group of axes of the launch, or for the extents of the axes. -/
structure AxisGroup where
  /-- The name, `i` or `e` of `i[d] < e`. -/
  name : Name
  /-- The number of axes `d`. -/
  size : Term
  /-- The vector, an expression of type `int[d]`. -/
  vector : Term
  /-- Its component at an index known when the kernel is built, as a function of that natural number. -/
  component : Term
  /-- The binder, for the editor. -/
  id : Nat

/-- What the macro knows at a program point. -/
structure Scope where
  /-- The locals, outermost first, with their mutability. -/
  locals : Array (Name × MTy × Bool) := #[]
  params : Array (Name × MTy) := #[]
  bufs : Array (Name × MTy) := #[]
  /-- The buffers the statements may store to (none in a per-element kernel). -/
  outs : Array (Name × MTy) := #[]
  /-- The variables of the staged loops around this point (Lean variables of type `Fin d`), with their binders. -/
  staged : Array (Name × Ident × Nat) := #[]
  /-- The binder of each local, parameter and buffer (an index into `KInfo.binders`), for the editor. -/
  localIds : Array Nat := #[]
  paramIds : Array Nat := #[]
  bufIds : Array Nat := #[]
  outIds : Array Nat := #[]
  /-- The number of axes each buffer is declared with (`x[my, mx]` has two; `1` without a declaration). -/
  bufRanks : Array Nat := #[]
  /-- The arguments of a kernel function (`kernel_fn`): each name stands for a Lean term that is a local of the
  caller (`Var Γ τ`), below the locals of the function. -/
  fnArgs : Array (Name × Term × MTy) := #[]
  /-- The binders of `kernel_expr%`: each name stands for a Lean term of type `Expr S Γ τ` (there are no locals). -/
  exprArgs : Array (Name × Term × MTy) := #[]
  /-- In a kernel function with buffer arguments: the Lean term of each buffer of `bufs` (a `Var S.bufs τ` of the
  caller's signature); empty in a kernel, where buffer `b` is the variable `b` of the signature. -/
  bufTerms : Array Term := #[]
  /-- In a work-group program: the number of work items of a group, as a Lean term. -/
  group : Option Term := none
  /-- Names that stand for an integer expression of the position in the launch (the index of the group, and its
  index along an axis), with their binders. -/
  launch : Array (Name × Term × Nat) := #[]
  /-- In a per-element kernel on two axes (`@[i < m, j < n]`): the names of the indices of the work item, with their
  positions in `locals`. A load `x[i, j]` at them is written on the axes of the launch (`Expr.gaxis`), which the
  in-place check accepts (`Expr.isOwnAxesIndex`). -/
  axes : Array (Name × Nat) := #[]
  /-- The groups of axes of the launch (`@[i[d] < e]`): the names that stand for a vector of integers `int[d]`, the indices
  or the extents. -/
  axisGroups : Array AxisGroup := #[]

/-- What the front end records for the editor: the binders of the kernel with their kernel types, each use of a
variable with its binder, and each use of a built-in name. The elaborator turns these into info nodes (hover,
go-to-definition, find references, rename). -/
structure KInfo where
  /-- The binding identifier, the name, the type, and whether it is a buffer. -/
  binders : Array (Syntax × Name × MTy × Bool) := #[]
  /-- The binders that are part of the kernel's signature (parameters and buffers): one that the body does not
  use is not reported as an unused variable. -/
  iface : Array Nat := #[]
  uses : Array (Syntax × Nat) := #[]
  builtins : Array (Syntax × Name) := #[]
  /-- The functions in scope that the kernel calls: whether each is a primitive (`Prim`) or a kernel function
  (`KFun`), and its result type (with holes for the dimensions: Lean finds them). The elaborator reads them off
  the Lean types before the macro runs. -/
  fns : Array (Name × Bool × MTy × Term) := #[]
  /-- The declarations of those functions (for hover and go-to-definition). -/
  fnDecls : Array (Name × Name) := #[]
  /-- The kernel procedures in scope that the kernel calls (`KProc`: buffer arguments, several results): the number
  of buffer arguments, the types of the results, and the callee. -/
  procs : Array (Name × Nat × Array MTy × Term) := #[]
  /-- The number of temporaries made so far. -/
  fresh : Nat := 0

/-- The monad of the front end: macro expansion that also records `KInfo`. -/
abbrev KM := StateT KInfo MacroM

/-- A new binder. -/
def newBinder (stx : Syntax) (n : Name) (τ : MTy) (isBuf : Bool := false) : KM Nat :=
  modifyGet fun s => (s.binders.size, { s with binders := s.binders.push (stx, n, τ, isBuf) })

/-- Records a use of the binder number `id` at `stx`, for the editor. -/
def useBinder (stx : Syntax) (id : Nat) : KM Unit :=
  modify fun s => { s with uses := s.uses.push (stx, id) }

/-- Records a use of the core name whose documentation is the declaration `n`, for the editor. -/
def useBuiltin (stx : Syntax) (n : Name) : KM Unit :=
  modify fun s => { s with builtins := s.builtins.push (stx, n) }

/-- The names with one definition per type: the use is recorded once the type is known. -/
def overloadedNames : List String := ["sqrt", "exp", "log", "sin", "cos", "abs", "min", "max"]

/-- Records the use of the overloaded core name `f`: on reals it is the operation of NumLean's `ROps` (hover and
go-to-definition lead there), otherwise the definition `Builtin.<f><suffix>`. -/
def useOverload (f : Syntax) (suffix : String) : KM Unit :=
  if let .str .anonymous fn := f.getId then
    if suffix == "" then useBuiltin f ((`NumLean.ROps).str fn)
    else useBuiltin f ((`NumLean.KernelLang.Builtin).str (fn ++ suffix))
  else pure ()

/-- The term of the IR type (`Ty`) of a type of the front end. -/
def tyTerm : MTy → MacroM Term
  | .real => `(NumLean.KernelLang.Ty.real)
  | .int => `(NumLean.KernelLang.Ty.int)
  | .bool => `(NumLean.KernelLang.Ty.bool)
  | .vec n => `(NumLean.KernelLang.Ty.vec $n)
  | .mat m n => `(NumLean.KernelLang.Ty.mat $m $n)
  | .uint true => `(NumLean.KernelLang.Ty.uint Bool.true)
  | .uint false => `(NumLean.KernelLang.Ty.uint Bool.false)
  | .ivec n => `(NumLean.KernelLang.Ty.ivec $n)

/-- The name of a type in an error message. -/
def tyName : MTy → String
  | .real => "real"
  | .int => "int"
  | .bool => "bool"
  | .vec _ => "a vector"
  | .mat _ _ => "a matrix"
  | .uint true => "u64"
  | .uint false => "u32"
  | .ivec _ => "an integer vector"

/-- The type that a piece of type syntax (`kty`) denotes. -/
def parseTy (stx : TSyntax `kty) : MacroM MTy :=
  match stx with
  | `(kty| $x:ident) =>
    match x.getId with
    | `real => pure .real
    | `int => pure .int
    | `bool => pure .bool
    | `u32 => pure (.uint false)
    | `u64 => pure (.uint true)
    | n => Macro.throwErrorAt stx s!"unknown type '{n}': expected real, int, bool, u32, u64 or real[n]"
  | `(kty| $x:ident[$n]) =>
    match x.getId with
    | `real => pure (.vec n)
    | `int => pure (.ivec n)
    | n => Macro.throwErrorAt stx s!"unknown type '{n}[…]': the vector types are real[n] and int[n]"
  | `(kty| $x:ident[$m, $n]) =>
    match x.getId with
    | `real => pure (.mat m n)
    | n => Macro.throwErrorAt stx s!"unknown type '{n}[…, …]': only real[m, n] is a matrix type"
  | _ => Macro.throwErrorAt stx "ill-formed type"

/-- `t` under `k` more locals. -/
def thereN : Nat → Term → MacroM Term
  | 0, t => pure t
  | k + 1, t => do `(NumLean.KernelLang.Var.there $(← thereN k t))

/-- The de Bruijn variable with index `i`. -/
def varTerm : Nat → MacroM Term
  | 0 => `(NumLean.KernelLang.Var.here)
  | i + 1 => do `(NumLean.KernelLang.Var.there $(← varTerm i))

/-- The term of the input buffer number `b` of the scope: the variable of the signature in a kernel, the buffer
argument in a kernel function. -/
def bufVar (sc : Scope) (b : Nat) : MacroM Term :=
  if h : b < sc.bufTerms.size then pure sc.bufTerms[b] else varTerm b

/-- The parameter with the name `n`: its position and its type. -/
def findParam (sc : Scope) (n : Name) : Option (Nat × MTy) :=
  (sc.params.findIdx? (·.1 == n)).map fun i => (i, sc.params[i]!.2)

/-- The parameter with the name `n` is declared after the binder number `id`, so inside it: the counter of a loop of the whole group is a
parameter of the code inside. The binders are numbered in the order of their declaration. -/
def paramInside (sc : Scope) (n : Name) (id : Nat) : Bool :=
  (findParam sc n).any fun (i, _) => sc.paramIds[i]! > id

/-- The local with the name `n`, innermost first, unless a parameter that is declared inside it has the name: its de Bruijn index, its type
and whether it is mutable. -/
def findLocal (sc : Scope) (n : Name) : Option (Nat × MTy × Bool) := Id.run do
  let m := sc.locals.size
  for j in [0:m] do
    let i := m - 1 - j
    let (x, τ, isMut) := sc.locals[i]!
    if x == n then return if paramInside sc n sc.localIds[i]! then none else some (j, τ, isMut)
  return none

/-- The variable of a staged loop, sum or vector with the name `n`, innermost first: the Lean variable and its binder. `none` when a local or
a parameter that is declared inside it has the name. (A buffer is no index, so `a[i]` reads the buffer `a` also where `a` is
staged.) -/
def findStaged (sc : Scope) (n : Name) : Option (Ident × Nat) := do
  let (_, a, id) ← sc.staged.findRev? (·.1 == n)
  if let some (i, _, _) := findLocal sc n then
    if sc.localIds[sc.localIds.size - 1 - i]! > id then none
  if paramInside sc n id then none
  return (a, id)

/-- `findStaged` of the expression `e` when it is a name. -/
def stagedVar? (sc : Scope) (e : TSyntax `kexpr) : Option Ident :=
  match e with
  | `(kexpr| $x:ident) => (findStaged sc x.getId).map (·.1)
  | _ => none

/-- The input buffer with the name `n`: its position and the type of its elements. -/
def findBuf (sc : Scope) (n : Name) : Option (Nat × MTy) :=
  (sc.bufs.findIdx? (·.1 == n)).map fun i => (i, sc.bufs[i]!.2)

/-- The group of axes with the name `n`, unless a local, the variable of a staged loop or a parameter has that name. -/
def findAxisGroup (sc : Scope) (n : Name) : Option AxisGroup :=
  if (findLocal sc n).isSome || (findStaged sc n).isSome || (findParam sc n).isSome then none else sc.axisGroups.find? (·.name == n)

/-- The error of a type mismatch at `stx`. -/
def mismatch {α : Type} (stx : Syntax) (got want : MTy) : MacroM α :=
  Macro.throwErrorAt stx s!"type mismatch: this has type {tyName got}, but {tyName want} is expected"

/-- A number known when the kernel is built: a numeral, or the variable of a staged loop or sum. -/
def staticNat (sc : Scope) (e : TSyntax `kexpr) : MacroM Term :=
  match e with
  | `(kexpr| $n:num) => `($n)
  | _ => match stagedVar? sc e with
    | some a => `(($a : Fin _).val)
    | none => Macro.throwErrorAt e "an axis is a numeral or the variable of a staged loop"

/-- An exponent known when the kernel is built: a numeral, the variable of a staged loop, or `↑(n)` (a Lean `Nat`). -/
partial def staticExp (sc : Scope) (e : TSyntax `kexpr) : MacroM Term :=
  match e with
  | `(kexpr| ↑($t)) => `(($t : Nat))
  | `(kexpr| ($e)) => staticExp sc e
  | `(kexpr| $n:num) => `($n)
  | _ => match stagedVar? sc e with
    | some a => `(($a : Fin _).val)
    | none => Macro.throwErrorAt e "an exponent is a numeral, the variable of a staged loop or ↑(n), a Lean natural"

/-- The call of a binary primitive of the unsigned library, with result type `ret`. -/
def ucall (prim : Name) (a b : Term) (ret : MTy) : MacroM Term := do
  `((($(mkCIdent prim)).call ($a, $b, PUnit.unit) : NumLean.KernelLang.Expr _ _ $(← tyTerm ret)))

/-- A numeral, possibly negated or in parentheses: its type follows the context. -/
partial def isNumeral (stx : TSyntax `kexpr) : Bool :=
  match stx with
  | `(kexpr| $_:num) => true
  | `(kexpr| ($e)) => isNumeral e
  | `(kexpr| -$e) => isNumeral e
  | _ => false

mutual

/-- The IR term of an expression and its type; `exp` is the type the context expects, if any (it decides the type
of a numeral, and is otherwise only a hint: the caller checks the result). -/
partial def elabExpr (sc : Scope) (stx : TSyntax `kexpr) (exp : Option MTy) : KM (Term × MTy) :=
  withRef stx do
  -- `floorIn[lo, hi](x)`: the primitive `Lib.floorIn lo hi` (its parts: `floorIn [ lo , hi ] ( x )`)
  if stx.raw.isOfKind ``kexprFloorIn then
    unless stx.raw[0].getId == `floorIn do
      Macro.throwErrorAt stx.raw[0] s!"'{stx.raw[0].getId}[…](…)': only floorIn takes Lean arguments in brackets, \
        floorIn[lo, hi](x)"
    let lo : Term := ⟨stx.raw[2]⟩
    let hi : Term := ⟨stx.raw[4]⟩
    let x' ← elabChecked sc ⟨stx.raw[7]⟩ .real
    -- `Lib.floorIn` is defined after the notation: its name, resolved where the kernel is written
    let floorIn := mkCIdent `NumLean.KernelLang.Lib.floorIn
    return (← `((($floorIn ($lo : Int) ($hi : Int)).call ($x', PUnit.unit) :
      NumLean.KernelLang.Expr _ _ NumLean.KernelLang.Ty.int)), .int)
  -- `ir%(t : τ)(e₁, …)`: the Lean term `t` at the IR of the arguments (its parts: `ir% ( t : τ ) ( args )`)
  if stx.raw.isOfKind ``kexprIr then
    let t : Term := ⟨stx.raw[2]⟩
    let τ ← parseTy ⟨stx.raw[4]⟩
    let mut as : Array Term := #[]
    for a in stx.raw[7].getSepArgs do
      as := as.push (← elabExpr sc ⟨a⟩ none).1
    return (← `((($t) $as* : NumLean.KernelLang.Expr _ _ $(← tyTerm τ))), τ)
  -- `if% c then a else b`: one of the branches, chosen when the kernel is built (its parts: `if% c then a else b`)
  if stx.raw.isOfKind ``kexprIfStaged then
    let c : Term := ⟨stx.raw[1]⟩
    let ((a', τ), (b', _)) ← elabPair sc ⟨stx.raw[3]⟩ ⟨stx.raw[5]⟩ exp
    return (← `((if $c then $a' else $b' : NumLean.KernelLang.Expr _ _ $(← tyTerm τ))), τ)
  match stx with
  | `(kexpr| ($e)) => elabExpr sc e exp
  | `(kexpr| $x:ident) => do
    let n := x.getId
    -- the index of a staged loop: an integer known when the kernel is built
    if let some (a, id) := findStaged sc n then
      useBinder x id
      return (← `(NumLean.KernelLang.Expr.litInt (($a : Fin _).val : Int)), .int)
    if let some (i, τ, _) := findLocal sc n then
      useBinder x (sc.localIds[sc.localIds.size - 1 - i]!)
      return (← `(NumLean.KernelLang.Expr.var $(← varTerm i)), τ)
    if let some (i, τ) := findParam sc n then
      useBinder x (sc.paramIds[i]!)
      return (← `(NumLean.KernelLang.Expr.param $(← varTerm i)), τ)
    if let some g := findAxisGroup sc n then
      useBinder x g.id
      return (g.vector, .ivec g.size)
    -- the position of the group in the launch
    if let some (_, t, id) := sc.launch.find? (·.1 == n) then
      useBinder x id
      return (t, .int)
    -- a binder of `kernel_expr%`: the expression it stands for
    if let some (_, t, τ) := sc.exprArgs.find? (·.1 == n) then
      unless sc.locals.isEmpty do
        Macro.throwErrorAt x s!"'{n}' (an argument of 'kernel_expr%') is used under a local"
      return (t, τ)
    -- an argument or a `let` of a kernel function: the expression it stands for
    if let some (_, t, τ) := sc.fnArgs.reverse.find? (·.1 == n) then
      return (← `(NumLean.KernelLang.Expr.var $(← thereN sc.locals.size t)), τ)
    match n with
    | `gid => useBuiltin x ``NumLean.KernelLang.Builtin.gid; return (← `(NumLean.KernelLang.Expr.gid), .int)
    | `true => return (← `(NumLean.KernelLang.Expr.litBool Bool.true), .bool)
    | `false => return (← `(NumLean.KernelLang.Expr.litBool Bool.false), .bool)
    | _ =>
      if (findBuf sc n).isSome then
        Macro.throwErrorAt x s!"'{n}' is a buffer: read it with {n}[i]"
      Macro.throwErrorAt x s!"unknown variable '{n}'"
  | `(kexpr| $n:num) =>
    -- a numeral is a real where a real or a vector (by broadcast) is expected
    match exp with
    | some .real | some (.vec _) | some (.mat _ _) => return (← `(NumLean.KernelLang.Expr.litNat $n), .real)
    -- an unsigned literal where an unsigned is expected
    | some (.uint true) => return (← `(NumLean.KernelLang.Expr.ulit Bool.true $n), .uint true)
    | some (.uint false) => return (← `(NumLean.KernelLang.Expr.ulit Bool.false $n), .uint false)
    -- `0` where an integer vector is expected: the zero vector
    | some (.ivec d) =>
      unless n.getNat == 0 do Macro.throwErrorAt n "only 0 is an integer vector; write ivec(a, b, …)"
      return (← `((NumLean.KernelLang.Expr.izero : NumLean.KernelLang.Expr _ _ (NumLean.KernelLang.Ty.ivec $d))), .ivec d)
    | _ => return (← `(NumLean.KernelLang.Expr.litInt $n), .int)
  | `(kexpr| $x:scientific) => do
    let some (m, s, e) := x.raw.isScientificLit? | Macro.throwErrorAt x "ill-formed decimal literal"
    let sT : Term ← if s then `(Bool.true) else `(Bool.false)
    return (← `(NumLean.KernelLang.Expr.litSci $(quote m) $sT $(quote e)), .real)
  | `(kexpr| ↑($t)) => return (← `(NumLean.KernelLang.Expr.litInt ($t : Int)), .int)
  | `(kexpr| -$a) => do
    let (a', τ) ← elabExpr sc a exp
    match τ with
    | .real => return (← `(NumLean.KernelLang.Expr.runa NumLean.KernelLang.RUn.neg $a'), .real)
    | .vec n => return (← `(NumLean.KernelLang.Expr.vuna NumLean.KernelLang.RUn.neg $a'), .vec n)
    | .mat m n => return (← `(NumLean.KernelLang.Expr.vuna NumLean.KernelLang.RUn.neg $a'), .mat m n)
    | .int => return (← `(NumLean.KernelLang.Expr.ineg $a'), .int)
    | .bool | .uint _ | .ivec _ => Macro.throwErrorAt a "'-' needs a real, an int or a vector"
  | `(kexpr| $a ^ $k) => do
    let k' ← staticExp sc k
    let (a', τ) ← elabExpr sc a (match exp with | some (.vec _) | some (.mat _ _) => exp | _ => some .real)
    match τ with
    | .real => return (← `(NumLean.KernelLang.Expr.runa (NumLean.KernelLang.RUn.npow $k') $a'), .real)
    | .vec _ | .mat _ _ => return (← `(NumLean.KernelLang.Expr.vuna (NumLean.KernelLang.RUn.npow $k') $a'), τ)
    | τ => Macro.throwErrorAt a s!"'^' needs a real, a vector or a matrix, this has type {tyName τ}"
  | `(kexpr| !$a) => do
    let a' ← elabChecked sc a .bool
    return (← `(NumLean.KernelLang.Expr.not $a'), .bool)
  | `(kexpr| $a + $b) => arith sc a b exp (some (← `(NumLean.KernelLang.IBin.add))) (← `(NumLean.KernelLang.RBin.add)) "+"
  | `(kexpr| $a - $b) => arith sc a b exp (some (← `(NumLean.KernelLang.IBin.sub))) (← `(NumLean.KernelLang.RBin.sub)) "-"
  | `(kexpr| $a * $b) => arith sc a b exp (some (← `(NumLean.KernelLang.IBin.mul))) (← `(NumLean.KernelLang.RBin.mul)) "*"
  | `(kexpr| $a / $b) => arith sc a b exp (some (← `(NumLean.KernelLang.IBin.div))) (← `(NumLean.KernelLang.RBin.div)) "/"
  | `(kexpr| $a <<< $b) => ubinop sc a b exp `NumLean.KernelLang.Lib.ushl "<<<"
  | `(kexpr| $a >>> $b) => ubinop sc a b exp `NumLean.KernelLang.Lib.ushr ">>>"
  | `(kexpr| $a &&& $b) => ubinop sc a b exp `NumLean.KernelLang.Lib.uand "&&&"
  | `(kexpr| $a ||| $b) => ubinop sc a b exp `NumLean.KernelLang.Lib.uor "|||"
  | `(kexpr| $a ^^^ $b) => ubinop sc a b exp `NumLean.KernelLang.Lib.uxor "^^^"
  | `(kexpr| $a % $b) => do
    let ((a', τ), (b', _)) ← elabPair sc a b (match exp with | some .int | some (.uint _) => exp | _ => none)
    if let .uint _ := τ then return (← ucall `NumLean.KernelLang.Lib.umod a' b' τ, τ)
    unless τ.same .int do mismatch a τ .int
    return (← `(NumLean.KernelLang.Expr.ibin NumLean.KernelLang.IBin.mod $a' $b'), .int)
  | `(kexpr| $a < $b) => do compare sc a b (← `(NumLean.KernelLang.Cmp.lt)) `NumLean.KernelLang.Lib.ult
  | `(kexpr| $a <= $b) => do compare sc a b (← `(NumLean.KernelLang.Cmp.le)) `NumLean.KernelLang.Lib.ule
  | `(kexpr| $a ≤ $b) => do compare sc a b (← `(NumLean.KernelLang.Cmp.le)) `NumLean.KernelLang.Lib.ule
  | `(kexpr| $a > $b) => do compare sc b a (← `(NumLean.KernelLang.Cmp.lt)) `NumLean.KernelLang.Lib.ult
  | `(kexpr| $a >= $b) => do compare sc b a (← `(NumLean.KernelLang.Cmp.le)) `NumLean.KernelLang.Lib.ule
  | `(kexpr| $a ≥ $b) => do compare sc b a (← `(NumLean.KernelLang.Cmp.le)) `NumLean.KernelLang.Lib.ule
  | `(kexpr| $a == $b) => do compare sc a b (← `(NumLean.KernelLang.Cmp.eq)) `NumLean.KernelLang.Lib.ueq
  | `(kexpr| $a != $b) => do compare sc a b (← `(NumLean.KernelLang.Cmp.ne)) `NumLean.KernelLang.Lib.une
  | `(kexpr| $a ≠ $b) => do compare sc a b (← `(NumLean.KernelLang.Cmp.ne)) `NumLean.KernelLang.Lib.une
  | `(kexpr| $a && $b) => do
    return (← `(NumLean.KernelLang.Expr.and $(← elabChecked sc a .bool) $(← elabChecked sc b .bool)), .bool)
  | `(kexpr| $a || $b) => do
    return (← `(NumLean.KernelLang.Expr.or $(← elabChecked sc a .bool) $(← elabChecked sc b .bool)), .bool)
  | `(kexpr| $a[$idx,*]) => do
    let idx := idx.getElems
    -- `x[i]` and `x[i, j, …]` on a buffer name are loads
    if let `(kexpr| $x:ident) := a then
      if (findLocal sc x.getId).isNone && (findParam sc x.getId).isNone then
        if let some (b, τ) := findBuf sc x.getId then
          if let some id := sc.bufIds[b]? then useBinder x id
          let rank := sc.bufRanks.getD b 1
          unless idx.size == 1 || idx.size == rank do
            Macro.throwErrorAt a s!"'{x.getId}' has {rank} axes: it takes {rank} indices, or one (the row-major position)"
          -- `x[i, j]` at the indices of the work item (not shadowed): on the axes of the launch
          let atAxes := idx.size == 2 && sc.axes.size == 2 &&
            (idx.zip sc.axes).all fun (i, (n, p)) => match i with
              | `(kexpr| $y:ident) => y.getId == n && (findStaged sc n).isNone &&
                  (findLocal sc n).any fun (l, _, _) => sc.locals.size - 1 - l == p
              | _ => false
          if atAxes then
            for (i, (_, p)) in idx.zip sc.axes do useBinder i (sc.localIds[p]!)
            return (← `(NumLean.KernelLang.Expr.loadN $(← bufVar sc b)
              [NumLean.KernelLang.Expr.gaxis 2 0, NumLean.KernelLang.Expr.gaxis 2 1]), τ)
          let is ← idx.mapM fun i => elabChecked sc i .int
          return (← `(NumLean.KernelLang.Expr.loadN $(← bufVar sc b) [$is,*]), τ)
    -- `i[k]` for a group of axes `i[d] < e` and a `k` known when the kernel is built: the index of the launch itself
    if let `(kexpr| $x:ident) := a then
      if let (some g, #[i]) := (findAxisGroup sc x.getId, idx) then
        let k? : Option Term ← match i with
          | `(kexpr| $n:num) => pure (some ⟨n⟩)
          | _ => (stagedVar? sc i).mapM fun v => `(($v : Fin _).val)
        if let some k := k? then
          useBinder x g.id
          return (← `(($(g.component) $k : NumLean.KernelLang.Expr _ _ NumLean.KernelLang.Ty.int)), .int)
    let (a', τ) ← elabExpr sc a none
    -- an index that is the variable of a staged loop or sum is known when the kernel is built: no bounds test
    let stagedIdx := stagedVar? sc
    match τ, idx with
    -- a component of an integer vector: the index is known when the kernel is built, or computed
    | .ivec _, #[i] =>
      if let some a := stagedIdx i then
        return (← `(((NumLean.KernelLang.Lib.igetAt ($a : Fin _).val).call ($a', PUnit.unit) :
          NumLean.KernelLang.Expr _ _ NumLean.KernelLang.Ty.int)), .int)
      if let `(kexpr| $n:num) := i then
        return (← `(((NumLean.KernelLang.Lib.igetAt $n).call ($a', PUnit.unit) : NumLean.KernelLang.Expr _ _ NumLean.KernelLang.Ty.int)), .int)
      return (← `((NumLean.KernelLang.Lib.iget.call ($a', $(← elabChecked sc i .int), PUnit.unit) :
        NumLean.KernelLang.Expr _ _ NumLean.KernelLang.Ty.int)), .int)
    | .vec _, #[i] =>
      if let some a := stagedIdx i then
        return (← `(NumLean.KernelLang.Expr.vecGet $a' ($a : Fin _).val), .real)
      return (← `(NumLean.KernelLang.Expr.comp $a' $(← elabChecked sc i .int)), .real)
    | .mat m n, #[i, j] =>
      if let (some a, some b) := (stagedIdx i, stagedIdx j) then
        return (← `(NumLean.KernelLang.Expr.matGet (m := $m) (n := $n) $a' ($a : Fin _).val ($b : Fin _).val), .real)
      return (← `(NumLean.KernelLang.Expr.matEntry (m := $m) (n := $n) $a' $(← elabChecked sc i .int) $(← elabChecked sc j .int)), .real)
    -- a row of a matrix
    | .mat m n, #[i] =>
      return (← `(NumLean.KernelLang.Expr.matRow (m := $m) (n := $n) $a' $(← elabChecked sc i .int)), .vec n)
    | .vec _, _ => Macro.throwErrorAt a "a vector has one index"
    | .mat _ _, _ => Macro.throwErrorAt a "a matrix has one index (a row) or two (an entry)"
    | τ, _ => Macro.throwErrorAt a s!"this has type {tyName τ}: only a buffer, a vector or a matrix is indexed"
  | `(kexpr| sum% $a:ident in [$z:num : $d], $body) => do
    unless z.getNat == 0 do Macro.throwErrorAt z "a staged sum starts at 0: sum% i in [0:d], e"
    let id ← newBinder a a.getId .int
    let body' ← elabChecked { sc with staged := sc.staged.push (a.getId, a, id) } body .real
    return (← `(NumLean.KernelLang.Expr.sumFin $d fun ($a : Fin $d) => $body'), .real)
  -- a vector or a matrix given by a formula for its components, built for the sizes of the call
  | `(kexpr| vec% $a:ident in [$z:num : $d] => $body) => do
    unless z.getNat == 0 do Macro.throwErrorAt z "the index starts at 0: vec% i in [0:n] => e"
    let id ← newBinder a a.getId .int
    let body' ← elabChecked { sc with staged := sc.staged.push (a.getId, a, id) } body .real
    return (← `(NumLean.KernelLang.Expr.ofFn1 (n := $d) fun ($a : Fin $d) => $body'), .vec d)
  | `(kexpr| mat% $a:ident in [$z:num : $dm], $b:ident in [$z2:num : $dn] => $body) => do
    unless z.getNat == 0 && z2.getNat == 0 do
      Macro.throwErrorAt z "the indices start at 0: mat% i in [0:m], j in [0:n] => e"
    let ida ← newBinder a a.getId .int
    let idb ← newBinder b b.getId .int
    let body' ← elabChecked
      { sc with staged := (sc.staged.push (a.getId, a, ida)).push (b.getId, b, idb) } body .real
    return (← `(NumLean.KernelLang.Expr.ofFn2 (m := $dm) (n := $dn) fun ($a : Fin $dm) ($b : Fin $dn) => $body'),
      .mat dm dn)
  | `(kexpr| [$rows,*]) => do
    let rows := rows.getElems
    let mut comps : Array Term := #[]
    let mut ncol : Option Nat := none
    for r in rows do
      match r with
      | `(krow| [$es,*]) =>
        let es := es.getElems
        if let some c := ncol then
          unless es.size == c do Macro.throwErrorAt r s!"this row has {es.size} entries, the first one has {c}"
        ncol := some es.size
        for e in es do comps := comps.push (← elabChecked sc e .real)
      | _ => Macro.throwUnsupported
    let (nr, nc) : Term × Term := (quote rows.size, quote (ncol.getD 0))
    -- `Expr.ofFn2` of the rows: at `Fin m → Fin n`, the type of `![…]`, so that the term is type-correct at
    -- instance transparency (`simp` and `rw` match it); `Expr.vofFn` takes `Fin h(m, n).numel`
    let ncNat := ncol.getD 0
    let mut rowTs : Array Term := #[]
    for k in [0:rows.size] do
      let es := comps.extract (k * ncNat) ((k + 1) * ncNat)
      rowTs := rowTs.push (← `(![$es,*]))
    return (← `((NumLean.KernelLang.Expr.ofFn2 (m := $nr) (n := $nc) ![$rowTs,*] :
      NumLean.KernelLang.Expr _ _ (NumLean.KernelLang.Ty.mat $nr $nc))), .mat nr nc)
  | `(kexpr| $f:ident($args,*)) => do
    let args := args.getElems
    let arity (k : Nat) : KM Unit :=
      unless args.size == k do
        Macro.throwErrorAt f s!"'{f.getId}' takes {k} argument(s), but {args.size} are given"
    -- a real function, applied to every component of a vector
    let unary (op : KM Term) : KM (Term × MTy) := do
      arity 1
      let (a', τ) ← elabExpr sc args[0]! (some .real)
      match τ with
      | .real => useOverload f ""; return (← `(NumLean.KernelLang.Expr.runa $(← op) $a'), .real)
      | .vec n => useOverload f "Vec"; return (← `(NumLean.KernelLang.Expr.vuna $(← op) $a'), .vec n)
      | .mat m n => useOverload f "Vec"; return (← `(NumLean.KernelLang.Expr.vuna $(← op) $a'), .mat m n)
      | τ => mismatch args[0]! τ .real
    -- `min`/`max`: on reals, integers, or componentwise
    let minmax (iop rop : KM Term) (name : String) : KM (Term × MTy) := do
      arity 2
      let (t, τ) ← arith sc args[0]! args[1]! exp (some (← iop)) (← rop) name
      match τ with
      | .int => useOverload f "Int"
      | .vec _ | .mat _ _ => useOverload f "Vec"
      | _ => useOverload f ""
      return (t, τ)
    -- a built-in function: its documentation is shown on hover
    if let .str .anonymous fn := f.getId then
      if builtinNames.contains fn && !overloadedNames.contains fn then
        -- `dot` is NumLean's; `len`, `real`, `select` and `vec` are defined in `Builtin`
        if fn == "dot" then useBuiltin f `NumLean.SmallTensor.dot
        else if ["len", "real", "select", "vec"].contains fn then useBuiltin f ((`NumLean.KernelLang.Builtin).str fn)
        else if fn == "prodPow" then useBuiltin f `NumLean.KernelLang.prodPow
    match f.getId with
    | `sqrt => unary `(NumLean.KernelLang.RUn.sqrt)
    | `exp => unary `(NumLean.KernelLang.RUn.exp)
    | `log => unary `(NumLean.KernelLang.RUn.log)
    | `sin => unary `(NumLean.KernelLang.RUn.sin)
    | `cos => unary `(NumLean.KernelLang.RUn.cos)
    | `abs => unary `(NumLean.KernelLang.RUn.abs)
    | `min => minmax `(NumLean.KernelLang.IBin.min) `(NumLean.KernelLang.RBin.min) "min"
    | `max => minmax `(NumLean.KernelLang.IBin.max) `(NumLean.KernelLang.RBin.max) "max"
    | `real => do
      arity 1
      return (← `(NumLean.KernelLang.Expr.toReal $(← elabChecked sc args[0]! .int)), .real)
    | `len => do
      arity 1
      let `(kexpr| $x:ident) := args[0]! | Macro.throwErrorAt args[0]! "len takes the name of an input buffer"
      let some (b, _) := findBuf sc x.getId | Macro.throwErrorAt x s!"'{x.getId}' is not an input buffer"
      if let some id := sc.bufIds[b]? then useBinder x id
      return (← `(NumLean.KernelLang.Expr.len $(← bufVar sc b)), .int)
    | `select => do
      arity 3
      let c ← elabChecked sc args[0]! .bool
      let ((a, τ), (b, _)) ← elabPair sc args[1]! args[2]! exp
      return (← `(NumLean.KernelLang.Expr.select $c $a $b), τ)
    | `dot => do
      arity 2
      let (a, τ) ← elabExpr sc args[0]! none
      unless τ.isVec do Macro.throwErrorAt args[0]! s!"dot needs vectors, this has type {tyName τ}"
      let b ← elabChecked sc args[1]! τ
      return (← `(NumLean.KernelLang.Expr.dot $a $b), .real)
    | `ivec => do
      -- the integer vector with the given components: the zero vector with each component set
      let nv : Term := quote args.size
      let mut acc : Term ← `((NumLean.KernelLang.Expr.izero : NumLean.KernelLang.Expr _ _ (NumLean.KernelLang.Ty.ivec $nv)))
      for (a, k) in args.zipIdx do
        let a' ← elabChecked sc a .int
        acc ← `((NumLean.KernelLang.Lib.isetAt $(quote k)).call ($acc, $a', PUnit.unit))
      return (acc, .ivec nv)
    | `extent => do
      -- `extent(x, a)`: the extent of axis `a` of the buffer `x`; `a` is a numeral or the variable of a staged loop
      arity 2
      let `(kexpr| $x:ident) := args[0]! | Macro.throwErrorAt args[0]! "extent takes the name of an input buffer"
      let some (b, _) := findBuf sc x.getId | Macro.throwErrorAt x s!"'{x.getId}' is not an input buffer"
      if let some id := sc.bufIds[b]? then useBinder x id
      return (← `(NumLean.KernelLang.Expr.dim $(← bufVar sc b) $(← staticNat sc args[1]!)), .int)
    | `vload => do
      -- `vload(x, n, i)`: the vector of the `n` elements `x[n i], …, x[n i + n - 1]` of a buffer of reals
      arity 3
      let `(kexpr| $x:ident) := args[0]! | Macro.throwErrorAt args[0]! "vload takes the name of a buffer of reals"
      let some (b, τ) := findBuf sc x.getId | Macro.throwErrorAt x s!"'{x.getId}' is not a buffer"
      unless τ matches .real do Macro.throwErrorAt x s!"vload: the elements of '{x.getId}' are not reals"
      if let some id := sc.bufIds[b]? then useBinder x id
      -- the width: a numeral, the variable of a staged loop, or a Lean number `↑(n)`
      let nv : Term ← match args[1]! with
        | `(kexpr| ↑($t)) => `(($t : Nat))
        | w => staticNat sc w
      let i ← elabChecked sc args[2]! .int
      return (← `(NumLean.KernelLang.Expr.loadv $(← bufVar sc b) $nv $i), .vec nv)
    | `prodPow => do
      -- `prodPow(x, k)`: `k` products from `1`; `k` known when the kernel is built
      arity 2
      let k' ← staticExp sc args[1]!
      return (← `(NumLean.KernelLang.Expr.prodPow $k' $(← elabChecked sc args[0]! .real)), .real)
    | `oextent => do
      -- `oextent(a)`: the extent of axis `a` of the launch
      arity 1
      return (← `(NumLean.KernelLang.Expr.odim $(← staticNat sc args[0]!)), .int)
    | `vec => do
      let comps ← args.mapM fun a => elabChecked sc a .real
      let nv : Term := quote args.size
      -- `Expr.ofFn1` at `Fin n`, the type of `![…]`: type-correct at instance transparency (`Expr.vofFn` takes
      -- `Fin h(n).numel`, which is `n` only by unfolding `numel`)
      return (← `((NumLean.KernelLang.Expr.ofFn1 (n := $nv) ![$comps,*] :
        NumLean.KernelLang.Expr _ _ (NumLean.KernelLang.Ty.vec $nv))), .vec nv)
    -- not a built-in: a primitive in scope (a Lean value `f : Prim args ret`), an expression of the IR. A call of
    -- a kernel function (`KFun`) never reaches this point: `anfSeq` made it a statement.
    | n => do
      let some (_, isPrim, τ, callee) := (← get).fns.find? (·.1 == n)
        | Macro.throwErrorAt f s!"unknown function '{n}' (neither a built-in, nor a 'KFun' or a 'Prim' in scope)"
      unless isPrim do
        Macro.throwErrorAt f s!"the kernel function '{n}' is called where no statement can compute it before: \
          bind its result with 'let' before"
      if let some (_, decl) := (← get).fnDecls.find? (·.1 == n) then useBuiltin f decl
      let as ← args.mapM fun a => do
        let (t, _) ← elabExpr sc a none
        pure t
      let mut tuple : Term ← `(PUnit.unit)
      for a in as.reverse do
        tuple ← `(($a, $tuple))
      return (← `((($callee).call $tuple : NumLean.KernelLang.Expr _ _ $(← tyTerm τ))), τ)
  | _ => Macro.throwErrorAt stx "unsupported expression"

/-- `elabExpr` at the type `τ`; a real where a vector is expected is broadcast. -/
partial def elabChecked (sc : Scope) (stx : TSyntax `kexpr) (τ : MTy) : KM Term := do
  let (t, σ) ← elabExpr sc stx (some τ)
  if σ.same τ then return t
  match τ, σ with
  | .vec _, .real => `(NumLean.KernelLang.Expr.vconst $t)
  | .mat _ _, .real => `(NumLean.KernelLang.Expr.vconst $t)
  | _, _ => mismatch stx σ τ

/-- Two operands of one type: a numeral takes the type of the other operand, and a real next to a vector is
broadcast. -/
partial def elabPair (sc : Scope) (a b : TSyntax `kexpr) (exp : Option MTy) : KM ((Term × MTy) × (Term × MTy)) := do
  let swap := isNumeral a && !isNumeral b
  let (x, y) := if swap then (b, a) else (a, b)
  let (x', τx) ← elabExpr sc x exp
  let (y', τy) ← elabExpr sc y (some τx)
  let (x', y', τ) ← match τx, τy with
    | .vec n, .real => pure (x', ← `(NumLean.KernelLang.Expr.vconst $y'), MTy.vec n)
    | .real, .vec n => pure (← `(NumLean.KernelLang.Expr.vconst $x'), y', MTy.vec n)
    | .mat m n, .real => pure (x', ← `(NumLean.KernelLang.Expr.vconst $y'), MTy.mat m n)
    | .real, .mat m n => pure (← `(NumLean.KernelLang.Expr.vconst $x'), y', MTy.mat m n)
    | τx, τy => if τx.same τy then pure (x', y', τx) else mismatch y τy τx
  return if swap then ((y', τ), (x', τ)) else ((x', τ), (y', τ))

/-- A bit operation: both operands unsigned of one width. -/
partial def ubinop (sc : Scope) (a b : TSyntax `kexpr) (exp : Option MTy) (prim : Name) (name : String) :
    KM (Term × MTy) := do
  let ((a', τ), (b', _)) ← elabPair sc a b (match exp with | some (.uint _) => exp | _ => none)
  let .uint _ := τ | Macro.throwErrorAt a s!"'{name}' needs unsigned integers (u32 or u64), this has type {tyName τ}"
  return (← ucall prim a' b' τ, τ)

/-- The IR term of a binary arithmetic operation, by the type of its operands: reals, vectors and matrices by
`rop`, ints by `iop`, unsigned integers and vectors of integers by a primitive of the library. -/
partial def arith (sc : Scope) (a b : TSyntax `kexpr) (exp : Option MTy) (iop : Option Term) (rop : Term)
    (name : String) : KM (Term × MTy) := do
  let exp := match exp with
    | some .bool => none
    | e => e
  let ((a', τ), (b', _)) ← elabPair sc a b exp
  match τ, iop with
  | .real, _ => return (← `(NumLean.KernelLang.Expr.rbin $rop $a' $b'), .real)
  | .vec n, _ => return (← `(NumLean.KernelLang.Expr.vbin $rop $a' $b'), .vec n)
  -- componentwise, also `*` and `/` (the matrix product is `matmul`)
  | .mat m n, _ => return (← `(NumLean.KernelLang.Expr.vbin $rop $a' $b'), .mat m n)
  | .int, some iop => return (← `(NumLean.KernelLang.Expr.ibin $iop $a' $b'), .int)
  | .int, none => Macro.throwErrorAt a s!"'{name}' on int is not supported; convert with real(…)"
  | .ivec _, _ =>
    let prim ← match name with
      | "+" => pure `NumLean.KernelLang.Lib.iadd
      | "-" => pure `NumLean.KernelLang.Lib.isub
      | "*" => pure `NumLean.KernelLang.Lib.imul
      | _ => Macro.throwErrorAt a s!"'{name}' on integer vectors is not supported"
    return (← ucall prim a' b' τ, τ)
  | .uint _, _ =>
    let prim ← match name with
      | "+" => pure `NumLean.KernelLang.Lib.uadd
      | "-" => pure `NumLean.KernelLang.Lib.usub
      | "*" => pure `NumLean.KernelLang.Lib.umul
      | "/" => pure `NumLean.KernelLang.Lib.udiv
      | _ => Macro.throwErrorAt a s!"'{name}' on unsigned integers is not supported"
    return (← ucall prim a' b' τ, τ)
  | .bool, _ => Macro.throwErrorAt a s!"'{name}' needs reals, ints or vectors"

/-- The IR term of a comparison of two reals, two ints or two unsigned integers (the primitive `uprim`). -/
partial def compare (sc : Scope) (a b : TSyntax `kexpr) (op : Term) (uprim : Name) : KM (Term × MTy) := do
  let ((a', τ), (b', _)) ← elabPair sc a b none
  match τ with
  | .uint _ => return (← ucall uprim a' b' .bool, .bool)
  | .ivec _ => Macro.throwErrorAt a "comparison of integer vectors is not supported; compare components"
  | .real => return (← `(NumLean.KernelLang.Expr.rcmp $op $a' $b'), .bool)
  | .int => return (← `(NumLean.KernelLang.Expr.icmp $op $a' $b'), .bool)
  | .bool => Macro.throwErrorAt a "comparison of bools is not supported; use && || !"
  | .vec _ => Macro.throwErrorAt a "comparison of vectors is not supported; compare components"
  | .mat _ _ => Macro.throwErrorAt a "comparison of matrices is not supported; compare entries"

end

/-- The statements of a statement list. -/
def seqItems (s : TSyntax ``kseq) : Array (TSyntax `kstmt) :=
  match s with
  | `(kseq| $[$ss]*) => ss
  | _ => #[]

/-- The call `kcall% r := f(a, b)` of a kernel function: the scope with the new local `r`, and the statement that
writes the result into it (`r` is the innermost local there; the arguments are locals). -/
def elabCall (sc : Scope) (r f : Ident) (as : Array Ident) : KM (Scope × Term) := do
  let some (_, _, τ, callee) := (← get).fns.find? (·.1 == f.getId)
    | Macro.throwErrorAt f s!"unknown kernel function '{f.getId}'"
  if let some (_, decl) := (← get).fnDecls.find? (·.1 == f.getId) then useBuiltin f decl
  let id ← newBinder r r.getId τ
  let sc' := { sc with locals := sc.locals.push (r.getId, τ, false), localIds := sc.localIds.push id }
  let mut tuple : Term ← `(())
  for a in as.reverse do
    let some (i, _, _) := findLocal sc' a.getId | Macro.throwErrorAt a s!"'{a.getId}' is not a local"
    tuple ← `(($(← varTerm i), $tuple))
  return (sc', ← `(($callee).impl $tuple NumLean.KernelLang.Var.here))

/-- The call `kproc% (r₁, …) := f[u, …](a, …)` of a kernel procedure: the scope with the new locals `r₁, …` (the
last one innermost), and the statement that writes the results into them (the buffers are buffers of the scope,
the arguments are locals). -/
def elabProcCall (sc : Scope) (rs : Array Ident) (f : Ident) (bs as : Array Ident) : KM (Scope × Term) := do
  let some (_, nb, rets, callee) := (← get).procs.find? (·.1 == f.getId)
    | Macro.throwErrorAt f s!"unknown kernel procedure '{f.getId}'"
  unless bs.size == nb do
    Macro.throwErrorAt f s!"'{f.getId}' takes {nb} buffer argument(s) first, but {bs.size} are given"
  unless rs.size == rets.size do
    Macro.throwErrorAt f s!"'{f.getId}' has {rets.size} result(s), but {rs.size} name(s) are bound"
  if let some (_, decl) := (← get).fnDecls.find? (·.1 == f.getId) then useBuiltin f decl
  let mut bl : Term ← `(NumLean.KernelLang.VarList.nil)
  for b in bs.reverse do
    let some (i, _) := findBuf sc b.getId
      | Macro.throwErrorAt b s!"'{b.getId}' is not an input buffer: the first {nb} argument(s) of '{f.getId}' are buffers"
    if let some id := sc.bufIds[i]? then useBinder b id
    bl ← `(NumLean.KernelLang.VarList.cons $(← bufVar sc i) $bl)
  -- the list is over the buffers of the signature, `S.bufs`, as written (not the list it reduces to): `kernel_body`
  -- then writes `k.sig` there, the term the lemmas of `VarList` meet in a proof about `k`
  bl ← `(($bl : NumLean.KernelLang.VarList (NumLean.KernelLang.Sig.bufs _) _))
  let mut sc' := sc
  for (r, τ) in rs.zip rets do
    let id ← newBinder r r.getId τ
    sc' := { sc' with locals := sc'.locals.push (r.getId, τ, false), localIds := sc'.localIds.push id }
  let mut xl : Term ← `(NumLean.KernelLang.VarList.nil)
  for a in as.reverse do
    let some (i, _, _) := findLocal sc' a.getId | Macro.throwErrorAt a s!"'{a.getId}' is not a local"
    xl ← `(NumLean.KernelLang.VarList.cons $(← varTerm i) $xl)
  let mut dl : Term ← `(NumLean.KernelLang.VarList.nil)
  for j in [0:rs.size] do
    dl ← `(NumLean.KernelLang.VarList.cons $(← varTerm j) $dl)
  return (sc', ← `(($callee).impl $bl $xl $dl))

/-- `k` declarations `let mut _ := 0` around `t`, of statements (`Stmt.letMut`) or of a body (`Body.letMut`). -/
def declareN (k : Nat) (t : Term) (isBody : Bool := false) : MacroM Term := do
  let mut out := t
  for _ in [0:k] do
    out ← if isBody then `(NumLean.KernelLang.Body.letMut (NumLean.KernelLang.Expr.zeroOf _) $out)
      else `(NumLean.KernelLang.Stmt.letMut (NumLean.KernelLang.Expr.zeroOf _) $out)
  return out

/-- The declared variable of `let (mut)? x (: ty)? := e`: the new scope and the IR of `e`. -/
def elabLet (sc : Scope) (x : Ident) (ty? : Option (TSyntax `kty)) (e : TSyntax `kexpr) (isMut : Bool := true) :
    KM (Scope × Term) := do
  let (e', τ) ← match ty? with
    | some ty => do
      let τ ← parseTy ty
      -- the declared type is ascribed: a broadcast `0` alone does not fix the dimensions of a vector
      let e' ← elabChecked sc e τ
      pure (← `(($e' : NumLean.KernelLang.Expr _ _ $(← tyTerm τ))), τ)
    | none => elabExpr sc e none
  let id ← newBinder x x.getId τ
  return ({ sc with locals := sc.locals.push (x.getId, τ, isMut), localIds := sc.localIds.push id }, e')

mutual

/-- One statement that is not a declaration. -/
partial def elabStmt (sc : Scope) (stx : TSyntax `kstmt) : KM Term :=
  withRef stx do
  -- `ir%(t)(e₁, …)`: the Lean term `t` at the IR of the arguments (its parts: `ir% ( t ) ( args )`)
  if stx.raw.isOfKind ``kstmtIr then
    let t : Term := ⟨stx.raw[2]⟩
    let mut as : Array Term := #[]
    for a in stx.raw[5].getSepArgs do
      as := as.push (← elabExpr sc ⟨a⟩ none).1
    return ← `((($t) $as* : NumLean.KernelLang.Stmt _ _))
  let mutableLocal (x : Ident) : KM (Nat × MTy) := do
    let n := x.getId
    if (findStaged sc n).isSome then
      Macro.throwErrorAt x s!"'{n}' is the variable of a staged loop and cannot be assigned"
    let some (i, τ, isMut) := findLocal sc n
      | Macro.throwErrorAt x (if (findParam sc n).isSome then s!"'{n}' is a parameter and cannot be assigned"
          else if (findAxisGroup sc n).isSome then s!"'{n}' is a group of axes of the launch and cannot be assigned"
          else if sc.launch.any (·.1 == n) then s!"'{n}' is fixed by the launch and cannot be assigned"
          else s!"unknown variable '{n}'")
    unless isMut do Macro.throwErrorAt x s!"'{n}' is not mutable (a 'let' or a loop variable) and cannot be assigned"
    useBinder x (sc.localIds[sc.localIds.size - 1 - i]!)
    return (i, τ)
  match stx with
  | `(kstmt| $x:ident := $e) => do
    let (i, τ) ← mutableLocal x
    `(NumLean.KernelLang.Stmt.assign $(← varTerm i) $(← elabChecked sc e τ))
  | `(kstmt| $x:ident[$k] := $e) => do
    -- a store to a writable buffer (a name that is not a local)
    if (findLocal sc x.getId).isNone then
      if let some j := sc.outs.findIdx? (·.1 == x.getId) then
        let τ := sc.outs[j]!.2
        if let some id := sc.outIds[j]? then useBinder x id
        return ← `(NumLean.KernelLang.Stmt.store $(← varTerm j) $(← elabChecked sc k .int) $(← elabChecked sc e τ))
    let (i, τ) ← mutableLocal x
    -- a component of an integer vector: the vector with that component replaced is assigned
    if let .ivec _ := τ then
      let xv ← `(NumLean.KernelLang.Expr.var $(← varTerm i))
      let e' ← elabChecked sc e .int
      let rhs : Term ← match stagedVar? sc k with
        | some a => `((NumLean.KernelLang.Lib.isetAt ($a : Fin _).val).call ($xv, $e', PUnit.unit))
        | none =>
          match k with
          | `(kexpr| $n:num) => `((NumLean.KernelLang.Lib.isetAt $n).call ($xv, $e', PUnit.unit))
          | _ => `(NumLean.KernelLang.Lib.iset.call ($xv, $(← elabChecked sc k .int), $e', PUnit.unit))
      return ← `(NumLean.KernelLang.Stmt.assign $(← varTerm i) $rhs)
    unless τ.isVec do Macro.throwErrorAt x s!"'{x.getId}' has type {tyName τ}: only a vector has components"
    `(NumLean.KernelLang.Stmt.setComp $(← varTerm i) $(← elabChecked sc k .int) $(← elabChecked sc e .real))
  | `(kstmt| $x:ident[$r, $c] := $e) => do
    let (i, τ) ← mutableLocal x
    let .mat m n := τ | Macro.throwErrorAt x s!"'{x.getId}' has type {tyName τ}: only a matrix has entries [i, j]"
    let r' ← elabChecked sc r .int
    let c' ← elabChecked sc c .int
    -- nothing is written when the row or the column is out of bounds
    `(NumLean.KernelLang.Stmt.ite
        (NumLean.KernelLang.Expr.and
          (NumLean.KernelLang.Expr.and (NumLean.KernelLang.Expr.icmp NumLean.KernelLang.Cmp.le (NumLean.KernelLang.Expr.litInt 0) $r')
            (NumLean.KernelLang.Expr.icmp NumLean.KernelLang.Cmp.lt $r' (NumLean.KernelLang.Expr.litInt ($m : Nat))))
          (NumLean.KernelLang.Expr.and (NumLean.KernelLang.Expr.icmp NumLean.KernelLang.Cmp.le (NumLean.KernelLang.Expr.litInt 0) $c')
            (NumLean.KernelLang.Expr.icmp NumLean.KernelLang.Cmp.lt $c' (NumLean.KernelLang.Expr.litInt ($n : Nat)))))
        (NumLean.KernelLang.Stmt.setComp $(← varTerm i)
          (NumLean.KernelLang.Expr.ibin NumLean.KernelLang.IBin.add
            (NumLean.KernelLang.Expr.ibin NumLean.KernelLang.IBin.mul $r' (NumLean.KernelLang.Expr.litInt ($n : Nat))) $c')
          $(← elabChecked sc e .real))
        NumLean.KernelLang.Stmt.skip)
  | `(kstmt| for $i:ident in [$lo : $hi] do $body) => do
    let lo' ← elabChecked sc lo .int
    let hi' ← elabChecked sc hi .int
    let id ← newBinder i i.getId .int
    let body' ← elabStmts { sc with locals := sc.locals.push (i.getId, .int, false), localIds := sc.localIds.push id }
      (seqItems body).toList
    `(NumLean.KernelLang.Stmt.forRange $lo' $hi' $body')
  | `(kstmt| for% $a:ident in [$z:num : $d] do $body) => do
    unless z.getNat == 0 do Macro.throwErrorAt z "a staged loop starts at 0: for% a in [0:d] do …"
    let id ← newBinder a a.getId .int
    let body' ← elabStmts { sc with staged := sc.staged.push (a.getId, a, id) } (seqItems body).toList
    `(NumLean.KernelLang.Stmt.seqOf (List.ofFn fun ($a : Fin $d) => $body'))
  | `(kstmt| for% $p:ident in group [$z:num : $n] do $body) => do
    unless z.getNat == 0 do Macro.throwErrorAt z "a loop shared by the group starts at 0: for% p in group [0:n] do …"
    let some L := sc.group
      | Macro.throwErrorAt p "a loop shared by the group is only available in a work-group program (kernel%)"
    let lid ← elabChecked sc (← `(kexpr| $(mkIdent `lid):ident)) .int
    let id ← newBinder p p.getId .int
    let body' ← elabStmts { sc with locals := sc.locals.push (p.getId, .int, false), localIds := sc.localIds.push id }
      (seqItems body).toList
    `(NumLean.KernelLang.Stmt.groupFor $lid $L $n $body')
  | `(kstmt| if $c then $t $[else $e?]?) => do
    let c' ← elabChecked sc c .bool
    let t' ← elabStmts sc (seqItems t).toList
    let e' ← match e? with
      | some e => elabStmts sc (seqItems e).toList
      | none => `(NumLean.KernelLang.Stmt.skip)
    `(NumLean.KernelLang.Stmt.ite $c' $t' $e')
  | `(kstmt| if% $c then $t $[else $e?]?) => do
    let t' ← elabStmts sc (seqItems t).toList
    let e' ← match e? with
      | some e => elabStmts sc (seqItems e).toList
      | none => `(NumLean.KernelLang.Stmt.skip)
    `((if $c then $t' else $e' : NumLean.KernelLang.Stmt _ _))
  | `(kstmt| return $_) => Macro.throwErrorAt stx "'return' must be the last statement of the kernel"
  | _ => Macro.throwErrorAt stx "unsupported statement"

/-- A statement list; a declaration scopes over the statements after it. -/
partial def elabStmts (sc : Scope) : List (TSyntax `kstmt) → KM Term
  | [] => `(NumLean.KernelLang.Stmt.skip)
  | s :: rest =>
    match s with
    | `(kstmt| kcall% $r:ident := $f:ident($as,*)) => do
      let (sc', call) ← elabCall sc r f as.getElems
      `(NumLean.KernelLang.Stmt.letMut (NumLean.KernelLang.Expr.zeroOf _) (NumLean.KernelLang.Stmt.seq $call $(← elabStmts sc' rest)))
    | `(kstmt| kproc% ($rs,*) := $f:ident[$bs,*]($as,*)) => do
      let (sc', call) ← elabProcCall sc rs.getElems f bs.getElems as.getElems
      declareN rs.getElems.size (← `(NumLean.KernelLang.Stmt.seq $call $(← elabStmts sc' rest)))
    | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e
      `(NumLean.KernelLang.Stmt.letMut $e' $(← elabStmts sc' rest))
    | `(kstmt| let $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e false
      `(NumLean.KernelLang.Stmt.letMut $e' $(← elabStmts sc' rest))
    | _ => do
      let s' ← elabStmt sc s
      if rest.isEmpty then return s'
      `(NumLean.KernelLang.Stmt.seq $s' $(← elabStmts sc rest))

end

/-- The statements of the kernel, ending in `return e` of the output type `out`. -/
partial def elabBody (sc : Scope) (out : MTy) (ref : Syntax) : List (TSyntax `kstmt) → KM Term
  | [] => Macro.throwErrorAt ref "the kernel must end with 'return e'"
  | s :: rest =>
    match s with
    | `(kstmt| kcall% $r:ident := $f:ident($as,*)) => do
      let (sc', call) ← elabCall sc r f as.getElems
      `(NumLean.KernelLang.Body.letMut (NumLean.KernelLang.Expr.zeroOf _) (NumLean.KernelLang.Body.seq $call $(← elabBody sc' out s rest)))
    | `(kstmt| kproc% ($rs,*) := $f:ident[$bs,*]($as,*)) => do
      let (sc', call) ← elabProcCall sc rs.getElems f bs.getElems as.getElems
      declareN rs.getElems.size (← `(NumLean.KernelLang.Body.seq $call $(← elabBody sc' out s rest))) true
    | `(kstmt| return $e) => do
      unless rest.isEmpty do Macro.throwErrorAt s "'return' must be the last statement of the kernel"
      `(NumLean.KernelLang.Body.ret $(← elabChecked sc e out))
    -- the last statement a staged conditional: each branch is a body, ending in `return`
    | `(kstmt| if% $c then $t $[else $e?]?) => do
      if rest.isEmpty then
        let some e := e? | Macro.throwErrorAt s "the kernel must end with 'return e': a last 'if%' needs an 'else'"
        let t' ← elabBody sc out s (seqItems t).toList
        let e' ← elabBody sc out s (seqItems e).toList
        `((if $c then $t' else $e' : NumLean.KernelLang.Body _ _ _))
      else `(NumLean.KernelLang.Body.seq $(← elabStmt sc s) $(← elabBody sc out s rest))
    | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e
      `(NumLean.KernelLang.Body.letMut $e' $(← elabBody sc' out s rest))
    | `(kstmt| let $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e false
      `(NumLean.KernelLang.Body.letMut $e' $(← elabBody sc' out s rest))
    | _ => do `(NumLean.KernelLang.Body.seq $(← elabStmt sc s) $(← elabBody sc out s rest))

/-! ### Calls of kernel functions become statements

`let y := g(f(a) + 1)` is rewritten, before anything is elaborated, into

```
let _kt0 := a
kcall% _kt1 := f(_kt0)
let _kt2 := _kt1 + 1
kcall% y' := g(_kt2)
let y := y'
```

so every argument is a local (computed once) and every call is a statement. Expressions have no effects and every
operation is total, so computing a call before the statement it occurs in is the same computation. -/

/-- A new name for a temporary, `_kt<n>`. -/
def freshTemp : KM Ident :=
  modifyGet fun s => (mkIdent (Name.mkSimple s!"_kt{s.fresh}"), { s with fresh := s.fresh + 1 })

/-- Whether the kernel notation of `stx` calls a kernel function (a `KFun`, not a primitive). -/
partial def callsKFun (stx : Syntax) : KM Bool := do
  let fns := (← get).fns
  let procs := (← get).procs
  let rec go (stx : Syntax) : Bool :=
    match stx with
    | .node _ _ args =>
      (match (⟨stx⟩ : TSyntax `kexpr) with
        | `(kexpr| $f:ident($_,*)) =>
          fns.any (fun (n, isPrim, _, _) => n == f.getId && !isPrim) || procs.any (·.1 == f.getId)
        | _ => false) || args.any go
    | _ => false
  return go stx

mutual

/-- The call `kproc% (r₁, …) := f[u, …](t, …)` of a kernel procedure with the arguments `as` (the first `nb` are
names of buffers, the others expressions, each computed into a temporary); the temporaries are added to the
state. -/
partial def procCall (rs : Array Ident) (f : Ident) (as : Array (TSyntax `kexpr)) (nb : Nat) :
    StateT (Array (TSyntax `kstmt)) KM (TSyntax `kstmt) := do
  unless nb ≤ as.size do
    Macro.throwErrorAt f s!"'{f.getId}' takes {nb} buffer argument(s) first, but {as.size} argument(s) are given"
  let mut bs : Array Ident := #[]
  for a in as.extract 0 nb do
    match a with
    | `(kexpr| $b:ident) => bs := bs.push b
    | _ => Macro.throwErrorAt a s!"the first {nb} argument(s) of '{f.getId}' are names of input buffers"
  let mut tmps : Array Ident := #[]
  for a in as.extract nb as.size do
    let a' : TSyntax `kexpr := ⟨← anfSyn a⟩
    let t ← liftM (m := KM) freshTemp
    modify (·.push (Unhygienic.run `(kstmt| let $t:ident := $a')))
    tmps := tmps.push t
  return Unhygienic.run `(kstmt| kproc% ($rs,*) := $f:ident[$bs,*]($tmps,*))

/-- The expression with its calls of kernel functions replaced by locals; the statements that compute them are
added to the state.

A staged expression whose body calls a kernel function is computed by statements: `vec% a in [0:d] => e` is
the vector `v` after `let mut v : real[d] := 0` and `for% a in [0:d] do v[a] := e`, `mat%` the same with two
staged loops, and `sum% a in [0:d], e` is `sum% a in [0:d], v[a]` of that vector (the order of the additions
is kept). The calls inside are then made statements of the body of the staged loop. -/
partial def anfSyn (stx : Syntax) : StateT (Array (TSyntax `kstmt)) KM Syntax := do
  match stx with
  | .node info kind args =>
    -- `floorIn[lo, hi](x)`: only the real argument is an expression of the kernel (`lo`, `hi` are Lean terms)
    if kind == ``kexprFloorIn then
      return .node info kind (args.set! 7 (← anfSyn args[7]!))
    -- `ir%(t …)(args)`: only the arguments are expressions of the kernel (`t` is a Lean term)
    if kind == ``kexprIr then
      return .node info kind (args.set! 7 (← anfSyn args[7]!))
    -- `if% c then a else b`: `c` is a Lean term
    if kind == ``kexprIfStaged then
      return .node info kind ((args.set! 3 (← anfSyn args[3]!)).set! 5 (← anfSyn args[5]!))
    if kind == ``kstmtIr then
      return .node info kind (args.set! 5 (← anfSyn args[5]!))
    match (⟨stx⟩ : TSyntax `kexpr) with
    | `(kexpr| sum% $a:ident in [$z:num : $d], $body) =>
      unless ← liftM (m := KM) (callsKFun body) do return stx
      let v ← stagedVec a z d body
      return (Unhygienic.run `(kexpr| sum% $a:ident in [$z:num : $d], $v:ident[$a:ident])).raw
    | `(kexpr| vec% $a:ident in [$z:num : $d] => $body) =>
      unless ← liftM (m := KM) (callsKFun body) do return stx
      return (Unhygienic.run `(kexpr| $(← stagedVec a z d body):ident)).raw
    | `(kexpr| mat% $a:ident in [$z:num : $dm], $b:ident in [$z2:num : $dn] => $body) =>
      unless ← liftM (m := KM) (callsKFun body) do return stx
      let t ← liftM (m := KM) freshTemp
      let real := mkIdentFrom stx `real
      let decl ← `(kstmt| let mut $t:ident : $real:ident[$dm, $dn] := 0)
      let set ← `(kstmt| $t:ident[$a:ident, $b:ident] := $body)
      let inner ← `(kstmt| for% $b:ident in [$z2:num : $dn] do $set:kstmt)
      let loop ← `(kstmt| for% $a:ident in [$z:num : $dm] do $inner:kstmt)
      let ss ← liftM (m := KM) (anfStmts #[decl, loop])
      modify (· ++ ss)
      return (Unhygienic.run `(kexpr| $t:ident)).raw
    | `(kexpr| ↑($_)) => return stx
    | `(kexpr| $f:ident($as,*)) =>
      if let some (_, nb, rets, _) := (← getThe KInfo).procs.find? (·.1 == f.getId) then
        unless rets.size == 1 do
          Macro.throwErrorAt f s!"'{f.getId}' has {rets.size} results: bind them with 'let (x, …) := {f.getId}(…)'"
        let r ← liftM (m := KM) freshTemp
        modify (·.push (← procCall #[r] f as.getElems nb))
        return (Unhygienic.run `(kexpr| $r:ident)).raw
      let as' : Array (TSyntax `kexpr) ← as.getElems.mapM fun a => do return ⟨← anfSyn a⟩
      let isKFun := (← getThe KInfo).fns.any fun (n, isPrim, _, _) => n == f.getId && !isPrim
      if isKFun then
        let mut tmps : Array Ident := #[]
        for a in as' do
          let t ← liftM (m := KM) freshTemp
          modify (·.push (Unhygienic.run `(kstmt| let $t:ident := $a)))
          tmps := tmps.push t
        let r ← liftM (m := KM) freshTemp
        modify (·.push (Unhygienic.run `(kstmt| kcall% $r:ident := $f:ident($tmps,*))))
        return (Unhygienic.run `(kexpr| $r:ident)).raw
      else
        return (Unhygienic.run `(kexpr| $f:ident($as',*))).raw
    | _ => return .node info kind (← args.mapM anfSyn)
  | _ => return stx

/-- The statements `let mut v : real[d] := 0` and `for% a in [0:d] do v[a] := body` (with the calls of `body`
made statements), added to the state; the new local `v`. -/
partial def stagedVec (a : Ident) (z : TSyntax `num) (d : Term) (body : TSyntax `kexpr) :
    StateT (Array (TSyntax `kstmt)) KM Ident := do
  let t ← liftM (m := KM) freshTemp
  let real := mkIdentFrom a `real
  let decl ← `(kstmt| let mut $t:ident : $real:ident[$d] := 0)
  let set ← `(kstmt| $t:ident[$a:ident] := $body)
  let loop ← `(kstmt| for% $a:ident in [$z:num : $d] do $set:kstmt)
  let ss ← liftM (m := KM) (anfStmts #[decl, loop])
  modify (· ++ ss)
  return t

/-- `anfSyn` on an expression. -/
partial def anfExpr (e : TSyntax `kexpr) : StateT (Array (TSyntax `kstmt)) KM (TSyntax `kexpr) := do
  return ⟨← anfSyn e⟩

/-- A statement list with every call of a kernel function made a statement before the statement it occurs in. -/
partial def anfStmts (ss : Array (TSyntax `kstmt)) : KM (Array (TSyntax `kstmt)) := do
  let mut out : Array (TSyntax `kstmt) := #[]
  for s in ss do
    let (s', pre) ← (anfStmt s).run #[]
    out := out ++ pre |>.push s'
  return out

/-- `anfStmts` on a statement list. -/
partial def anfSeq (s : TSyntax ``kseq) : KM (TSyntax ``kseq) := do
  let ss ← anfStmts (seqItems s)
  `(kseq| $[$ss]*)

/-- A statement with the calls of kernel functions in its expressions replaced by locals; the statements that
compute them are added to the state. -/
partial def anfStmt (s : TSyntax `kstmt) : StateT (Array (TSyntax `kstmt)) KM (TSyntax `kstmt) := do
  match s with
  | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => do
    let e' ← anfExpr e
    `(kstmt| let mut $x:ident $[: $ty?]? := $e')
  | `(kstmt| let $x:ident $[: $ty?]? := $e) => do
    let e' ← anfExpr e
    `(kstmt| let $x:ident $[: $ty?]? := $e')
  | `(kstmt| $x:ident := $e) => do
    let e' ← anfExpr e
    `(kstmt| $x:ident := $e')
  | `(kstmt| $x:ident[$k] := $e) => do
    let k' ← anfExpr k
    let e' ← anfExpr e
    `(kstmt| $x:ident[$k'] := $e')
  | `(kstmt| $x:ident[$i, $j] := $e) => do
    let i' ← anfExpr i
    let j' ← anfExpr j
    let e' ← anfExpr e
    `(kstmt| $x:ident[$i', $j'] := $e')
  | `(kstmt| for $i:ident in [$lo : $hi] do $body) => do
    let lo' ← anfExpr lo
    let hi' ← anfExpr hi
    let body' ← liftM (m := KM) (anfSeq body)
    `(kstmt| for $i:ident in [$lo' : $hi'] do $body')
  | `(kstmt| for% $a:ident in [$z:num : $d] do $body) => do
    let body' ← liftM (m := KM) (anfSeq body)
    `(kstmt| for% $a:ident in [$z:num : $d] do $body')
  | `(kstmt| for% $p:ident in group [$z:num : $n] do $body) => do
    let body' ← liftM (m := KM) (anfSeq body)
    `(kstmt| for% $p:ident in group [$z:num : $n] do $body')
  | `(kstmt| if $c then $t $[else $e?]?) => do
    let c' ← anfExpr c
    let t' ← liftM (m := KM) (anfSeq t)
    match e? with
    | some e =>
      let e' ← liftM (m := KM) (anfSeq e)
      `(kstmt| if $c' then $t' else $e')
    | none => `(kstmt| if $c' then $t')
  | `(kstmt| if% $c then $t $[else $e?]?) => do
    let t' ← liftM (m := KM) (anfSeq t)
    match e? with
    | some e =>
      let e' ← liftM (m := KM) (anfSeq e)
      `(kstmt| if% $c then $t' else $e')
    | none => `(kstmt| if% $c then $t')
  | `(kstmt| return $e) => do
    let e' ← anfExpr e
    `(kstmt| return $e')
  | `(kstmt| return ($e, $es,*)) => do
    let e' ← anfExpr e
    let es' ← es.getElems.mapM anfExpr
    `(kstmt| return ($e', $es',*))
  | `(kstmt| let ($xs,*) := $f:ident($as,*)) => do
    let some (_, nb, _, _) := (← getThe KInfo).procs.find? (·.1 == f.getId)
      | Macro.throwErrorAt f s!"'{f.getId}' is not a kernel function with several results: \
          'let (x, …) := f(…)' binds the results of one"
    procCall xs.getElems f as.getElems nb
  | `(kstmt| let ($_,*) := $e) =>
    Macro.throwErrorAt e "'let (x, …) := …' binds the results of a call of a kernel function with several results"
  | _ => if s.raw.isOfKind ``kstmtIr then return ⟨← anfSyn s.raw⟩ else return s

end

/-! ### Calls of kernel functions in a step of a work-group program

In a work-group program the declarations of a step are private variables of the work item, declared before the
step. The temporaries of a call (`anfStmt`) are not: they are locals of a block inside the step, which ends
with the statement the call occurs in. -/

/-- The scope after the temporaries and the calls `pre` that `anfStmt` puts in front of a statement. -/
partial def preScope (sc : Scope) : List (TSyntax `kstmt) → KM Scope
  | [] => pure sc
  | s :: rest =>
    match s with
    | `(kstmt| kcall% $r:ident := $f:ident($as,*)) => do
      let (sc', _) ← elabCall sc r f as.getElems
      preScope sc' rest
    | `(kstmt| kproc% ($rs,*) := $f:ident[$bs,*]($as,*)) => do
      let (sc', _) ← elabProcCall sc rs.getElems f bs.getElems as.getElems
      preScope sc' rest
    | `(kstmt| let $x:ident $[: $ty?]? := $e) => do
      let (sc', _) ← elabLet sc x ty? e false
      preScope sc' rest
    | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => do
      let (sc', _) ← elabLet sc x ty? e
      preScope sc' rest
    -- the loop that fills the vector of a staged expression (`anfSyn`): it declares nothing
    | _ => preScope sc rest

/-- **A block**: the temporaries and the calls `pre` that `anfStmt` puts in front of a statement, as locals, and
in their scope the statement that `last` gives. -/
partial def elabPre (sc : Scope) (last : Scope → KM Term) : List (TSyntax `kstmt) → KM Term
  | [] => last sc
  | s :: rest =>
    match s with
    | `(kstmt| kcall% $r:ident := $f:ident($as,*)) => do
      let (sc', call) ← elabCall sc r f as.getElems
      `(NumLean.KernelLang.Stmt.letMut (NumLean.KernelLang.Expr.zeroOf _)
          (NumLean.KernelLang.Stmt.seq $call $(← elabPre sc' last rest)))
    | `(kstmt| kproc% ($rs,*) := $f:ident[$bs,*]($as,*)) => do
      let (sc', call) ← elabProcCall sc rs.getElems f bs.getElems as.getElems
      declareN rs.getElems.size (← `(NumLean.KernelLang.Stmt.seq $call $(← elabPre sc' last rest)))
    | `(kstmt| let $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e false
      `(NumLean.KernelLang.Stmt.letMut $e' $(← elabPre sc' last rest))
    | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e
      `(NumLean.KernelLang.Stmt.letMut $e' $(← elabPre sc' last rest))
    -- the loop that fills the vector of a staged expression (`anfSyn`)
    | _ => do `(NumLean.KernelLang.Stmt.seq $(← elabStmt sc s) $(← elabPre sc last rest))

end Elab

end NumLean.KernelLang
