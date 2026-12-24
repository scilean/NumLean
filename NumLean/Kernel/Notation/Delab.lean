/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Syntax
public meta import NumLean.Kernel.Notation.Syntax
public meta import Lean

/-!
# Printing the IR in the kernel notation

A goal about a kernel shows its IR: `Expr.rbin RBin.sub (Expr.var Var.here.there.there) …` and statements nested
twenty deep. With these delaborators the IR prints in the notation of `kernel%`:

* an expression `e : Expr S Γ τ` as `kexpr% x₁ - p₀ * u₀[3 * x₀]`;
* a statement as `kstmt% let x₂ := …; x₁ := …`, a body (`Body`) as `kbody% let x₂ := …; return x₂ + 1`.

**The names.** The IR has no names: a local is a position in `Γ`. A local is printed `xₖ` by its *level*, its
position counted from the outermost local (the first declaration of a body is `x₀`), so that one local has one name
in the whole body, under every later declaration. A parameter is `pₖ` (`k`-th parameter of the signature), an input
buffer `bₖ`, a writable buffer `oₖ`. When the list `Γ` is not a literal (a variable of a lemma), a local is printed
by its index from the innermost, `x'ₖ`. The call of a kernel function, `let d := 0; f.impl (a, b) d; …`, prints
as `let x₃ := f(x₀, x₁)` when the destination is the new local and no argument reads it; otherwise as the `let` and
the call `x₁ := f(x₀)` (the destination named). A part of the IR with no notation (`Expr.len`, a primitive's
arguments, a staged loop) prints as `↑(…)`, the ordinary Lean term.

The integer `/` and `%` are those of `kernel%`: `Int.tdiv` and `Int.tmod` (truncated toward zero).

The forms `kexpr%`, `kstmt%`, `kbody%` are for printing: they do not elaborate. The option `pp.kernelIR` (default
`true`) turns the delaborators off.

**The type of a value.** `vcgen` introduces the value of a local with the type `τ.denote R` unfolded, a `match`
on a constructor of `Ty` (`Ty.denote` is reducible, its `match` is not reduced). It is printed reduced: `ℤ`, `R`,
`SmallTensor R h(3)`.
-/

public meta section

namespace NumLean.KernelLang.Delab

open Lean Lean.PrettyPrinter Lean.PrettyPrinter.Delaborator Lean.PrettyPrinter.Delaborator.SubExpr Meta

register_option pp.kernelIR : Bool := {
  defValue := true
  descr := "print the kernel IR (`Expr`, `Stmt`, `Body`) in the notation of `kernel%`"
}

/-- An expression of the IR, printed in the kernel notation (printing only). -/
syntax (name := kexprPrint) "kexpr% " kexpr : term
/-- A statement of the IR, printed in the kernel notation (printing only). -/
syntax (name := kstmtPrint) "kstmt% " kseq : term
/-- A body of the IR, printed in the kernel notation (printing only). -/
syntax (name := kbodyPrint) "kbody% " kseq : term

open Lean.Elab Lean.Elab.Term in
@[term_elab kexprPrint, term_elab kstmtPrint, term_elab kbodyPrint]
def elabPrintOnly : TermElab := fun stx _ =>
  throwErrorAt stx "`kexpr%`, `kstmt%` and `kbody%` are how the IR is printed; write a kernel with `kernel%`"

/-- The length of a literal list (`a :: …` or `[]`), up to reducible unfolding. -/
partial def listLen? (e : Lean.Expr) : MetaM (Option Nat) := do
  let e ← whnfR e
  match_expr e with
  | List.nil _ => return some 0
  | List.cons _ _ t => return (← listLen? t).map (· + 1)
  | _ => return none

/-- The index of a variable `Var.here.there…` (counted from the head of the list), if it is a literal. -/
partial def varIdx? (e : Lean.Expr) : Option Nat :=
  match e.getAppFnArgs with
  | (``Var.here, _) => some 0
  | (``Var.there, #[_, _, _, v]) => (varIdx? v).map (· + 1)
  | _ => none

/-- A subscript number. -/
def subscript (n : Nat) : String :=
  String.map (fun c => if c.isDigit then Char.ofNat (c.toNat - '0'.toNat + 0x2080) else c) (toString n)

/-- What the printer knows of the locals: the length of `Γ` when it is a literal. -/
structure Scope where
  len? : Option Nat

/-- The name of a local `v : Var Γ τ`. -/
def localName (sc : Scope) (v : Lean.Expr) : Option Ident :=
  (varIdx? v).map fun i =>
    match sc.len? with
    | some n => mkIdent (Name.mkSimple ("x" ++ subscript (n - 1 - i)))
    | none => mkIdent (Name.mkSimple ("x'" ++ subscript i))

/-- The name of the `k`-th entry of a signature list. -/
def posName (pre : String) (v : Lean.Expr) : Option Ident :=
  (varIdx? v).map fun i => mkIdent (Name.mkSimple (pre ++ subscript i))

/-- A term printed as Lean prints it, without the kernel notation: the fallback of a tree the notation does not
cover (a destination that is a free variable, an implementation applied to its arguments), which the delaborators
of the kernel notation would otherwise be asked to print again. -/
def delabRaw (e : Lean.Expr) : MetaM Term :=
  withOptions (fun o => o.setBool `pp.kernelIR false) (PrettyPrinter.delab e)

/-- A Lean term inside the kernel notation. -/
def lean (e : Lean.Expr) : MetaM (TSyntax `kexpr) := do
  let t ← delabRaw e
  `(kexpr| ↑($t))

/-- The literal of a `Nat` or an `Int`, when it is one. -/
def natLit? (e : Lean.Expr) : Option Nat :=
  match e.nat? with
  | some n => some n
  | none => e.rawNatLit?

/-- The scope of the locals of an `Expr S Γ τ`, `Stmt S Γ` or `Body S Γ τ` from its `Γ`. -/
def scopeOf (Γ : Lean.Expr) : MetaM Scope := do
  return { len? := ← listLen? Γ }

mutual

/-- An expression of the IR in the kernel notation. -/
partial def expr (sc : Scope) (e : Lean.Expr) : MetaM (TSyntax `kexpr) := do
  let fallback := lean e
  let bin (op : String) (a b : Lean.Expr) : MetaM (TSyntax `kexpr) := do
    let a ← expr sc a
    let b ← expr sc b
    match op with
    | "+" => `(kexpr| $a + $b)
    | "-" => `(kexpr| $a - $b)
    | "*" => `(kexpr| $a * $b)
    | "/" => `(kexpr| $a / $b)
    | "%" => `(kexpr| $a % $b)
    | "<" => `(kexpr| $a < $b)
    | "<=" => `(kexpr| $a <= $b)
    | "==" => `(kexpr| $a == $b)
    | "!=" => `(kexpr| $a != $b)
    | "&&" => `(kexpr| $a && $b)
    | "||" => `(kexpr| $a || $b)
    | f => `(kexpr| $(mkIdent (Name.mkSimple f)):ident($a, $b))
  let un (f : String) (a : Lean.Expr) : MetaM (TSyntax `kexpr) := do
    let a ← expr sc a
    `(kexpr| $(mkIdent (Name.mkSimple f)):ident($a))
  let opName (op : Lean.Expr) : Option String :=
    match op.constName? with
    | some n => some (n.lastComponentAsString)
    | none => none
  let binOp (op : Lean.Expr) : Option String :=
    match opName op with
    | some "add" => some "+" | some "sub" => some "-" | some "mul" => some "*" | some "div" => some "/"
    | some "mod" => some "%" | some "min" => some "min" | some "max" => some "max"
    | some "lt" => some "<" | some "le" => some "<=" | some "eq" => some "==" | some "ne" => some "!="
    | _ => none
  match e.getAppFnArgs with
  | (``Expr.var, #[_, _, _, v]) =>
    match localName sc v with
    | some x => `(kexpr| $x:ident)
    | none => fallback
  | (``Expr.param, #[_, _, _, v]) =>
    match posName "p" v with
    | some x => `(kexpr| $x:ident)
    | none => fallback
  | (``Expr.gid, _) => `(kexpr| $(mkIdent `gid):ident)
  | (``Expr.load, #[_, _, _, b, i]) =>
    match posName "b" b with
    | some x => do let i ← expr sc i; `(kexpr| $x:ident[$i])
    | none => fallback
  | (``Expr.loadN, #[_, _, _, b, is]) =>
    match posName "b" b, is.listLit? with
    | some x, some (_, is) => do
      let is ← is.toArray.mapM (expr sc)
      `(kexpr| $x:ident[$is,*])
    | _, _ => fallback
  | (``Expr.litInt, #[_, _, n]) =>
    match n.int? with
    | some k => if k < 0 then `(kexpr| -$(Syntax.mkNumLit (toString k.natAbs)):num)
                else `(kexpr| $(Syntax.mkNumLit (toString k)):num)
    | none => fallback
  | (``Expr.litNat, #[_, _, n]) =>
    match natLit? n with
    | some k => `(kexpr| $(Syntax.mkNumLit (toString k)):num)
    | none => fallback
  | (``Expr.litSci, #[_, _, m, sgn, ex]) =>
    match natLit? m, sgn.constName?, natLit? ex with
    | some m, some ``Bool.true, some ex =>
      let d := toString m
      let d := String.ofList (List.replicate (ex + 1 - d.length) '0') ++ d
      let str := (d.take (d.length - ex)).toString ++ "." ++ ((d.drop (d.length - ex)).toString)
      let str := if str.endsWith "." then str ++ "0" else str
      `(kexpr| $(Syntax.mkScientificLit str):scientific)
    | _, _, _ => fallback
  | (``Expr.litBool, #[_, _, b]) =>
    match b.constName? with
    | some ``Bool.true => `(kexpr| $(mkIdent `true):ident)
    | some ``Bool.false => `(kexpr| $(mkIdent `false):ident)
    | _ => fallback
  | (``Expr.runa, #[_, _, op, a]) =>
    match opName op with
    | some "neg" => do let a ← expr sc a; `(kexpr| -$a)
    | some f@"abs" | some f@"sqrt" | some f@"exp" | some f@"log" | some f@"sin" | some f@"cos" => un f a
    | _ => fallback
  | (``Expr.vuna, #[_, _, _, _, op, a]) =>
    match opName op with
    | some "neg" => do let a ← expr sc a; `(kexpr| -$a)
    | some f@"abs" | some f@"sqrt" | some f@"exp" | some f@"log" | some f@"sin" | some f@"cos" => un f a
    | _ => fallback
  | (``Expr.rbin, #[_, _, op, a, b]) | (``Expr.ibin, #[_, _, op, a, b])
  | (``Expr.rcmp, #[_, _, op, a, b]) | (``Expr.icmp, #[_, _, op, a, b]) =>
    match binOp op with
    | some o => bin o a b
    | none => fallback
  | (``Expr.vbin, #[_, _, _, _, op, a, b]) =>
    match binOp op with
    | some o => bin o a b
    | none => fallback
  | (``Expr.vconst, #[_, _, _, _, a]) => expr sc a
  | (``Expr.ineg, #[_, _, a]) => do let a ← expr sc a; `(kexpr| -$a)
  | (``Expr.not, #[_, _, a]) => do let a ← expr sc a; `(kexpr| !$a)
  | (``Expr.and, #[_, _, a, b]) => bin "&&" a b
  | (``Expr.or, #[_, _, a, b]) => bin "||" a b
  | (``Expr.select, #[_, _, _, k, a, b]) => do
    let k ← expr sc k
    let a ← expr sc a
    let b ← expr sc b
    `(kexpr| $(mkIdent `select):ident($k, $a, $b))
  | (``Expr.toReal, #[_, _, a]) => un "real" a
  | (``Expr.dot, #[_, _, _, _, a, b]) => bin "dot" a b
  | (``Expr.comp, #[_, _, _, _, a, k]) => do
    let a ← expr sc a
    let k ← expr sc k
    `(kexpr| $a[$k])
  | (``Expr.ofFn1, #[_, _, _, f]) =>
    match ← vecLit? f with
    | some cs => do
      let cs ← cs.mapM (expr sc)
      `(kexpr| $(mkIdent `vec):ident($cs,*))
    | none => fallback
  | _ => fallback

/-- The components of `![a, b, …]`. -/
partial def vecLit? (f : Lean.Expr) : MetaM (Option (Array Lean.Expr)) := do
  match f.getAppFnArgs with
  | (``Matrix.vecCons, #[_, _, a, t]) => return (← vecLit? t).map (#[a] ++ ·)
  | (``Matrix.vecEmpty, _) => return some #[]
  | _ => return none

end

/-- The scope with one more local. -/
def Scope.push (sc : Scope) : Scope := { len? := sc.len?.map (· + 1) }

/-- The name of the innermost local of a scope with one more local. -/
def newLocal (sc : Scope) : Ident :=
  match sc.len? with
  | some n => mkIdent (Name.mkSimple ("x" ++ subscript n))
  | none => mkIdent (Name.mkSimple ("x'" ++ subscript 0))

/-- A call `f.impl (a, b, ()) d` of a kernel function: `f`, the arguments and the destination. -/
def kfunCall? (s : Lean.Expr) : Option (Lean.Expr × Lean.Expr × Lean.Expr) :=
  match s.getAppFnArgs with
  | (``KFun.impl, #[_, _, f, _, _, xs, d]) => some (f, xs, d)
  | _ => none

/-- The locals of the tuple `(a, (b, ()))` of the arguments of a call. -/
partial def tupleItems (e : Lean.Expr) : Array Lean.Expr :=
  match e.getAppFnArgs with
  | (``Prod.mk, #[_, _, a, t]) => #[a] ++ tupleItems t
  | _ => #[]

/-- The name of a kernel function, for its call. -/
def fnIdent (f : Lean.Expr) : MetaM Ident := do
  match f.getAppFn.constName? with
  | some n => return mkIdent (Name.mkSimple n.lastComponentAsString)
  | none => return mkIdent `f

/-- The call `f(a, b)` of a kernel function with the arguments `xs`. -/
def callExpr (sc : Scope) (f xs : Lean.Expr) : MetaM (Option (TSyntax `kexpr)) := do
  let mut as : Array (TSyntax `kexpr) := #[]
  for x in tupleItems xs do
    match localName sc x with
    | some n => as := as.push (← `(kexpr| $n:ident))
    | none => return none
  let fn ← fnIdent f
  return some (← `(kexpr| $fn:ident($as,*)))

/-- The call `f(xs)` that initialises a new local, `let x := e; f.impl xs x; …`, as `let x := f(xs)`: only when the
destination is the new local and no argument reads it (then its initial value `e` is never read, and dropping it
prints the same program). In the scope `sc'` with the new local. -/
def initCall? (sc' : Scope) (call : Lean.Expr) : MetaM (Option (TSyntax `kexpr)) := do
  let some (f, xs, d) := kfunCall? call | return none
  unless varIdx? d == some 0 do return none
  if (tupleItems xs).any (fun x => varIdx? x == some 0) then return none
  callExpr sc' f xs

/-- The items of a list of variables `VarList.cons a (VarList.cons b VarList.nil)`. -/
partial def varListItems (e : Lean.Expr) : Array Lean.Expr :=
  match e.getAppFnArgs with
  | (``VarList.cons, #[_, _, _, v, vs]) => #[v] ++ varListItems vs
  | _ => #[]

/-- The call `f(b₀, x₁, …)` of a kernel procedure (`KProc`) that initialises the `d` innermost locals of `sc'`
(declared by the `d` declarations around it): `f`, its arguments and the number of results, when the destinations
are those locals in order and no argument reads them (then their initial values are never read). -/
def procInit? (sc' : Scope) (d : Nat) (call : Lean.Expr) : MetaM (Option (TSyntax `kexpr)) := do
  -- a `KProc` or a `KProcM` (`Kernel/ModelProc.lean`, above this file: by its name); the same arguments
  let (fnName, #[_, _, _, f, _, _, bs, xs, ds]) := call.getAppFnArgs | return none
  unless fnName == ``KProc.impl || fnName == `NumLean.KernelLang.KProcM.impl do return none
  let ds := varListItems ds
  unless ds.size == d && (ds.zipIdx.all fun (v, j) => varIdx? v == some (d - 1 - j)) do return none
  let xs := varListItems xs
  if xs.any (fun x => (varIdx? x).any (· < d)) then return none
  let mut as : Array (TSyntax `kexpr) := #[]
  for b in varListItems bs do
    match posName "b" b with
    | some n => as := as.push (← `(kexpr| $n:ident))
    | none => return none
  for x in xs do
    match localName sc' x with
    | some n => as := as.push (← `(kexpr| $n:ident))
    | none => return none
  let fn ← fnIdent f
  return some (← `(kexpr| $fn:ident($as,*)))

/-- The `d` declarations `let mut _ := zeroOf _` at the head of `s` (of statements, or of a body with `isBody`),
and what is inside them. -/
def peelZeroDecls (s : Lean.Expr) (isBody : Bool) : Nat → Option Lean.Expr
  | 0 => some s
  | d + 1 =>
    let rest? := if isBody then
        match s.getAppFnArgs with
        | (``Body.letMut, #[_, _, _, _, e, rest]) => if e.isAppOf ``Expr.zeroOf then some rest else none
        | _ => none
      else
        match s.getAppFnArgs with
        | (``Stmt.letMut, #[_, _, _, e, rest]) => if e.isAppOf ``Expr.zeroOf then some rest else none
        | _ => none
    rest?.bind (peelZeroDecls · isBody d)

/-- A call of a kernel procedure with `d ≥ 1` results at the head of `s`, the declarations of the results and the
call (`kproc%` of the front end): the names of the new locals, the call, and the statements after it. -/
def procDecl? (sc : Scope) (s : Lean.Expr) (isBody : Bool) :
    MetaM (Option (Array Ident × TSyntax `kexpr × Lean.Expr × Scope)) := do
  for d in [1:9] do
    let some inner := peelZeroDecls s isBody d | return none
    let sc' := (List.range d).foldl (fun sc _ => sc.push) sc
    let parts := if isBody then
        match inner.getAppFnArgs with
        | (``Body.seq, #[_, _, _, call, rest]) => some (call, rest)
        | _ => none
      else
        match inner.getAppFnArgs with
        | (``Stmt.seq, #[_, _, call, rest]) => some (call, rest)
        | _ => none
    if let some (call, rest) := parts then
      if let some c ← procInit? sc' d call then
        let names := (List.range d).toArray.map fun j =>
          newLocal ((List.range j).foldl (fun sc _ => sc.push) sc)
        return some (names, c, rest, sc')
  return none

/-- The declaration of the results of a procedure call, `let x := f(…)` or `let (x, y) := f(…)`. -/
def procLet (names : Array Ident) (c : TSyntax `kexpr) : MetaM (TSyntax `kstmt) :=
  if h : names.size = 1 then `(kstmt| let $(names[0]) := $c)
  else `(kstmt| let ($names,*) := $c)

mutual

/-- The statements of `s` in the kernel notation. -/
partial def stmts (sc : Scope) (s : Lean.Expr) : MetaM (Array (TSyntax `kstmt)) := do
  let fallback : MetaM (Array (TSyntax `kstmt)) := do
    let t ← delabRaw s
    let x := mkIdent `stmt
    return #[← `(kstmt| $x:ident := ↑($t))]
  match s.getAppFnArgs with
  | (``Stmt.seq, #[_, _, a, b]) => return (← stmts sc a) ++ (← stmts sc b)
  | (``Stmt.skip, _) => return #[]
  | (``Stmt.assign, #[_, _, _, v, e]) =>
    match localName sc v with
    | some x => return #[← `(kstmt| $x:ident := $(← expr sc e))]
    | none => fallback
  | (``Stmt.setComp, #[_, _, _, _, v, k, e]) =>
    match localName sc v with
    | some x => return #[← `(kstmt| $x:ident[$(← expr sc k)] := $(← expr sc e))]
    | none => fallback
  | (``Stmt.store, #[_, _, _, b, i, e]) =>
    match posName "o" b with
    | some x => return #[← `(kstmt| $x:ident[$(← expr sc i)] := $(← expr sc e))]
    | none => fallback
  | (``Stmt.letMut, #[_, _, _, e, rest]) =>
    if let some (names, c, rest', sc') ← procDecl? sc s false then
      return #[← procLet names c] ++ (← stmts sc' rest')
    let sc' := sc.push
    let x := newLocal sc
    -- a call of a kernel function: `let x := 0; f.impl xs x; rest`
    match rest.getAppFnArgs with
    | (``Stmt.seq, #[_, _, call, rest']) =>
      match ← initCall? sc' call with
      | some c => return #[← `(kstmt| let $x := $c)] ++ (← stmts sc' rest')
      | none => return #[← `(kstmt| let $x := $(← expr sc e))] ++ (← stmts sc' rest)
    | _ => return #[← `(kstmt| let $x := $(← expr sc e))] ++ (← stmts sc' rest)
  | (``Stmt.ite, #[_, _, k, t, e]) =>
    let t ← stmts sc t
    let e ← stmts sc e
    let k ← expr sc k
    if e.isEmpty then return #[← `(kstmt| if $k then $t;*)]
    return #[← `(kstmt| if $k then $t;* else $e;*)]
  | (``Stmt.forRange, #[_, _, lo, hi, body]) =>
    let i := newLocal sc
    let b ← stmts sc.push body
    let lo ← expr sc lo
    let hi ← expr sc hi
    return #[← `(kstmt| for $i in [$lo:kexpr:$hi:kexpr] do $b;*)]
  | _ =>
    match kfunCall? s with
    | some (f, xs, d) =>
      match localName sc d, ← callExpr sc f xs with
      | some x, some c => return #[← `(kstmt| $x:ident := $c)]
      | _, _ => fallback
    | none => fallback

end

/-- The statements of a body in the kernel notation, ending in `return`. -/
partial def body (sc : Scope) (b : Lean.Expr) : MetaM (Array (TSyntax `kstmt)) := do
  match b.getAppFnArgs with
  | (``Body.ret, #[_, _, _, e]) => return #[← `(kstmt| return $(← expr sc e))]
  | (``Body.seq, #[_, _, _, s, rest]) => return (← stmts sc s) ++ (← body sc rest)
  | (``Body.letMut, #[_, _, _, _, e, rest]) =>
    if let some (names, c, rest', sc') ← procDecl? sc b true then
      return #[← procLet names c] ++ (← body sc' rest')
    let sc' := sc.push
    let x := newLocal sc
    match rest.getAppFnArgs with
    | (``Body.seq, #[_, _, _, call, rest']) =>
      match ← initCall? sc' call with
      | some c => return #[← `(kstmt| let $x := $c)] ++ (← body sc' rest')
      | none => return #[← `(kstmt| let $x := $(← expr sc e))] ++ (← body sc' rest)
    | _ => return #[← `(kstmt| let $x := $(← expr sc e))] ++ (← body sc' rest)
  | _ =>
    let t ← delabRaw b
    let x := mkIdent `body
    return #[← `(kstmt| $x:ident := ↑($t))]

/-- The parentheses of the kernel notation, where the precedence of an operator needs them. -/
@[category_parenthesizer kexpr]
def kexpr.parenthesizer : Lean.PrettyPrinter.CategoryParenthesizer | prec => do
  Lean.PrettyPrinter.Parenthesizer.maybeParenthesize `kexpr false
    (fun stx => Unhygienic.run `(kexpr|($(⟨stx⟩)))) prec <|
    Lean.PrettyPrinter.Parenthesizer.parenthesizeCategoryCore `kexpr prec

/-- The printed IR as it is shown: the names without macro scopes (`x₀`, `gid`, `select`, …: they are not hygienic
names), and the statements of a block one per line (the separators `;` of `sepByIndentSemicolon` made line
breaks). -/
partial def eraseScopes : Syntax → Syntax
  | .ident info raw val pre => .ident info raw val.eraseMacroScopes pre
  | .node info k args =>
    let args := args.map eraseScopes
    let isSep (i : Nat) (a : Syntax) := i % 2 == 1 && a.isToken ";"
    let args := if k == nullKind && args.size ≥ 3 && (args.mapIdx isSep).any id then
      args.mapIdx fun i a => if isSep i a then mkNullNode else a
    else args
    .node info k args
  | stx => stx

/-- Whether the delaborators are on. -/
def enabled : DelabM Bool := getPPOption pp.kernelIR.get

/-- `kexpr% …`: an expression of the IR (a constructor of `Expr` with all its arguments, or `Expr.loadN`,
`Expr.ofFn1`). -/
@[delab app.NumLean.KernelLang.Expr.var, delab app.NumLean.KernelLang.Expr.param,
  delab app.NumLean.KernelLang.Expr.load, delab app.NumLean.KernelLang.Expr.loadN,
  delab app.NumLean.KernelLang.Expr.runa, delab app.NumLean.KernelLang.Expr.rbin,
  delab app.NumLean.KernelLang.Expr.ibin, delab app.NumLean.KernelLang.Expr.rcmp,
  delab app.NumLean.KernelLang.Expr.icmp, delab app.NumLean.KernelLang.Expr.select,
  delab app.NumLean.KernelLang.Expr.vbin, delab app.NumLean.KernelLang.Expr.vuna,
  delab app.NumLean.KernelLang.Expr.comp, delab app.NumLean.KernelLang.Expr.ofFn1,
  delab app.NumLean.KernelLang.Expr.and, delab app.NumLean.KernelLang.Expr.or,
  delab app.NumLean.KernelLang.Expr.not, delab app.NumLean.KernelLang.Expr.toReal,
  delab app.NumLean.KernelLang.Expr.ineg, delab app.NumLean.KernelLang.Expr.dot,
  delab app.NumLean.KernelLang.Expr.gid, delab app.NumLean.KernelLang.Expr.litInt,
  delab app.NumLean.KernelLang.Expr.litNat, delab app.NumLean.KernelLang.Expr.litSci,
  delab app.NumLean.KernelLang.Expr.litBool, delab app.NumLean.KernelLang.Expr.vconst]
def delabExpr : Delab := do
  unless ← enabled do failure
  let e ← getExpr
  let some Γ := e.getAppArgs[1]? | failure
  -- only a whole expression, not one under another (that one is printed by the outer one)
  let sc ← scopeOf Γ
  let k ← expr sc e
  return ⟨eraseScopes (← `(kexpr% $k))⟩

/-- `kstmt% …`: a statement of the IR. -/
@[delab app.NumLean.KernelLang.Stmt.seq, delab app.NumLean.KernelLang.Stmt.assign,
  delab app.NumLean.KernelLang.Stmt.setComp, delab app.NumLean.KernelLang.Stmt.letMut,
  delab app.NumLean.KernelLang.Stmt.ite, delab app.NumLean.KernelLang.Stmt.forRange,
  delab app.NumLean.KernelLang.Stmt.store]
def delabStmt : Delab := do
  unless ← enabled do failure
  let e ← getExpr
  let some Γ := e.getAppArgs[1]? | failure
  let sc ← scopeOf Γ
  let ss ← stmts sc e
  return ⟨eraseScopes (← `(kstmt% $ss;*))⟩

/-- `kbody% …`: a body of the IR. -/
@[delab app.NumLean.KernelLang.Body.ret, delab app.NumLean.KernelLang.Body.letMut,
  delab app.NumLean.KernelLang.Body.seq]
def delabBody : Delab := do
  unless ← enabled do failure
  let e ← getExpr
  let some Γ := e.getAppArgs[1]? | failure
  let sc ← scopeOf Γ
  let ss ← body sc e
  return ⟨eraseScopes (← `(kbody% $ss;*))⟩

/-- `Ty.denote R τ` unfolded to its `match`, at a constructor: printed reduced (`ℤ`, `R`, `SmallTensor R s`). The
`match` is an auxiliary definition of `Ty.denote`, found by its name under the key of every application. -/
@[delab app]
def delabDenoteMatch : Delab := do
  let e ← getExpr
  unless e.isAppOf `NumLean.KernelLang.Ty.denote.match_1 do failure
  unless ← enabled do failure
  let .reduced e' ← Meta.reduceMatcher? e | failure
  withTheReader SubExpr (fun s => { s with expr := e'.headBeta }) delab

end NumLean.KernelLang.Delab
