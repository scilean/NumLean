/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Internal.Elab
public meta import NumLean.Kernel.Notation.Internal.Elab
public meta import Lean

/-!
# The front end of the kernel notation: kernels and kernel functions

Not needed to use the notation. `expandKernel` is the IR term of a `kernel%`, `expandKernelFn` the declaration of
a `kernel_fn`. `Elab.fnTable` finds the kernel functions and primitives a body calls, `Elab.addKernelInfo` adds
the info nodes of the editor (hover, go-to-definition, references), and `Elab.relBufs` and `Elab.desugarRelLoops`
turn relation inputs and the loops over their rows into ordinary buffers and loops (in both expanders). The
header of a kernel and of a work-group program is read by the same `parseParams` and `parseBufs`.
-/

public meta section

namespace NumLean.KernelLang

open NumLean.Tensor

open Lean

/-- The relations among the buffers of a kernel header: the name and the number of slots `s`. -/
def Elab.relBufs (bs : Array (TSyntax `NumLean.KernelLang.kbuf)) : Array (Name × Term) :=
  bs.filterMap fun b => match b with
    | `(kbuf| $x:ident : rel[$s]) => some (x.getId, s)
    | _ => none

/-- The buffers of a kernel header with every relation `r : rel[s]` replaced by its two buffers of integers,
`r.ptr` and `r.items`, in this order. -/
def Elab.expandRelBufs (bs : Array (TSyntax `NumLean.KernelLang.kbuf)) :
    MacroM (Array (TSyntax `NumLean.KernelLang.kbuf)) := do
  let mut bs' : Array (TSyntax `NumLean.KernelLang.kbuf) := #[]
  for b in bs do
    match b with
    | `(kbuf| $x:ident : rel[$_]) =>
      let ptr := mkIdentFrom x (x.getId ++ `ptr)
      let items := mkIdentFrom x (x.getId ++ `items)
      let intTy ← `(kty| $(mkIdentFrom x `int):ident)
      bs' := bs'.push (← `(kbuf| $ptr:ident : $intTy))
      bs' := bs'.push (← `(kbuf| $items:ident : $intTy))
    | _ => bs' := bs'.push b
  return bs'

/-- `for (e, a) in r[i] do body` and `for p@(e, a) in r[i] do body` as the loop over the items of the row. -/
partial def Elab.desugarRelLoops (rels : Array (Name × Term)) (stx : Syntax) : MacroM Syntax :=
  stx.replaceM fun s => match s with
    | `(kstmt| for ($e:ident, $a:ident) in $r:ident[$i] do $body) => loop none e a r i body
    | `(kstmt| for $p:ident@($e:ident, $a:ident) in $r:ident[$i] do $body) => loop (some p) e a r i body
    | `(kstmt| for ($js,*) in grid[$ms,*]($es,*) do $body) => gridLoop s js.getElems ms.getElems es.getElems body
    | _ => return none
where
  /-- `for (j₀, …) in grid[m₀, …](e₀, …) do body` is one `if` on the bounds of the coordinates; in its branch the
  coordinates get their names (all computed before any is bound, so a coordinate may mention an outer variable with
  the name of another). -/
  gridLoop (ref : Syntax) (js : Array Ident) (ms es : Array (TSyntax `kexpr)) (body : TSyntax `NumLean.KernelLang.kseq) :
      MacroM (Option Syntax) := do
    unless js.size == ms.size && js.size == es.size do
      Macro.throwErrorAt ref s!"a grid loop needs as many names ({js.size}) as extents ({ms.size}) and coordinates ({es.size})"
    let body' : TSyntax `NumLean.KernelLang.kseq := ⟨← Elab.desugarRelLoops rels body⟩
    let ss : Array (TSyntax `kstmt) := match body' with
      | `(kseq| $[$ss]*) => ss
      | _ => #[]
    let mut tmps : Array (TSyntax `kstmt) := #[]
    let mut names : Array (TSyntax `kstmt) := #[]
    let mut cond : Option (TSyntax `kexpr) := none
    for k in [0:js.size] do
      let t := mkIdentFrom js[k]! (Name.mkSimple s!"_g_{js[k]!.getId}")
      let e : TSyntax `kexpr := ⟨← Elab.desugarRelLoops rels es[k]!⟩
      let m : TSyntax `kexpr := ⟨← Elab.desugarRelLoops rels ms[k]!⟩
      tmps := tmps.push (← `(kstmt| let $t:ident := $e))
      names := names.push (← `(kstmt| let $(js[k]!):ident := $t:ident))
      let c ← `(kexpr| $e >= 0 && $e < $m)
      cond := some (← match cond with
        | some c0 => `(kexpr| $c0 && $c)
        | none => pure c)
    let some guard := cond | Macro.throwErrorAt ref "a grid loop needs at least one axis"
    let seq ← `(kseq| $[$(tmps ++ names ++ ss)]*)
    let out ← `(kstmt| if $guard then $seq)
    return some out
  loop (p? : Option Ident) (e a r : Ident) (i : TSyntax `kexpr) (body : TSyntax `NumLean.KernelLang.kseq) :
      MacroM (Option Syntax) := do
    let some (_, sl) := rels.find? (·.1 == r.getId)
      | Macro.throwErrorAt r s!"'{r.getId}' is not a relation: declare it in the header as '{r.getId} : rel[s]'"
    let ptr := mkIdentFrom r (r.getId ++ `ptr)
    let items := mkIdentFrom r (r.getId ++ `items)
    let q := mkIdentFrom e (Name.mkSimple s!"_q_{e.getId}")
    let body' : TSyntax `NumLean.KernelLang.kseq := ⟨← Elab.desugarRelLoops rels body⟩
    let i' : TSyntax `kexpr := ⟨← Elab.desugarRelLoops rels i⟩
    let ss : Array (TSyntax `kstmt) := match body' with
      | `(kseq| $[$ss]*) => ss
      | _ => #[]
    -- with a name for the item it is loaded once; without, the two components are computed from the load
    let heads ← match p? with
      | some p => do
        pure #[← `(kstmt| let $p:ident := $items:ident[$q:ident]),
          ← `(kstmt| let $e:ident := $p:ident / ↑($sl)), ← `(kstmt| let $a:ident := $p:ident % ↑($sl))]
      | none => do
        pure #[← `(kstmt| let $e:ident := $items:ident[$q:ident] / ↑($sl)),
          ← `(kstmt| let $a:ident := $items:ident[$q:ident] % ↑($sl))]
    let all := heads ++ ss
    let seq ← `(kseq| $[$all]*)
    let out ← `(kstmt| for $q:ident in [$ptr:ident[$i'] : $ptr:ident[$i' + 1]] do $seq)
    return some out

open Lean
open Elab in
/-- **The parameters of a kernel header**: their names and types, each declared once and given a binder for the
editor. -/
def parseParams (ps : Array (TSyntax ``kparam)) : KM (Array (Name × MTy) × Array Nat) := do
  let mut params : Array (Name × MTy) := #[]
  let mut paramIds : Array Nat := #[]
  for p in ps do
    match p with
    | `(kparam| ($xs* : $ty)) =>
      let τ ← parseTy ty
      for x in xs do
        if params.any (·.1 == x.getId) then Macro.throwErrorAt x s!"parameter '{x.getId}' is declared twice"
        params := params.push (x.getId, τ)
        let id ← newBinder x x.getId τ
        modify fun s => { s with iface := s.iface.push id }
        paramIds := paramIds.push id
    | _ => Macro.throwUnsupported
  return (params, paramIds)

/-- The input buffers of a kernel header (`parseBufs`). -/
structure BufDecls : Type where
  /-- The names and the element types. -/
  bufs : Array (Name × Elab.MTy) := #[]
  /-- The binders of the editor. -/
  bufIds : Array Nat := #[]
  /-- The numbers of axes. -/
  bufRanks : Array Nat := #[]
  /-- The names of the extents: the name, the position of the buffer, the axis. -/
  dimNames : Array (Ident × Nat × Nat) := #[]

open Elab in
/-- **The input buffers of a kernel header** (relations already expanded, `Elab.expandRelBufs`): their names and
types (`check` rejects a type), binders for the editor, their numbers of axes and the names of their extents. A
name of an extent that starts with `_` only counts the axis; any other is declared once and is no parameter.
`bad` is the error for an input of another form. -/
def parseBufs (bs : Array (TSyntax ``kbuf)) (params : Array (Name × MTy)) (bad : String)
    (check : Syntax → MTy → KM Unit) : KM BufDecls := do
  let mut r : BufDecls := {}
  for b in bs do
    match b with
    | `(kbuf| $x:ident $[[$dims?,*]]? $[: $ty?]?) =>
      let ds : Array Ident := match dims? with
        | some ds => ds.getElems
        | none => #[]
      r := { r with bufRanks := r.bufRanks.push (if ds.isEmpty then 1 else ds.size) }
      for (d, k) in ds.zipIdx do
        unless d.getId.toString.startsWith "_" do
          if params.any (·.1 == d.getId) || r.dimNames.any (·.1.getId == d.getId) then
            Macro.throwErrorAt d s!"'{d.getId}' is declared twice"
          r := { r with dimNames := r.dimNames.push (d, r.bufs.size, k) }
      let τ ← match ty? with
        | some ty => parseTy ty
        | none => pure MTy.real
      check b τ
      let id ← newBinder x x.getId τ true
      modify fun s => { s with iface := s.iface.push id }
      r := { r with bufs := r.bufs.push (x.getId, τ), bufIds := r.bufIds.push id }
    | _ => Macro.throwErrorAt b bad
  return r

/-- The axes of a kernel header, `@[ib < nb, i[d] < e]`. -/
structure AxisDecls where
  /-- The extents with a name, of the axes `ix < nx`: the name and the IR term. -/
  extents : Array (Ident × Term) := #[]
  /-- The indices of the work item along the axes `ix < nx`: the name and the IR term. -/
  indices : Array (Ident × Term) := #[]
  /-- The names of the groups of axes `i[d] < e`, the indices and the extents (`id` is not set yet). -/
  groups : Array (Ident × Elab.AxisGroup) := #[]

open Elab in
/-- **The axes of a kernel header**, in the order of the launch. Without a group the number of an axis and the number of axes
are literals; the axes after a group of `d` axes have numbers that are Lean terms in `d`. -/
def parseAxes (axes : Array (TSyntax ``kaxis)) : KM AxisDecls := do
  -- the number of the axes that are listed one by one among `axes`, and the sizes of the groups, as one term
  let count (axes : Array (TSyntax ``kaxis)) : KM Term := do
    let sizes := axes.filterMap fun ax => match ax with
      | `(kaxis| $_:ident[$d] < $_:ident) => some d
      | _ => none
    let mut n : Term := quote (axes.size - sizes.size)
    for d in sizes do n ← `($n + $d)
    return n
  let r ← count axes
  let named (n : Ident) : Bool := !n.getId.toString.startsWith "_"
  let mut out : AxisDecls := {}
  for (ax, j) in axes.zipIdx do
    let k ← count (axes.extract 0 j)
    match ax with
    | `(kaxis| $i:ident < $n:ident) =>
      if named n then out := { out with extents := out.extents.push (n, ← `(NumLean.KernelLang.Expr.odim $k)) }
      out := { out with indices := out.indices.push (i, ← `(NumLean.KernelLang.Expr.gaxis $r $k)) }
    | `(kaxis| $i:ident[$d] < $e:ident) =>
      let indices : Elab.AxisGroup :=
        { name := i.getId, size := d, id := 0, vector := ← `(NumLean.KernelLang.Expr.axesIn $r $k $d)
          component := ← `(NumLean.KernelLang.Expr.axisIn $r $k $d) }
      let extents : Elab.AxisGroup :=
        { name := e.getId, size := d, id := 0, vector := ← `(NumLean.KernelLang.Expr.extentsIn $k $d)
          component := ← `(NumLean.KernelLang.Expr.extentIn $k $d) }
      out := { out with groups := out.groups.push (i, indices) }
      if named e then out := { out with groups := out.groups.push (e, extents) }
    | _ => Macro.throwUnsupported
  return out

open Elab in
/-- The IR term of a kernel, with what the editor needs. -/
def expandKernel (stx : Syntax) : KM Term := do
  match stx with
  | `(kernel% $ps:kparam* $[[$bs?,*]]? $[: $out?]? $[@[$axes?,*]]? => $body:kseq) =>
    -- relations in the header become their two buffers, and the loops over relations ordinary statements
    let bs := (bs?.map (·.getElems)).getD #[]
    let rels := Elab.relBufs bs
    let bs ← Elab.expandRelBufs bs
    let body : TSyntax ``kseq := ⟨← Elab.desugarRelLoops rels body⟩
    let (params, paramIds) ← parseParams ps
    let decls ← parseBufs bs params "an input of a kernel is 'x', 'x : ty', 'x[m, n]' or 'r : rel[s]'" fun b τ =>
      match τ with
      | .real | .vec _ | .mat _ _ | .int | .uint _ => pure ()
      | τ => Macro.throwErrorAt b s!"a buffer of {tyName τ} is not supported: its elements are real, real[n], \
          real[m, n], int, u32 or u64"
    let bufs := decls.bufs
    let bufIds := decls.bufIds
    let bufRanks := decls.bufRanks
    -- the names of extents and of the launch indices: immutable `int` locals bound before the body
    let mut prelude : Array (Ident × Term) := #[]
    for (d, b, k) in decls.dimNames do
      prelude := prelude.push (d, ← `(NumLean.KernelLang.Expr.dim $(← varTerm b) $(quote k)))
    let outTy ← match out? with
      | some ty => parseTy ty
      | none => pure MTy.real
    match outTy with
    | .real | .vec _ | .mat _ _ => pure ()
    | τ => Macro.throwError s!"an output of {tyName τ} is not supported: its elements are real, real[n] or real[m, n]"
    let axes ← parseAxes ((axes?.map (·.getElems)).getD #[])
    prelude := prelude ++ axes.extents ++ axes.indices
    let mut sc : Scope :=
      { params := params, bufs := bufs, paramIds := paramIds, bufIds := bufIds, bufRanks := bufRanks }
    let declared (sc : Scope) (x : Ident) : Bool := (findLocal sc x.getId).isSome || params.any (·.1 == x.getId) ||
      bufs.any (·.1 == x.getId) || sc.axisGroups.any (·.name == x.getId)
    for (x, g) in axes.groups do
      if declared sc x then Macro.throwErrorAt x s!"'{x.getId}' is declared twice"
      let id ← newBinder x x.getId (.ivec g.size)
      sc := { sc with axisGroups := sc.axisGroups.push { g with id := id } }
    for (x, _) in prelude do
      if declared sc x then Macro.throwErrorAt x s!"'{x.getId}' is declared twice"
      let id ← newBinder x x.getId .int
      sc := { sc with locals := sc.locals.push (x.getId, .int, false), localIds := sc.localIds.push id }
    -- the indices of the work item are the last locals of the prelude; with a group of axes they are not all the axes
    if axes.groups.isEmpty then
      let first := prelude.size - axes.indices.size
      sc := { sc with axes := axes.indices.zipIdx.map fun ((x, _), k) => (x.getId, first + k) }
    let ptys ← params.mapM fun (_, τ) => tyTerm τ
    let btys ← bufs.mapM fun (_, τ) => tyTerm τ
    let body ← anfSeq body
    let mut bodyT ← elabBody sc outTy body (seqItems body).toList
    for (_, e) in prelude.reverse do
      bodyT ← `(NumLean.KernelLang.Body.letMut $e $bodyT)
    `(({ sig := { params := [$ptys,*], bufs := [$btys,*] }, body := $bodyT } : NumLean.KernelLang.ElemKernel $(← tyTerm outTy)))
  | _ => Macro.throwUnsupported

open Elab in
/-- The body of a kernel function as a statement: the statements of the body, then the results are written into
the destinations `dests` (locals of the caller, below the locals of the function). One result is assigned from its
expression; several (`return (e₁, e₂, …)`) are computed into locals of their own first and then assigned in order,
so that a destination that is also an argument does not change a later result. -/
partial def Elab.elabFnBody (sc : Scope) (outs : Array MTy) (dests : Array Term) (ref : Syntax) :
    List (TSyntax `kstmt) → KM Term
  | [] => Macro.throwErrorAt ref "the implementation must end with 'return e'"
  | s :: rest =>
    match s with
    | `(kstmt| return ($e, $es,*)) => do
      unless rest.isEmpty do Macro.throwErrorAt s "'return' must be the last statement"
      let es := #[e] ++ es.getElems
      unless es.size == outs.size do
        Macro.throwErrorAt s s!"the function has {outs.size} result(s), this returns {es.size}"
      let k := es.size
      let mut sc' := sc
      let mut vals : Array Term := #[]
      for (e, τ) in es.zip outs do
        vals := vals.push (← elabChecked sc' e τ)
        sc' := { sc' with locals := sc'.locals.push (Name.mkSimple s!"_ret{vals.size}", τ, false),
                          localIds := sc'.localIds.push 0 }
      let mut asg : Term ← `(NumLean.KernelLang.Stmt.skip)
      for j in [0:k] do
        let a ← `(NumLean.KernelLang.Stmt.assign $(← thereN sc'.locals.size dests[k - 1 - j]!)
          (NumLean.KernelLang.Expr.var $(← varTerm j)))
        asg ← if j == 0 then pure a else `(NumLean.KernelLang.Stmt.seq $a $asg)
      let mut out := asg
      for j in [0:k] do
        out ← `(NumLean.KernelLang.Stmt.letMut $(vals[k - 1 - j]!) $out)
      return out
    | `(kstmt| return $e) => do
      unless rest.isEmpty do Macro.throwErrorAt s "'return' must be the last statement"
      unless outs.size == 1 do
        Macro.throwErrorAt s s!"the function has {outs.size} results: return them as a tuple, return (e₁, …)"
      `(NumLean.KernelLang.Stmt.assign $(← thereN sc.locals.size dests[0]!) $(← elabChecked sc e outs[0]!))
    -- the last statement a staged conditional: each branch ends in `return`
    | `(kstmt| if% $c then $t $[else $e?]?) => do
      if rest.isEmpty then
        let some e := e? | Macro.throwErrorAt s "the implementation must end with 'return e': a last 'if%' needs an 'else'"
        let t' ← Elab.elabFnBody sc outs dests s (seqItems t).toList
        let e' ← Elab.elabFnBody sc outs dests s (seqItems e).toList
        `((if $c then $t' else $e' : NumLean.KernelLang.Stmt _ _))
      else `(NumLean.KernelLang.Stmt.seq $(← elabStmt sc s) $(← Elab.elabFnBody sc outs dests s rest))
    | `(kstmt| kcall% $r:ident := $f:ident($as,*)) => do
      let (sc', call) ← elabCall sc r f as.getElems
      `(NumLean.KernelLang.Stmt.letMut (NumLean.KernelLang.Expr.zeroOf _)
          (NumLean.KernelLang.Stmt.seq $call $(← elabFnBody sc' outs dests s rest)))
    | `(kstmt| kproc% ($rs,*) := $f:ident[$bs,*]($as,*)) => do
      let (sc', call) ← elabProcCall sc rs.getElems f bs.getElems as.getElems
      declareN rs.getElems.size (← `(NumLean.KernelLang.Stmt.seq $call $(← elabFnBody sc' outs dests s rest)))
    | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e
      `(NumLean.KernelLang.Stmt.letMut $e' $(← elabFnBody sc' outs dests s rest))
    | `(kstmt| let $x:ident $[: $ty?]? := $e) => do
      let (sc', e') ← elabLet sc x ty? e false
      `(NumLean.KernelLang.Stmt.letMut $e' $(← elabFnBody sc' outs dests s rest))
    | _ => do `(NumLean.KernelLang.Stmt.seq $(← elabStmt sc s) $(← elabFnBody sc outs dests s rest))

/-- The term `t` of a bracket `[t]` in the syntax `s`: the node after the atom `[` (in `s` or a child of it). -/
partial def Elab.bracketTerm? (s : Syntax) : Option Syntax :=
  let args := s.getArgs
  match args.findIdx? (fun a => a.isAtom && a.getAtomVal == "[") with
  | some i => args[i + 1]?
  | none => args.findSome? Elab.bracketTerm?

/-- `t.tail.….tail.head` with `i` tails: the variable number `i` of a `VarList`. -/
def Elab.varListAt (t : Term) (i : Nat) : MacroM Term := do
  let mut out := t
  for _ in [0:i] do out ← `(($out).tail)
  `(($out).head)

/-- `t.2.….2.1` with `i` seconds: the entry number `i` of a nested tuple (`Env`, `Bufs`). -/
def Elab.tupleAt (t : Term) (i : Nat) : MacroM Term := do
  let mut out := t
  for _ in [0:i] do out ← `(($out).2)
  `(($out).1)

/-- The binders of the definition from the static parameters `{x : t}` and `[t]` of a `kernel_fn`. -/
def Elab.staticBinders (sbs : Array Syntax) : MacroM (Array (TSyntax ``Lean.Parser.Term.bracketedBinder)) :=
  sbs.mapM fun b =>
    match (⟨b⟩ : TSyntax ``kfnStatic) with
    | `(kfnStatic| {$xs* : $ty}) => `(bracketedBinder| {$xs* : $ty})
    | _ =>
      -- an instance `[t]` (not matched by a quotation: `[$t]` would read as a list of buffers)
      match Elab.bracketTerm? b with
      | some t => `(bracketedBinder| [$(⟨t⟩)])
      | none => Macro.throwUnsupported

open Elab in
/-- The Lean function that `kernel_expr% (x : τ) … : σ => e` is: `fun (x : Expr S Γ τ) … => e'`, at the signature
and locals `sig?` (from the expected type), or `fun {S Γ} (x : Expr S Γ τ) … => e'` without them. -/
def expandKernelExpr (stx : Syntax) (sig? : Option (Term × Term)) : KM Term :=
  match stx with
  | `(kernel_expr% $ps:kparam* : $ret:kty => $e:kexpr) => do
    let mut args : Array (Ident × MTy) := #[]
    for p in ps do
      match p with
      | `(kparam| ($xs* : $ty)) =>
        let τ ← parseTy ty
        for x in xs do args := args.push (x, τ)
      | _ => Macro.throwUnsupported
    if ← callsKFun e then
      Macro.throwErrorAt e "'kernel_expr%' is an expression: it cannot call a kernel function (a call is a \
        statement); call it in the kernel and pass its value"
    let S : Term := ⟨mkIdent (← MonadQuotation.addMacroScope `S)⟩
    let Γ : Term := ⟨mkIdent (← MonadQuotation.addMacroScope `Γ)⟩
    let (S, Γ) := sig?.getD (S, Γ)
    let mut sc : Scope := {}
    for (x, τ) in args do
      sc := { sc with exprArgs := sc.exprArgs.push (x.getId, ← `($x), τ) }
    let σ ← parseTy ret
    let body ← elabChecked sc e σ
    let mut out : Term ← `(($body : NumLean.KernelLang.Expr $S $Γ $(← tyTerm σ)))
    for (x, τ) in args.reverse do
      out ← `(fun ($x : NumLean.KernelLang.Expr $S $Γ $(← tyTerm τ)) => $out)
    if sig?.isSome then return out
    `(fun {$(⟨S⟩) : NumLean.KernelLang.Sig} {$(⟨Γ⟩) : List NumLean.KernelLang.Ty} => $out)
  | _ => Macro.throwUnsupported

open Elab in
/-- The definition that `kernel_fn` declares: a `KFun` (arguments and one result), or a `KProc` when the header has
buffer arguments or the result is a tuple. -/
def expandKernelFn (stx : Syntax) : KM Syntax :=
  match stx with
  | `($[$doc?:docComment]? kernel_fn $name:ident $sbs:kfnStatic* $[$kbs?:kfnBufs]? $ps:kparam* : $ret:kfnRet
      $[$atM?:kfnAt]? where
      $f1:kfnField $spec:term
      $f2:kfnField $body:kseq
      $f3:kfnField $proof:term) => do
    -- the static parameters are the binders of the definition
    let bs ← staticBinders (sbs.map (·.raw))
    let fieldName (f : TSyntax ``kfnField) : MacroM Name :=
      match f with
      | `(kfnField| $x:ident :=) => pure x.getId
      | _ => Macro.throwUnsupported
    unless (← fieldName f1) == `spec && (← fieldName f2) == `impl && (← fieldName f3) == `correct do
      Macro.throwErrorAt stx "the fields of a kernel function are 'spec', 'impl' and 'correct', in this order"
    -- the buffer arguments
    let mut bufArgs : Array (Ident × MTy) := #[]
    if let some kbs := kbs? then
      match kbs with
      | `(kfnBufs| [$items,*]) =>
        for b in items.getElems do
          match b with
          | `(kbuf| $x:ident $[: $ty?]?) =>
            let τ ← match ty? with
              | some ty => parseTy ty
              | none => pure MTy.real
            match τ with
            | .real | .vec _ | .mat _ _ | .int | .uint _ => pure ()
            | τ => Macro.throwErrorAt b s!"a buffer of {tyName τ} is not supported"
            bufArgs := bufArgs.push (x, τ)
          | _ => Macro.throwErrorAt b "a buffer argument of a kernel function is 'u' or 'u : ty'"
      | _ => Macro.throwUnsupported
    let mut args : Array (Ident × MTy) := #[]
    for p in ps do
      match p with
      | `(kparam| ($xs* : $ty)) =>
        let τ ← parseTy ty
        for x in xs do args := args.push (x, τ)
      | _ => Macro.throwUnsupported
    let outs : Array MTy ← match ret with
      | `(kfnRet| ($t, $ts,*)) => (#[t] ++ ts.getElems).mapM fun t => parseTy t
      | `(kfnRet| $t:kty) => do pure #[← parseTy t]
      | _ => Macro.throwUnsupported
    -- at a model: a `KProcM` (`Kernel/ModelProc.lean`), with the results as a tuple as for a `KProc`
    let atModel ← match atM? with
      | some a => match a with
        | `(kfnAt| at $m:ident) => do
          unless m.getId == `RealModelOps || m.getId == `NumLean.RealModelOps do
            Macro.throwErrorAt m "a kernel function is specified at every model ('kernel_fn … where') or at the \
              models RealModelOps ('kernel_fn … at RealModelOps where')"
          pure true
        | _ => Macro.throwUnsupported
      | none => pure false
    let isProc := atModel || !bufArgs.isEmpty || outs.size != 1
    let tys ← args.mapM fun (_, τ) => tyTerm τ
    let btys ← bufArgs.mapM fun (_, τ) => tyTerm τ
    let otys ← outs.mapM fun τ => tyTerm τ
    -- the tuples are hygienic: an argument may be named `xs`, `bs`, `ds` or `d`
    let xs := mkIdent (← MonadQuotation.addMacroScope `xs)
    let bsI := mkIdent (← MonadQuotation.addMacroScope `bs)
    let ds := mkIdent (← MonadQuotation.addMacroScope `ds)
    let d := mkIdent (← MonadQuotation.addMacroScope `d)
    -- in the implementation the arguments are locals of the caller, and the buffers buffers of its signature
    let mut sc : Scope := {}
    for (x, τ) in args do
      sc := { sc with fnArgs := sc.fnArgs.push (x.getId, ← `($x), τ) }
    for (u, τ) in bufArgs do
      sc := { sc with bufs := sc.bufs.push (u.getId, τ), bufTerms := sc.bufTerms.push (← `($u)) }
    let body ← anfSeq body
    let dests : Array Term ← if isProc then (Array.range outs.size).mapM fun i => varListAt ds i else pure #[← `($d)]
    let implBody ← elabFnBody sc outs dests body (seqItems body).toList
    let mut impl : Term := implBody
    let mut specT : Term := spec
    -- the specification of a procedure is the tuple of its results, ending in `()`
    if isProc then
      let R := mkIdent `R
      let mut prodT : Term ← `(NumLean.KernelLang.Ty.denote $R $(otys.back!))
      for t in otys.pop.reverse do
        prodT ← `(NumLean.KernelLang.Ty.denote $R $t × $prodT)
      let p := mkIdent (← MonadQuotation.addMacroScope `p)
      let mut res : Term ← `(())
      for j in [0:outs.size] do
        let k := outs.size - 1 - j
        let mut proj : Term ← `($p)
        for _ in [0:k] do proj ← `(($proj).2)
        if k + 1 < outs.size then proj ← `(($proj).1)
        res ← `(($proj, $res))
      specT ← `(let $p : $prodT := $specT; $res)
    -- the specification at the arguments, before they are read off the tuples
    let specAt := specT
    for ((x, _), i) in args.zipIdx.reverse do
      if isProc then
        impl ← `(let $x := $(← varListAt xs i); $impl)
      else
        impl ← `(let $x := $(← tupleAt xs i); $impl)
      specT ← `(let $x := $(← tupleAt xs i); $specT)
    let bv := mkIdent (← MonadQuotation.addMacroScope `bv)
    for ((u, _), i) in bufArgs.zipIdx.reverse do
      impl ← `(let $u := $(← varListAt bsI i); $impl)
      specT ← `(let $u := $(← tupleAt bv i); $specT)
    let nameStr : Term := Syntax.mkStrLit name.getId.toString
    let Rs := mkIdent `Rs
    -- `KProcM` and `RealModelOps` are above this file (`Kernel/ModelProc.lean`, `Kernel/Model.lean`): their names,
    -- resolved where the function is written
    let kprocM := mkCIdent `NumLean.KernelLang.KProcM
    let modelOps := mkCIdent `NumLean.RealModelOps
    let defnModel ← `($[$doc?:docComment]? def $name $bs* :
        $kprocM [$btys,*] [$tys,*] [$otys,*] :=
      { name := $nameStr
        spec := fun {$(mkIdent `R) $Rs : Type} [$modelOps $(mkIdent `R) $Rs] $bv $xs => $specT
        impl := fun $bsI $xs $ds => $impl
        correct := $proof })
    let defnProc ← `($[$doc?:docComment]? def $name $bs* :
        NumLean.KernelLang.KProc [$btys,*] [$tys,*] [$otys,*] :=
      { name := $nameStr
        spec := fun {$(mkIdent `R) : Type} [NumLean.ROps $(mkIdent `R)]
          {$(mkIdent `Rt) : {r : NumLean.Tensor.Rank} → NumLean.Tensor.Shape r → Type}
          [NumLean.SmallTensorOps $(mkIdent `R) $(mkIdent `Rt)] $bv $xs => $specT
        impl := fun $bsI $xs $ds => $impl
        correct := $proof })
    let defnFn ← `($[$doc?:docComment]? def $name $bs* : NumLean.KernelLang.KFun [$tys,*] $(otys[0]!) :=
      { name := $nameStr
        spec := fun $xs => $specT
        impl := fun $xs $d => $impl
        correct := $proof })
    let defn := if atModel then defnModel else if isProc then defnProc else defnFn
    -- the specification at a tuple of arguments, for `simp only [kernel_eval]` (the model is named `R`, as in
    -- the field `spec`, so that the specification may name it). The tuple is not indexed: its type
    -- `Ty.denote R τ × …` is a reducible match, which `simp` keys as the matcher in the lemma but reduces in the
    -- goal, so an indexed tuple never matches.
    let R := mkIdent `R
    let Rt := mkIdent `Rt
    let mut tuple : Term ← `(())
    for (x, _) in args.reverse do
      tuple ← `(($x, $tuple))
    let mut btuple : Term ← `(())
    for (u, _) in bufArgs.reverse do
      btuple ← `(($u, $btuple))
    let mut argBs : Array (TSyntax ``Lean.Parser.Term.bracketedBinder) := #[]
    for ((u, _), ty) in bufArgs.zip btys do
      argBs := argBs.push (← `(bracketedBinder| ($u : NumLean.KernelLang.BufView $R $ty)))
    for ((x, _), ty) in args.zip tys do
      argBs := argBs.push (← `(bracketedBinder| ($x : NumLean.KernelLang.Ty.denote $R $ty)))
    -- an argument or a static binder named `R` or `Rt` would shadow the model in the statement (or be shadowed by
    -- it): then no `spec_apply` (`simp only [f.spec]` or `rw` with `rfl` does the same)
    -- the names of the model of `spec_apply`: `R`, `Rt`, and `Rs` at `RealModelOps`
    let isModelName (n : Name) : Bool := n == `R || n == `Rt || (atModel && n == `Rs)
    let staticNamesModel := bs.any fun b =>
      (b.raw.find? fun s => s.isIdent && isModelName s.getId.eraseMacroScopes).isSome
    if args.any (fun (x, _) => isModelName x.getId) || bufArgs.any (fun (u, _) => isModelName u.getId) ||
        staticNamesModel then
      return mkNullNode #[defn]
    let applyName := mkIdentFrom name (name.getId ++ `spec_apply)
    -- the function at its static parameters, named: a function argument `{p : KFun …}` is not found by unification
    let mut namedArgs : Array (TSyntax ``Lean.Parser.Term.namedArgument) := #[]
    for b in sbs do
      if let `(kfnStatic| {$xs* : $_}) := b then
        for x in xs do
          if x.raw.isIdent then
            let xi : Ident := ⟨x.raw⟩
            namedArgs := namedArgs.push (← `(Lean.Parser.Term.namedArgument| ($xi:ident := $xi)))
    let fnApp : Term := if namedArgs.isEmpty then name else
      ⟨mkNode ``Lean.Parser.Term.app #[name, mkNullNode (namedArgs.map (·.raw))]⟩
    let thmProc ← `(command|
        @[kernel_eval] theorem $applyName $bs* {$R : Type} [NumLean.ROps $R]
        {$Rt : {r : NumLean.Tensor.Rank} → NumLean.Tensor.Shape r → Type} [NumLean.SmallTensorOps $R $Rt]
        $argBs* :
          ($fnApp).spec (R := $R) (no_index $btuple) (no_index $tuple) =
            ($specAt : NumLean.KernelLang.Env $R [$otys,*]) :=
        rfl)
    let thmModel ← `(command|
        @[kernel_eval] theorem $applyName $bs* {$R $Rs : Type} [$modelOps $R $Rs] $argBs* :
          ($fnApp).spec (R := $R) (no_index $btuple) (no_index $tuple) =
            ($specAt : NumLean.KernelLang.Env $R [$otys,*]) :=
        rfl)
    let thmFn ← `(command|
        @[kernel_eval] theorem $applyName $bs* {$R : Type} [NumLean.ROps $R]
        {$Rt : {r : NumLean.Tensor.Rank} → NumLean.Tensor.Shape r → Type} [NumLean.SmallTensorOps $R $Rt]
        $argBs* :
          ($fnApp).spec (R := $R) (no_index $tuple) = ($spec : NumLean.KernelLang.Ty.denote $R $(otys[0]!)) :=
        rfl)
    let thm := if atModel then thmModel else if isProc then thmProc else thmFn
    return mkNullNode #[defn, thm]
  | _ => Macro.throwUnsupported

open Lean.Elab Lean.Elab.Term Lean.Meta in
/-- The identifiers that are called in the kernel notation of `stx`. -/
partial def Elab.callHeads (stx : Syntax) (acc : Array Ident := #[]) : Array Ident :=
  match stx with
  | .node _ _ args =>
    let acc := match (⟨stx⟩ : TSyntax `kexpr) with
      | `(kexpr| $f:ident($_,*)) => acc.push f
      | _ => acc
    args.foldl (fun acc a => Elab.callHeads a acc) acc
  | _ => acc

open Lean.Elab Lean.Elab.Term Lean.Meta in
/-- The kind of a kernel type `τ : Ty` (the dimensions are left as holes: Lean finds them when it elaborates the
IR); `none` for a type the notation does not name. -/
def Elab.tyKind (τ : Lean.Expr) : MetaM (Option Elab.MTy) := do
  let hole : Term ← `(_)
  let ret ← whnf τ
  match ret.getAppFn.constName? with
  | some ``NumLean.KernelLang.Ty.real => pure (some .real)
  | some ``NumLean.KernelLang.Ty.int => pure (some .int)
  | some ``NumLean.KernelLang.Ty.bool => pure (some .bool)
  | some ``NumLean.KernelLang.Ty.iarr => do
    let sh ← whnf ret.appArg!
    match sh.getAppFn.constName? with
    | some ``NumLean.HTuple.leaf => pure (some (.ivec hole))
    | _ => pure none
  | some ``NumLean.KernelLang.Ty.uint => do
    let b ← whnf ret.appArg!
    if b.isConstOf ``Bool.true then pure (some (.uint true))
    else if b.isConstOf ``Bool.false then pure (some (.uint false))
    else pure none
  | some ``NumLean.KernelLang.Ty.arr => do
    let sh ← whnf ret.appArg!
    match sh.getAppFn.constName? with
    | some ``NumLean.HTuple.leaf => pure (some (.vec hole))
    | some ``NumLean.HTuple.prod => pure (some (.mat hole hole))
    | _ => pure none
  | _ => pure none

open Lean.Elab Lean.Elab.Term Lean.Meta in
/-- The elements of a list of types `ts : List Ty`, when its spine reduces to `[]` and `::`. -/
partial def Elab.tyList? (ts : Lean.Expr) : MetaM (Option (Array Lean.Expr)) := do
  let ts ← whnf ts
  if ts.isAppOfArity ``List.nil 1 then return some #[]
  if ts.isAppOfArity ``List.cons 3 then
    let some rest ← Elab.tyList? ts.appArg! | return none
    return some (#[ts.appFn!.appArg!] ++ rest)
  return none

/-- What `Elab.fnTable` finds: the functions and primitives (`KInfo.fns`), their declarations (`KInfo.fnDecls`)
and the kernel procedures (`KInfo.procs`), and the calls of procedures specified at a model (`KProcM`), which only
another such procedure may make. -/
structure Elab.FnTable where
  fns : Array (Name × Bool × Elab.MTy × Term) := #[]
  decls : Array (Name × Name) := #[]
  procs : Array (Name × Nat × Array Elab.MTy × Term) := #[]
  modelCalls : Array Ident := #[]

open Lean.Elab Lean.Elab.Term Lean.Meta in
/-- The functions that the kernel notation of `stx` calls and that are Lean values in scope: for `f : Prim args
ret` or `f : KFun args ret`, whether it is a primitive, and the kind of `ret`; for `f : KProc bufs args rets`
(`IR/KProc.lean`), the number of buffers and the kinds of the results. Names that are not such values are left
out (the macro reports them). -/
def Elab.fnTable (stx : Syntax) : TermElabM Elab.FnTable := do
  let mut out : Elab.FnTable := {}
  for f in Elab.callHeads stx do
    if out.fns.any (·.1 == f.getId) || out.procs.any (·.1 == f.getId) then continue
    if let .str .anonymous fn := f.getId then
      if Elab.builtinNames.contains fn then continue
    -- the name as written, then in the library namespace
    let lib : Ident := mkIdentFrom f (`NumLean.KernelLang.KFun ++ f.getId)
    let look (g : Ident) :
        TermElabM (Option (Sum (Bool × Elab.MTy) (Nat × Array Elab.MTy × Bool) × Option Name)) := do
      try
        -- a lookup only: it must leave no information for the editor (the name as written may be another Lean
        -- function, such as NumLean's `transpose`, and go-to-definition would lead there)
        withoutModifyingState <| withEnableInfoTree false do
          let e ← elabTerm g none
          let t ← whnf (← instantiateMVars (← inferType e))
          let decl := e.getAppFn.constName?
          -- a `KProcM` (`Kernel/ModelProc.lean`, above this file: named by its name) is called as a `KProc`
          if t.getAppFn.isConstOf ``NumLean.KernelLang.KProc ||
              t.getAppFn.isConstOf `NumLean.KernelLang.KProcM then
            let some bufs ← Elab.tyList? t.getAppArgs[0]! | return none
            let some rets ← Elab.tyList? t.getAppArgs[2]! | return none
            let mut ks : Array Elab.MTy := #[]
            for r in rets do
              let some k ← Elab.tyKind r | return none
              ks := ks.push k
            return some (.inr (bufs.size, ks, !t.getAppFn.isConstOf ``NumLean.KernelLang.KProc), decl)
          let isPrim := t.getAppFn.isConstOf ``NumLean.KernelLang.Prim
          if !(isPrim || t.getAppFn.isConstOf ``NumLean.KernelLang.KFun) then return none
          let some kind ← Elab.tyKind t.getAppArgs[1]! | return none
          return some (.inl (isPrim, kind), decl)
      catch _ => pure none
    let mut r := (← look f).map fun x => (x, (f : Term))
    if r.isNone then r := (← look lib).map fun x => (x, (lib : Term))
    let lib2 : Ident := mkIdentFrom f (`NumLean.KernelLang.Lib ++ f.getId)
    if r.isNone then r := (← look lib2).map fun x => (x, (lib2 : Term))
    if let some ((what, decl?), callee) := r then
      match what with
      | .inl (isPrim, k) => out := { out with fns := out.fns.push (f.getId, isPrim, k, callee) }
      | .inr (nb, ks, atModel) =>
        out := { out with procs := out.procs.push (f.getId, nb, ks, callee) }
        if atModel then out := { out with modelCalls := out.modelCalls.push f }
      if let some decl := decl? then out := { out with decls := out.decls.push (f.getId, decl) }
  return out

open Lean.Elab Lean.Elab.Term Lean.Meta in
/-- The display type of a kernel type. -/
def Elab.hoverType : Elab.MTy → TermElabM Lean.Expr
  | .uint true => return mkConst ``Hover.u64
  | .uint false => return mkConst ``Hover.u32
  | .ivec n => return mkApp (mkConst ``Hover.ivec) (← elabTerm n (mkConst ``Nat))
  | .real => return mkConst ``Hover.real
  | .int => return mkConst ``Hover.int
  | .bool => return mkConst ``Hover.bool
  | .vec n => return mkApp (mkConst ``Hover.vec) (← elabTerm n (mkConst ``Nat))
  | .mat m n =>
    return mkApp2 (mkConst ``Hover.mat) (← elabTerm m (mkConst ``Nat)) (← elabTerm n (mkConst ``Nat))

open Lean.Elab Lean.Elab.Term Lean.Meta in
/-- Info nodes for the editor: every kernel variable is a local with its display type (so hover, go-to-definition,
find references and rename work), and every built-in name refers to its documented definition. The locals exist
only while the nodes are made; they do not occur in the kernel's term. -/
partial def Elab.addKernelInfo (info : Elab.KInfo) : TermElabM Unit :=
  go 0 #[]
where
  go (i : Nat) (fvs : Array Lean.Expr) : TermElabM Unit := do
    if h : i < info.binders.size then
      let (stx, n, τ, isBuf) := info.binders[i]
      let ty ← Elab.hoverType τ
      let ty := if isBuf then mkApp (mkConst ``Hover.buffer) ty else ty
      withLocalDeclD n ty fun fv => do
        addLocalVarInfo stx fv
        -- a parameter or a buffer is part of the signature: it counts as used
        if info.iface.contains i then addTermInfo' stx fv
        go (i + 1) (fvs.push fv)
    else
      for (stx, id) in info.uses do
        if let some fv := fvs[id]? then addTermInfo' stx fv
      for (stx, n) in info.builtins do
        addTermInfo' stx (← mkConstWithFreshMVarLevels n)

/-! ### Work-group programs -/

/-- A name of the work-group IR (`IR/Prog.lean`, which is defined after the notation): resolved where the
notation is used. -/
def Elab.wname (n : Name) : Ident := mkIdent (`KernelLang ++ n)


/-- Whether a statement list has a `syncgroup`, at any depth. -/
def Elab.hasSync (stx : Syntax) : Bool := (stx.find? (·.isOfKind ``ksync)).isSome

/-- Whether the statement `s` of a work-group program ends a step: a `syncgroup`, or a loop of the group or an `if%`
that holds one (these end the step before them, and their body is steps of its own). `Elab.elabW` and
`Elab.copyShared` find the steps by it. -/
def Elab.endsStep (s : TSyntax `kstmt) : Bool :=
  match s with
  | `(kstmt| syncgroup) => true
  | `(kstmt| for $_:ident in [$_ : $_] do $body) => Elab.hasSync body
  | `(kstmt| for% $_:ident in [$_:num : $_] do $body) => Elab.hasSync body
  | `(kstmt| if% $_ then $t $[else $e?]?) => Elab.hasSync t || (e?.map (Elab.hasSync ·)).getD false
  | _ => false

/-! ### Steps that read a shared array they store to

In a step every work item reads the shared arrays as they were when the step began (`Prog.step`); the generated
code stores at once. So a step that reads a shared array `a` it stores to, other than every work item at its own
entry `a[lid]`, is written as two steps: the group copies `a` into a shared array `_prev_a` of its own
(`for% p in group [0:n] do _prev_a[p] := a[p]`, then `syncgroup`), and the step reads the copy. The program means
what the author wrote (what the step reads is the copy, by the semantics of a step), and its steps are ones the code
generator compiles (`Prog.stepsOK`). The copy costs one store per entry and work-group, and one barrier. -/

/-- The name of the copy of the shared array `a`. -/
def Elab.prevName (a : Name) : Name := Name.mkSimple s!"_prev_{a}"

/-- The index lists of the loads of the shared array `a` in `stx`, at any depth (`vload(a, …)` counts as an index
that is not `lid`). -/
partial def Elab.loadIdxs (a : Name) (stx : Syntax) : Array (Array Syntax) :=
  let here : Array (Array Syntax) :=
    match (⟨stx⟩ : TSyntax `kexpr) with
    | `(kexpr| $x:ident[$idx,*]) => if x.getId == a then #[idx.getElems.map (·.raw)] else #[]
    | `(kexpr| $f:ident($as,*)) =>
      if f.getId == `vload then
        match as.getElems.toList.head? with
        | some e => match e with
          | `(kexpr| $x:ident) => if x.getId == a then #[#[Syntax.missing]] else #[]
          | _ => #[]
        | none => #[]
      else #[]
    | _ => #[]
  here ++ stx.getArgs.flatMap (Elab.loadIdxs a)

/-- The index lists of the stores to `a` in `stx`, at any depth. -/
partial def Elab.storeIdxs (a : Name) (stx : Syntax) : Array (Array Syntax) :=
  let here : Array (Array Syntax) :=
    match (⟨stx⟩ : TSyntax `kstmt) with
    | `(kstmt| $x:ident[$k] := $_) => if x.getId == a then #[#[k.raw]] else #[]
    | `(kstmt| $x:ident[$i, $j] := $_) => if x.getId == a then #[#[i.raw, j.raw]] else #[]
    | _ => #[]
  here ++ stx.getArgs.flatMap (Elab.storeIdxs a)

/-- The index list is `[lid]`. -/
def Elab.isLidIdx (idx : Array Syntax) : Bool :=
  match idx with
  | #[i] => match (⟨i⟩ : TSyntax `kexpr) with
    | `(kexpr| $x:ident) => x.getId == `lid
    | _ => false
  | _ => false

/-- `stx` with every load of `a` reading `b` instead; the stores to `a` stay. -/
partial def Elab.renameLoads (a b : Name) (stx : Syntax) : Syntax :=
  match stx with
  | .node info kind args =>
    let stx' := Syntax.node info kind (args.map (Elab.renameLoads a b))
    match (⟨stx'⟩ : TSyntax `kexpr) with
    | `(kexpr| $x:ident[$idx,*]) =>
      if x.getId == a then (Unhygienic.run `(kexpr| $(mkIdentFrom x b):ident[$idx,*])).raw else stx'
    | `(kexpr| $f:ident($as,*)) =>
      if f.getId == `vload then
        match as.getElems.toList with
        | e :: rest => match e with
          | `(kexpr| $x:ident) =>
            if x.getId == a then
              let e' : TSyntax `kexpr := Unhygienic.run `(kexpr| $(mkIdentFrom x b):ident)
              (Unhygienic.run `(kexpr| $f:ident($(⟨#[e'] ++ rest.toArray⟩),*))).raw
            else stx'
          | _ => stx'
        | [] => stx'
      else stx'
    | _ => stx'
  | s => s

/-- Whether the step `seg` needs a copy of the shared array `a`: it reads `a` and stores to it, and not every load
and store is at `[lid]`. -/
def Elab.needsCopy (a : Name) (seg : Array (TSyntax `kstmt)) : Bool :=
  let ls := seg.flatMap (Elab.loadIdxs a ·.raw)
  let ss := seg.flatMap (Elab.storeIdxs a ·.raw)
  !ls.isEmpty && !ss.isEmpty && !(ls.all Elab.isLidIdx && ss.all Elab.isLidIdx)

/-- **The copies of the shared arrays**: the statements of a work-group program with, before every step that reads a
shared array (of `shared`, with its size) it stores to (`Elab.needsCopy`), the copy of that array and a `syncgroup`,
and the loads of the step reading the copy. The steps are found as `Elab.elabW` finds them. The names of the arrays
copied are added to the state. -/
partial def Elab.copyShared (shared : Array (Name × Term)) (ss : List (TSyntax `kstmt)) :
    StateT (Array Name) MacroM (List (TSyntax `kstmt)) := do
  let isEnd := Elab.endsStep
  let inner (b : TSyntax ``kseq) : StateT (Array Name) MacroM (TSyntax ``kseq) := do
    let ss' := (← Elab.copyShared shared (Elab.seqItems b).toList).toArray
    `(kseq| $[$ss']*)
  match ss with
  | [] => return []
  | s :: rest =>
    if isEnd s then
      let s' ← match s with
        | `(kstmt| for $i:ident in [$lo : $hi] do $body) => do `(kstmt| for $i:ident in [$lo : $hi] do $(← inner body))
        | `(kstmt| for% $a:ident in [$z:num : $n] do $body) => do `(kstmt| for% $a:ident in [$z:num : $n] do $(← inner body))
        | `(kstmt| if% $c then $t $[else $e?]?) => do
          match e? with
          | some e => `(kstmt| if% $c then $(← inner t) else $(← inner e))
          | none => `(kstmt| if% $c then $(← inner t))
        | s => pure s
      return s' :: (← Elab.copyShared shared rest)
    let seg := (s :: rest).takeWhile (!isEnd ·)
    let after := (s :: rest).dropWhile (!isEnd ·)
    let mut pre : Array (TSyntax `kstmt) := #[]
    let mut seg' : Array (TSyntax `kstmt) := seg.toArray
    for (a, n) in shared do
      if Elab.needsCopy a seg.toArray then
        let a' := mkIdent a
        let b := mkIdent (Elab.prevName a)
        let p := mkIdent `_prev_p
        pre := pre.push (← `(kstmt| for% $p:ident in group [0 : $n] do $b:ident[$p:ident] := $a':ident[$p:ident]))
        seg' := seg'.map fun t => ⟨Elab.renameLoads a (Elab.prevName a) t.raw⟩
        unless (← get).contains a do modify (·.push a)
    if !pre.isEmpty then pre := pre.push (← `(kstmt| syncgroup))
    return pre.toList ++ seg'.toList ++ (← Elab.copyShared shared after)

open Elab in
/-- The synchronised statements of a work-group program. `sc` is the scope of the code of a work item (its locals
are the private variables), `usc` the scope of a uniform expression. -/
partial def Elab.elabW (sc usc : Scope) : List (TSyntax `kstmt) → KM Term
  | [] => `($(wname `Prog.skip))
  | s :: rest =>
    match s with
    | `(kstmt| syncgroup) => elabW sc usc rest
    | `(kstmt| for $i:ident in [$lo : $hi] do $body) =>
      if hasSync body then do
        -- a loop of the whole group: uniform bounds, the counter is a parameter of the code inside
        for b in [lo, hi] do
          if ← callsKFun b then
            Macro.throwErrorAt b "a bound of a loop of the whole group cannot call a kernel function: it is \
              computed outside the steps, by no work item"
        let lo' ← elabChecked usc lo .int
        let hi' ← elabChecked usc hi .int
        let id ← newBinder i i.getId .int
        let sc' := { sc with params := sc.params.insertIdx! 1 (i.getId, .int), paramIds := sc.paramIds.insertIdx! 1 id }
        let usc' := { usc with params := usc.params.insertIdx! 0 (i.getId, .int), paramIds := usc.paramIds.insertIdx! 0 id }
        let body' ← elabW sc' usc' (seqItems body).toList
        let rest' ← elabW sc usc rest
        `($(wname `Prog.seq) ($(wname `Prog.forRange) $lo' $hi' $body') $rest')
      else step sc usc (s :: rest)
    | `(kstmt| if $_ then $t $[else $e?]?) =>
      if hasSync t || (e?.map (hasSync ·)).getD false then
        Macro.throwErrorAt s "'syncgroup' under a condition: a step ends for the whole group, not for some work items"
      else step sc usc (s :: rest)
    | `(kstmt| if% $c then $t $[else $e?]?) =>
      if hasSync t || (e?.map (hasSync ·)).getD false then do
        -- a staged conditional around steps: the steps of one branch, chosen when the kernel is built
        let t' ← elabW sc usc (seqItems t).toList
        let e' ← match e? with
          | some e => elabW sc usc (seqItems e).toList
          | none => `($(wname `Prog.skip))
        let rest' ← elabW sc usc rest
        `($(wname `Prog.seq) (if $c then $t' else $e') $rest')
      else step sc usc (s :: rest)
    | `(kstmt| for% $a:ident in [$z:num : $n] do $body) =>
      if hasSync body then do
        -- a staged loop of the whole group: its iterations one after the other, the counter known when the
        -- kernel is built
        unless z.getNat == 0 do Macro.throwErrorAt z "a staged loop starts at 0: for% a in [0:d] do …"
        let id ← newBinder a a.getId .int
        let sc' := { sc with staged := sc.staged.push (a.getId, a, id) }
        let usc' := { usc with staged := usc.staged.push (a.getId, a, id) }
        let body' ← elabW sc' usc' (seqItems body).toList
        let rest' ← elabW sc usc rest
        `($(wname `Prog.seq) ($(wname `Prog.seqOf) (List.ofFn fun ($a : Fin $n) => $body')) $rest')
      else step sc usc (s :: rest)
    | _ => step sc usc (s :: rest)
where
  /-- One step: the statements up to the next one that ends a step (`Elab.endsStep`: a `syncgroup`, or a loop of the
  group or an `if%` that holds one). Its declarations become private variables, declared before the step (so that
  they live on after it) and assigned where they are written. -/
  step (sc usc : Scope) (ss : List (TSyntax `kstmt)) : KM Term := do
    let isEnd := Elab.endsStep
    let seg := ss.takeWhile (!isEnd ·)
    let rest := ss.dropWhile (!isEnd ·)
    let letOf (s : TSyntax `kstmt) : Option (Ident × Option (TSyntax `kty) × TSyntax `kexpr × Bool) :=
      match s with
      | `(kstmt| let mut $x:ident $[: $ty?]? := $e) => some (x, ty?, e, true)
      | `(kstmt| let $x:ident $[: $ty?]? := $e) => some (x, ty?, e, false)
      | _ => none
    -- the types of the declarations, in order (a throwaway elaboration: nothing is recorded)
    let saved ← get
    let mut scT := sc
    let mut tys : Array MTy := #[]
    for s in seg do
      if let some (x, ty?, e, isMut) := letOf s then
        if ← callsKFun e then
          -- the value calls kernel functions: its type in the scope of the temporaries of the calls
          let (e2, pre) ← (anfExpr e).run #[]
          let (sc', _) ← elabLet (← preScope scT pre.toList) x ty? e2 isMut
          let τ := sc'.locals.back!.2.1
          scT := { scT with locals := scT.locals.push (x.getId, τ, isMut), localIds := scT.localIds.push (← newBinder x x.getId τ) }
          tys := tys.push τ
        else
          let (sc', _) ← elabLet scT x ty? e isMut
          scT := sc'
          tys := tys.push sc'.locals.back!.2.1
    set saved
    -- all of them are locals of the step from its beginning, hidden until their declaration is reached
    let n := tys.size
    let mut scAll := sc
    for k in [0:n] do
      scAll := { scAll with locals := scAll.locals.push (Name.mkSimple s!"_undeclared_{k}", tys[k]!, false),
                            localIds := scAll.localIds.push 0 }
    let base := sc.locals.size
    let mut cur := scAll
    let mut stmts : Array Term := #[]
    let mut run : Array (TSyntax `kstmt) := #[]
    let mut k := 0
    for s in seg do
      match letOf s with
      | some (x, _, e, isMut) =>
        unless run.isEmpty do
          stmts := stmts.push (← elabStmts cur run.toList)
          run := #[]
        let ty := tys[k]!
        let slot := n - 1 - k
        let cur0 := cur
        -- a value that calls kernel functions: the calls are statements of a block that ends with the assignment
        let (e2, pre) ← if ← callsKFun e then (anfExpr e).run #[] else pure (e, #[])
        let asg ← elabPre cur0 (fun sc' => do
          let e' ← elabChecked sc' e2 ty
          `(NumLean.KernelLang.Stmt.assign $(← varTerm (slot + (sc'.locals.size - cur0.locals.size))) $e'))
          pre.toList
        let id ← newBinder x x.getId tys[k]!
        cur := { cur with locals := cur.locals.set! (base + k) (x.getId, tys[k]!, isMut),
                          localIds := cur.localIds.set! (base + k) id }
        stmts := stmts.push asg
        k := k + 1
      | none =>
        if ← callsKFun s then
          -- a statement that calls kernel functions: the calls in front of it are statements of a block that
          -- ends with it (the calls inside the bodies of its loops and branches are statements there)
          let (s', pre) ← (anfStmt s).run #[]
          if pre.isEmpty then run := run.push s'
          else
            unless run.isEmpty do
              stmts := stmts.push (← elabStmts cur run.toList)
              run := #[]
            stmts := stmts.push (← elabPre cur (fun sc' => elabStmts sc' [s']) pre.toList)
        else run := run.push s
    unless run.isEmpty do stmts := stmts.push (← elabStmts cur run.toList)
    let mut stepT : Term ← `(NumLean.KernelLang.Stmt.skip)
    for t in stmts.reverse do
      stepT ← if t == stmts.back! then pure t else `(NumLean.KernelLang.Stmt.seq $t $stepT)
    let restT ← Elab.elabW cur usc rest
    let mut out : Term ← `($(wname `Prog.seq) ($(wname `Prog.step) $stepT) $restT)
    -- the innermost declaration is the last one; each at its type (a `real[d]` that only components are
    -- written to has no other term that fixes `d`)
    for l in [0:n] do
      out ← `($(wname `Prog.letMut) (NumLean.KernelLang.Expr.zeroOf $(← tyTerm tys[n - 1 - l]!)) $out)
    return out

open Elab in
/-- The IR term of a work-group program with the axes `axes` (the name of the local index and the extent), with
what the editor needs. -/
def expandWorkgroupCore (l : Syntax) (ps : Array (TSyntax ``kparam)) (bs : Array (TSyntax ``kbuf))
    (os : Array Ident) (shs : Array (TSyntax ``kshared)) (axes : Array (Ident × Term)) (gs? : Option (Array Ident))
    (body : TSyntax ``kseq) : KM Term := do
  let r := axes.size
  unless 1 ≤ r && r ≤ 3 do Macro.throwErrorAt l "a work-group has one, two or three axes"
  -- relations in the header become their two buffers, and the loops over relations and grids ordinary statements
  let rels := Elab.relBufs bs
  let bs ← Elab.expandRelBufs bs
  let body : TSyntax ``kseq := ⟨← Elab.desugarRelLoops rels body⟩
  let gnames : Array Ident := match gs? with
    | some gs => gs
    | none => (Array.range r).map fun j => mkIdentFrom l (Name.mkSimple s!"_grp{j}")
  unless gnames.size == r do
    Macro.throwErrorAt l s!"the grid of groups has the axes of the work-group: {r} names after 'groups'"
  let (params, paramIds) ← parseParams ps
  let decls ← parseBufs bs params "an input of a work-group program is 'x', 'x : ty', 'x[my, mx]' or 'r : rel[s]'"
    fun _ _ => pure ()
  let bufs := decls.bufs
  let bufIds := decls.bufIds
  let bufRanks := decls.bufRanks
  let dimNames := decls.dimNames
  let mut outs : Array (Name × MTy) := #[]
  let mut outIds : Array Nat := #[]
  for o in os do
    outs := outs.push (o.getId, .real)
    let id ← newBinder o o.getId .real true
    modify fun s => { s with iface := s.iface.push id }
    outIds := outIds.push id
  -- a step that reads a shared array it stores to reads a copy (`Elab.copyShared`): the copies are shared arrays too
  let shNames : Array (Name × Term) ← shs.filterMapM fun sh => match sh with
    | `(kshared| $x:ident[$n] $[: $_]?) => pure (some (x.getId, n))
    | _ => pure none
  let (bodyL, copied) ← liftM (m := KM) ((Elab.copyShared shNames (seqItems body).toList).run #[])
  let bodyA := bodyL.toArray
  let body : TSyntax ``kseq ← `(kseq| $[$bodyA]*)
  let mut shs := shs
  for a in copied do
    for sh in shs do
      if let `(kshared| $x:ident[$n] $[: $ty?]?) := sh then
        if x.getId == a then
          shs := shs.push (← `(kshared| $(mkIdentFrom x (Elab.prevName a)):ident[$n] $[: $ty?]?))
          break
  let mut shared : Array (Name × MTy) := #[]
  let mut sharedIds : Array Nat := #[]
  let mut sizes : Array Term := #[]
  for sh in shs do
    match sh with
    | `(kshared| $x:ident[$n] $[: $ty?]?) =>
      let τ ← match ty? with
        | some ty => parseTy ty
        | none => pure MTy.real
      match τ with
      | .real | .vec _ | .mat _ _ => pure ()
      | τ => Macro.throwErrorAt sh s!"a shared array of {tyName τ} is not supported: its elements are real, real[n] or real[m, n]"
      shared := shared.push (x.getId, τ)
      sizes := sizes.push n
      let id ← newBinder x x.getId τ true
      modify fun s => { s with iface := s.iface.push id }
      sharedIds := sharedIds.push id
    | _ => Macro.throwUnsupported
  -- the local index is a parameter of the code of a work item
  let lidId ← newBinder Syntax.missing `lid .int
  let grpId ← newBinder Syntax.missing `group .int
  modify fun s => { s with iface := s.iface.push lidId |>.push grpId }
  -- the position of the group in the launch: `group`, and its index along each axis of the grid of groups
  let mut launch : Array (Name × Term × Nat) := #[(`group, ← `(NumLean.KernelLang.Expr.gid), grpId)]
  for (g, j) in gnames.zipIdx do
    let id ← newBinder g g.getId .int
    modify fun s => { s with iface := s.iface.push id }
    launch := launch.push (g.getId, ← `(NumLean.KernelLang.Expr.gaxis $(quote r) $(quote j)), id)
  -- the local indices are the first private variables: the axis `0` is the innermost
  let mut lax : Array (Name × MTy × Bool) := #[]
  let mut laxIds : Array Nat := #[]
  for (x, _) in axes.reverse do
    let id ← newBinder x x.getId .int
    modify fun s => { s with iface := s.iface.push id }
    lax := lax.push (x.getId, .int, false)
    laxIds := laxIds.push id
  let lterms := axes.map (·.2)
  -- the extents of the inputs are names for `Expr.dim`: in the code of a work item the inputs come after the
  -- shared arrays, in a uniform expression they are the only buffers
  let mut dimsW : Array (Name × Term × Nat) := #[]
  let mut dimsU : Array (Name × Term × Nat) := #[]
  for (d, b, k) in dimNames do
    if launch.any (·.1 == d.getId) || lax.any (·.1 == d.getId) then
      Macro.throwErrorAt d s!"'{d.getId}' is declared twice"
    let id ← newBinder d d.getId .int
    modify fun s => { s with iface := s.iface.push id }
    dimsW := dimsW.push (d.getId, ← `(NumLean.KernelLang.Expr.dim $(← varTerm (shared.size + b)) $(quote k)), id)
    dimsU := dimsU.push (d.getId, ← `(NumLean.KernelLang.Expr.dim $(← varTerm b) $(quote k)), id)
  let sc : Scope :=
    { params := #[(`lid, .int)] ++ params, paramIds := #[lidId] ++ paramIds, launch := launch ++ dimsW
      locals := lax, localIds := laxIds, group := some (← `($(wname `axesSize) [$lterms,*]))
      bufs := shared ++ bufs, bufIds := sharedIds ++ bufIds, bufRanks := (shared.map fun _ => 1) ++ bufRanks
      outs := shared ++ outs, outIds := sharedIds ++ outIds }
  let usc : Scope :=
    { params := params, paramIds := paramIds, launch := launch ++ dimsU
      bufs := bufs, bufIds := bufIds, bufRanks := bufRanks }
  let ptys ← params.mapM fun (_, τ) => tyTerm τ
  let btys ← bufs.mapM fun (_, τ) => tyTerm τ
  let otys ← outs.mapM fun (_, τ) => tyTerm τ
  let stys ← shared.mapM fun (_, τ) => tyTerm τ
  let bodyT ← Elab.elabW sc usc (seqItems body).toList
  `(({ sig := { params := [$ptys,*], bufs := [$btys,*], outs := [$otys,*] }
       shared := [$stys,*], sharedSizes := [$sizes,*], groupAxes := [$lterms,*], body := $bodyT } : $(wname `Kernel)))

open Elab in
/-- The IR term of a work-group program, with what the editor needs. -/
def expandWorkgroup (stx : Syntax) : KM Term := do
  match stx with
  | `(kernel% $ps:kparam* [$bs,*] -> [$os,*] $[shared [$shs?,*]]? items [$axs,*] $[groups [$gs?,*]]? => $body:kseq) =>
    let axes ← axs.getElems.mapM fun a => match a with
      | `(kwaxis| $x:ident < $n) => pure (x, n)
      | _ => Macro.throwErrorAt a "an axis of a work-group is 'name < extent'"
    expandWorkgroupCore stx ps bs.getElems os.getElems ((shs?.map (·.getElems)).getD #[]) axes
      (gs?.map (·.getElems)) body
  | `(kernel% $ps:kparam* [$bs,*] -> [$os,*] $[shared [$shs?,*]]? items $l:term $[groups [$gs?,*]]? => $body:kseq) =>
    -- one axis without a name
    expandWorkgroupCore stx ps bs.getElems os.getElems ((shs?.map (·.getElems)).getD #[])
      #[(mkIdentFrom l `_lid0, l)] (gs?.map (·.getElems)) body
  | _ => Macro.throwUnsupported

end NumLean.KernelLang
