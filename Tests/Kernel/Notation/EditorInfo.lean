/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import Lean

/-!
# What the editor sees in a kernel (pinned)

The kernel below is parsed from text (so that its identifiers have positions) and elaborated; the info nodes the
elaborator records are listed in source order. They are what the Lean language server uses:

* a **binder** (a parameter, a buffer, a `let`, a loop variable) with its display type: hover, and the target of
  go-to-definition;
* a **use** of a variable, which refers to the same local as its binder: go-to-definition, find references,
  rename;
* a **built-in** name, which refers to its definition in `NumLean.KernelLang.Builtin`, shown with its signature over a model `R`.
-/

@[expose] public section

open Lean Elab Term Meta NumLean.KernelLang

namespace NumLean.Tests.KernelLang.EditorInfo

def src : String :=
  "(kernel% (a : real) (m : int) [x, p : real[3]] =>
  let v := p[gid] * a
  let mut s : real := 0
  for k in [0:m] do
    s := s + dot(v, v) * x[gid + k]
  return sqrt(s) : NumLean.KernelLang.ElemKernel .real)"

partial def collect : InfoTree → Array Info
  | .context _ t => collect t
  | .node i cs => cs.foldl (fun acc c => acc ++ collect c) #[i]
  | .hole _ => #[]

/-- The info nodes on identifiers that refer to a kernel variable or to a built-in, in source order. -/
def report : TermElabM (Array String) := do
  let stx ← match Parser.runParserCategory (← getEnv) `term src with
    | .ok s => pure s
    | .error e => throwError e
  let trees ← withEnableInfoTree true do
    let _ ← elabTerm stx none
    getInfoTrees
  let infos := trees.foldl (fun acc t => acc ++ collect t) #[]
  let mut rows : Array (Nat × String) := #[]
  -- a parameter or a buffer also has a use at its binder (so that it never counts as unused): the binder is shown
  let binderPos : Array Nat := infos.filterMap fun i =>
    match i with
    | .ofTermInfo ti => if ti.isBinder then ti.stx.getPos?.map (·.byteIdx) else none
    | _ => none
  for i in infos do
    if let .ofTermInfo ti := i then
      let some pos := ti.stx.getPos? | continue
      unless ti.stx.isIdent do continue
      let name := ti.stx.getId
      if ti.expr.isFVar && !ti.isBinder && binderPos.contains pos.byteIdx then continue
      if ti.expr.isFVar then
        let ty ← withLCtx ti.lctx {} do return toString (← ppExpr (← inferType ti.expr))
        rows := rows.push (pos.byteIdx, s!"{name} ({if ti.isBinder then "binder" else "use"}) : {ty}")
      else if let .const c _ := ti.expr then
        -- the core names lead to NumLean; the constructors of the IR (also below `NumLean`) are not reported
        if (`NumLean.KernelLang.Builtin).isPrefixOf c || (`NumLean.KernelLang.KFun).isPrefixOf c ||
            ((`NumLean).isPrefixOf c && !(`NumLean.KernelLang).isPrefixOf c) then
          let sig ← ppExpr (← inferType ti.expr)
          rows := rows.push (pos.byteIdx, s!"{name} (built-in) -> {c} : {sig}")
  return (rows.qsort fun a b => a.1 < b.1).map (·.2)

/--
info: a (binder) : Hover.real
m (binder) : Hover.int
x (binder) : Hover.buffer Hover.real
p (binder) : Hover.buffer (Hover.vec 3)
v (binder) : Hover.vec 3
p (use) : Hover.buffer (Hover.vec 3)
gid (built-in) -> NumLean.KernelLang.Builtin.gid : {R : Type} →
  {Rt : {r : Tensor.Rank} → Tensor.Shape r → Type} → [inst : SmallTensorOps R fun {r} => Rt] → {S : Sig} → Ctx R S → ℤ
a (use) : Hover.real
s (binder) : Hover.real
k (binder) : Hover.int
m (use) : Hover.int
s (use) : Hover.real
s (use) : Hover.real
dot (built-in) -> NumLean.SmallTensor.dot : {R : Type} →
  {Rs : {r : Tensor.Rank} → Tensor.Shape r → Type} →
    [inst : SmallTensorOps R fun {r} => Rs] → {n : ℕ} → [Add R] → [Mul R] → [Zero R] → R^⟦n⟧ → R^⟦n⟧ → R
v (use) : Hover.vec 3
v (use) : Hover.vec 3
x (use) : Hover.buffer Hover.real
gid (built-in) -> NumLean.KernelLang.Builtin.gid : {R : Type} →
  {Rt : {r : Tensor.Rank} → Tensor.Shape r → Type} → [inst : SmallTensorOps R fun {r} => Rt] → {S : Sig} → Ctx R S → ℤ
k (use) : Hover.int
sqrt (built-in) -> NumLean.ROps.sqrt : {R : Type ?u.14} → [self : ROps R] → R → R
s (use) : Hover.real
-/
#guard_msgs in
#eval show TermElabM Unit from do
  for r in (← report) do IO.println r

/-! A call of a kernel function refers to its declaration. -/

def srcCall : String :=
  "(kernel% [A : real[2, 2]] => return KFun.det(A[gid]) + 1.0 : NumLean.KernelLang.ElemKernel .real)"

/-- The built-in and function references of `srcCall`. -/
def reportCall : TermElabM (Array String) := do
  let stx ← match Parser.runParserCategory (← getEnv) `term srcCall with
    | .ok s => pure s
    | .error e => throwError e
  let trees ← withEnableInfoTree true do
    let _ ← elabTerm stx none
    getInfoTrees
  let infos := trees.foldl (fun acc t => acc ++ collect t) #[]
  let mut rows : Array String := #[]
  for i in infos do
    if let .ofTermInfo ti := i then
      if let .const c _ := ti.expr then
        if (`NumLean.KernelLang.KFun).isPrefixOf c && ti.stx.isIdent then
          let row := s!"{ti.stx.getId} -> {c}"
          unless rows.contains row do rows := rows.push row
  return rows

/-- info: KFun.det -> NumLean.KernelLang.KFun.det -/
#guard_msgs in
#eval show TermElabM Unit from do
  for r in (← reportCall) do IO.println r

/-! A library function whose name is also a Lean function in scope (`NumLean.Tensor.transpose` here) refers to
its `kernel_fn` declaration and to nothing else. -/

section
open NumLean NumLean.Tensor

/-- Every constant the editor is given at an identifier `name` of the kernel `src`. -/
def constsAt (src : String) (name : Name) : TermElabM (Array Name) := do
  let stx ← match Parser.runParserCategory (← getEnv) `term src with
    | .ok s => pure s
    | .error e => throwError e
  let trees ← withEnableInfoTree true do
    let _ ← elabTerm stx none
    getInfoTrees
  let infos := trees.foldl (fun acc t => acc ++ collect t) #[]
  let mut out : Array Name := #[]
  for i in infos do
    if let .ofTermInfo ti := i then
      if let .const c _ := ti.expr then
        if ti.stx.isIdent && ti.stx.getPos?.isSome && (ti.stx.getId == name || ti.stx.getId == `NumLean.KernelLang.KFun ++ name) then
          unless out.contains c do out := out.push c
  return out

/-- info: #[`NumLean.KernelLang.KFun.transpose] -/
#guard_msgs in
#eval constsAt "(kernel% [G : real[2, 3]] =>\n  let Gt := transpose(G[gid])\n  return Gt[0, 0] : NumLean.KernelLang.ElemKernel .real)" `transpose

/-- info: #[`NumLean.KernelLang.KFun.matmul] -/
#guard_msgs in
#eval constsAt "(kernel% [G : real[2, 2]] =>\n  let P := matmul(G[gid], transpose(G[gid]))\n  return P[0, 0] + det(matmul(P, P)) : NumLean.KernelLang.ElemKernel .real)" `matmul

/-- info: #[`NumLean.KernelLang.KFun.eye] -/
#guard_msgs in
#eval constsAt "(kernel% [G : real[2, 2]] =>\n  let r : real[2, 2] := G[gid] + eye() * 2.0\n  return r[0, 0] : NumLean.KernelLang.ElemKernel .real)" `eye

/-! The same inside the implementation of a `kernel_fn`. -/

open Lean.Elab.Command in
/-- The constants the editor is given at the identifiers `names` of the command `src`. -/
def cmdConsts (src : String) (names : List Name) : CommandElabM (Array (Name × Name)) := do
  let stx ← match Parser.runParserCategory (← getEnv) `command src with
    | .ok s => pure s
    | .error e => throwError e
  withEnableInfoTree true (elabCommand stx)
  let infos := (← getInfoTrees).foldl (fun acc t => acc ++ collect t) #[]
  let mut out : Array (Name × Name) := #[]
  for i in infos do
    if let .ofTermInfo ti := i then
      if let .const c _ := ti.expr then
        if ti.stx.isIdent && (ti.stx.getHeadInfo matches .original ..) && names.contains ti.stx.getId then
          unless out.contains (ti.stx.getId, c) do out := out.push (ti.stx.getId, c)
  return out

/--
info: [(transpose, NumLean.KernelLang.KFun.transpose),
 (matmul, NumLean.KernelLang.KFun.matmul),
 (det, NumLean.KernelLang.KFun.det)]
-/
#guard_msgs in
open Lean.Elab.Command in
run_cmd do
  let r ← cmdConsts "kernel_fn gramDet {m n : Nat} (A : real[m, n]) : real where
  spec := SmallTensor.det (SmallTensor.matMul (SmallTensor.transpose A) A)
  impl :=
    let At := transpose(A)
    return det(matmul(At, A))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, Expr.eval, Env.get, Env.set, KFun.correct, Vars.vals]
    rfl" [`transpose, `matmul, `det]
  Lean.logInfo m!"{r}"

end

end NumLean.Tests.KernelLang.EditorInfo
