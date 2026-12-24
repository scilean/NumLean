/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util

/-!
# A function of a position vector as one kernel: a tree of shapes lowered by structural recursion

SciLeanAMR's `NUMLEAN_GAPS.md` 35: an analytic shape is data (a tree of primitives, rigid shifts and set operations),
and its sampling at the points of a grid should be one launch. `ShapeE.toIR` lowers a tree to one IR expression of
the position (`Expr S Γ (.vec d)` → `Expr S Γ .real`) by structural recursion, with the numbers of the tree read from
a buffer `θ`; the kernel is `return ir%(s.toIR θ : real)(vload(pos, d, gid))` (`ir%`, `Notation/Syntax.lean`).

* `Lemmas.eval_toIR`: the IR evaluates to the tree's value in every model, `ShapeE.eval` (written with the semantic
  operations of the IR: `vzip`, `vmap`, `vdot`), by induction on the tree;
* the launch at `Float64` agrees with `ShapeE.eval` on the host, bit for bit, on a `d = 3` tree of every constructor,
  and its kernel has compiled code.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.PosShapes

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- A shape in `d` dimensions; its numbers are entries of a table `θ`, at the given offsets. -/
inductive ShapeE (d : Nat) where
  /-- The signed distance to a sphere: centre `θ[c …]`, radius `θ[r]`. -/
  | sphere (c r : Nat)
  /-- The distance to a box outside it (zero inside): centre `θ[c …]`, half widths `θ[h …]`. -/
  | box (c h : Nat)
  | union (a b : ShapeE d)
  | inter (a b : ShapeE d)
  | compl (a : ShapeE d)
  /-- `a` moved by `θ[o …]`. -/
  | shift (o : Nat) (a : ShapeE d)

section Lower

variable {S : Sig} {Γ : List Ty} {d : Nat}

/-- The vector `θ[o], …, θ[o + d - 1]`. -/
def vecAt (θ : Var S.bufs .real) (o : Nat) : Expr S Γ (.vec d) :=
  Expr.vofFn fun a => Expr.load θ (Expr.litInt ((o + a.val : Nat) : Int))

/-- **The IR of a shape at the position `p`**, by structural recursion on the tree. -/
def ShapeE.toIR (θ : Var S.bufs .real) : ShapeE d → Expr S Γ (.vec d) → Expr S Γ .real
  | .sphere c r, p =>
    let q := Expr.vbin .sub p (vecAt θ c)
    .rbin .sub (.runa .sqrt (.dot q q)) (.load θ (.litInt (r : Int)))
  | .box c h, p =>
    let q := Expr.vbin .max (.vbin .sub (.vuna .abs (.vbin .sub p (vecAt θ c))) (vecAt θ h)) (.vconst (.litNat 0))
    .runa .sqrt (.dot q q)
  | .union a b, p => .rbin .min (a.toIR θ p) (b.toIR θ p)
  | .inter a b, p => .rbin .max (a.toIR θ p) (b.toIR θ p)
  | .compl a, p => .runa .neg (a.toIR θ p)
  | .shift o a, p => a.toIR θ (.vbin .sub p (vecAt θ o))

end Lower

section Spec

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {d : Nat}

/-- The vector `θ o, …, θ (o + d - 1)`. -/
def vecOf (θ : Int → R) (o : Nat) : SmallTensor R h(d) := SmallTensor.ofFlat fun a => θ ((o + a.val : Nat) : Int)

/-- **The value of a shape at a point**, in the operations of the IR. -/
def ShapeE.eval (θ : Int → R) : ShapeE d → SmallTensor R h(d) → R
  | .sphere c r, p =>
    let q := vzip RBin.sub.eval p (vecOf θ c)
    ROps.sqrt (vdot q q) - θ r
  | .box c h, p =>
    let q := vzip RBin.max.eval (vzip RBin.sub.eval (vmap RUn.abs.eval (vzip RBin.sub.eval p (vecOf θ c)))
      (vecOf θ h)) (SmallTensor.const (litNatVal 0))
    ROps.sqrt (vdot q q)
  | .union a b, p => ROps.min (a.eval θ p) (b.eval θ p)
  | .inter a b, p => ROps.max (a.eval θ p) (b.eval θ p)
  | .compl a, p => -(a.eval θ p)
  | .shift o a, p => a.eval θ (vzip RBin.sub.eval p (vecOf θ o))

/-- The IR of a shape evaluates to its value, in every model. -/
theorem Lemmas.eval_toIR {S : Sig} {Γ : List Ty} (c : Ctx R S) (ρ : Env R Γ) (θ : Var S.bufs .real) :
    ∀ (s : ShapeE d) (p : Expr S Γ (.vec d)),
      (s.toIR θ p).eval c ρ = s.eval (fun k => (c.bufs.get θ).read k) (p.eval c ρ)
  | .sphere _ _, _ => rfl
  | .box _ _, _ => rfl
  | .union a b, p => by
    show RBin.eval .min _ _ = _
    rw [Lemmas.eval_toIR c ρ θ a p, Lemmas.eval_toIR c ρ θ b p]; rfl
  | .inter a b, p => by
    show RBin.eval .max _ _ = _
    rw [Lemmas.eval_toIR c ρ θ a p, Lemmas.eval_toIR c ρ θ b p]; rfl
  | .compl a, p => by
    show RUn.eval .neg _ = _
    rw [Lemmas.eval_toIR c ρ θ a p]; rfl
  | .shift _ a, _ => Lemmas.eval_toIR c ρ θ a _

end Spec

/-- The sampling of a shape at `n` points of `pos` (`d` numbers each): one launch. -/
def sampleK (d : Nat) (s : ShapeE d) : ElemKernel .real := kernel% [pos, θ] =>
  return ir%(s.toIR (.there .here) : real)(vload(pos, ↑(d), gid))

/-- A tree with every constructor, in three dimensions: the numbers are `θ`. -/
def tree : ShapeE 3 :=
  .union (.inter (.sphere 0 3) (.compl (.shift 4 (.sphere 0 7))))
    (.shift 8 (.box 11 14))

def θv : Array Float64 := #[0.1, -0.2, 0.3, 0.9, 0.25, 0.0, -0.1, 0.5, -0.6, 0.4, 0.2, 0.05, 0.0, -0.05,
  0.3, 0.2, 0.25]

def M : Nat := 64

def posT : Float64^[3 * M] := Tensor.ofFn fun i => Util.g64 13 i.val * 2.0 - 1.0
def θT : Float64^[17] := Tensor.ofFn fun i => θv.getD i.val 0

def bits {n : Nat} (t : Float64^[n]) : Array UInt64 := t.data.toArray.map (·.toBits)

/-- The host evaluation, point by point. -/
def hostRef : Float64^[M] := Tensor.ofFn fun i =>
  tree.eval (Rt := SmallTensor Float64) (fun k => θv.getD k.toNat 0)
    (SmallTensor.ofFlat fun a => posT.data.toArray.getD (3 * i.val + a.val) 0)

#guard bits ((sampleK 3 tree).run () (↑posT, ↑θT, ()) (Fin M)) == bits hostRef
#guard (sampleK 3 tree).toKernel.codegenIssues.isEmpty

end NumLean.Tests.KernelLang.PosShapes
