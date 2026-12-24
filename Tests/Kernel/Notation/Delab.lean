/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# The IR printed in the kernel notation

The delaborators of `Notation/Delab.lean` on the bodies of `kernel%` definitions (`k.body_eq`, the attribute
`kernel_body`), on IR terms written by hand, and on a condition left by `vcgen`: locals `x₀ x₁ …` by level
(outermost first), parameters `p₀ …`, input buffers `b₀ …`, writable buffers `o₀ …`; a call of a kernel function as
`f(x, y)`. `pp.kernelIR false` prints the constructors.
-/

@[expose] public section

open Std.WP Lean.Order
open NumLean NumLean.KernelLang NumLean.Tensor

set_option experimental.vcgen true

namespace NumLean.Tests.KernelLang.Delab

/-- `x + x`, as a kernel function. -/
kernel_fn twiceK (x : real) : real where
  spec := x + x
  impl := return x + x
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- A kernel with a neighbour index, a vector, a loop, a conditional and a call. -/
@[kernel_body] def printedK : ElemKernel .real := kernel% (n per : int) (γ : real) [u] =>
  let j := select(per == 1, (gid - 2 + 2 * n) % n, min(max(gid - 2, 0), n - 1))
  let a := vec(u[3 * j], u[3 * j + 1], u[3 * j + 2])
  let mut s := 0.0
  for k in [0:n] do
    if k < j then
      s := s + u[k] * γ
  let t := twiceK(s)
  return a[0] + t

/--
info: NumLean.Tests.KernelLang.Delab.printedK.body_eq :
  printedK.body =
    kbody%
      let x₀ := select(p₁ == 1, (gid - 2 + 2 * p₀) % p₀, min(max(gid - 2, 0), p₀ - 1))
      let x₁ := vec(b₀[3 * x₀], b₀[3 * x₀ + 1], b₀[3 * x₀ + 2])
      let x₂ := 0.0
      for x₃ in [0:p₀] do if x₃ < x₀ then x₂ := x₂ + b₀[x₃] * p₂
      let x₃ := x₂
      let x₄ := twiceK(x₃)
      let x₅ := x₄
      return x₁[0] + x₅
-/
#guard_msgs in #check printedK.body_eq

-- a call into the new local prints as its `let`; a call into another local, or one that reads the new local, prints
-- the `let` with its initial value and the call apart (two different programs never print alike)
/-- info: kstmt% let x₁ := twiceK(x₀) : Stmt { params := [], bufs := [] } [Ty.real] -/
#guard_msgs in
#check (Stmt.letMut (S := { params := [], bufs := [] }) (Γ := [.real]) (.litNat 5)
  (.seq (twiceK.impl (Var.there .here, ()) .here) .skip))

/--
info: kstmt%
  let x₁ := 5
  x₀ := twiceK(x₀) : Stmt { params := [], bufs := [] } [Ty.real]
-/
#guard_msgs in
#check (Stmt.letMut (S := { params := [], bufs := [] }) (Γ := [.real]) (.litNat 5)
  (.seq (twiceK.impl (Var.there .here, ()) (Var.there .here)) .skip))

/--
info: kstmt%
  let x₁ := 5
  x₁ := twiceK(x₁) : Stmt { params := [], bufs := [] } [Ty.real]
-/
#guard_msgs in
#check (Stmt.letMut (S := { params := [], bufs := [] }) (Γ := [.real]) (.litNat 5)
  (.seq (twiceK.impl (Var.here, ()) .here) .skip))

-- a store, by hand (a statement of a kernel with one writable buffer)
/-- info: kstmt% o₀[gid + p₀] := x₀ * 2 : Stmt { params := [Ty.int], bufs := [], outs := [Ty.real] } [Ty.real] -/
#guard_msgs in
#check (Stmt.store (S := { params := [.int], bufs := [], outs := [.real] }) (Γ := [.real]) .here
  (.ibin .add .gid (.param .here)) (.rbin .mul (.var .here) (.litNat 2)))

-- a local of a list of locals that is not a literal: by its index from the innermost, `x'ₖ`
/-- info: fun S Γ => kexpr% x'₀ + x'₁ : (S : Sig) → (Γ : List Ty) → Expr S (Ty.real :: Ty.real :: Γ) Ty.real -/
#guard_msgs in
#check fun (S : Sig) (Γ : List Ty) => (Expr.rbin (S := S) (Γ := .real :: .real :: Γ) .add (.var .here)
  (.var (.there .here)))

set_option pp.kernelIR false in
/--
info: Expr.rbin RBin.add (Expr.var Var.here) (Expr.litNat 1) : Expr { params := [], bufs := [] } [Ty.real] Ty.real
-/
#guard_msgs in
#check (Expr.rbin (S := { params := [], bufs := [] }) (Γ := [.real]) .add (.var .here) (.litNat 1))

-- the condition `vcgen` leaves: a hypothesis per local (its value, the IR in the kernel notation), the type of a
-- value reduced
/--
trace: case vc1
R : Type
inst✝¹ : ROps R
Rt : {r : HTuple.Profile} → HTuple ℕ r → Type
inst✝ : SmallTensorOps R fun {r} => Rt
c : Ctx R { params := [Ty.real], bufs := [Ty.real] }
s✝ : StAt R { params := [Ty.real], bufs := [Ty.real] } []
x✝¹ : R
x✝ : x✝¹ = Expr.eval c s✝.ρ (kexpr% 0)
⊢ Expr.eval c (x✝¹, s✝.ρ) (kexpr% x₀ + b₀[gid]) = 0 + c.bufs.1.read ↑c.gid
-/
#guard_msgs in
example {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (c : Ctx R { params := [.real], bufs := [.real] }) :
    Triple (Body.At.mk (c := c) (.letMut (.litNat 0) (.ret (.rbin .add (.var .here) (.load .here .gid)))
      : Body _ [] .real)) (fun _ => True) (fun v _ => v = 0 + c.bufs.1.read (c.gid : Int)) (⟨⟩ : EStack⟨⟩) := by
  vcgen
  trace_state
  simp only [kernel_eval] at *
  simp only [*]

end NumLean.Tests.KernelLang.Delab
