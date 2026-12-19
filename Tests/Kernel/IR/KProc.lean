/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# Kernel procedures in the IR

A kernel procedure built by hand (`IR/KProc.lean`): one buffer argument, two arguments and two results, its proof
of `correct` with the simp set `kernel_eval` (the lists of variables are arguments there), and a call taken by
`vcgen` with the one rule `KProc.Lemmas.spec_impl`, at three locals and at five (the same rule at every arity).
The delaborator prints a statement whose destination is a free variable (it looped before).
-/

@[expose] public section

open Std.WP Lean.Order
open NumLean.KernelLang NumLean NumLean.Tensor

set_option experimental.vcgen true

namespace NumLean.Tests.KernelLang.KProcIR

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {eposts : EStack⟨⟩}

/-- `(a + u[j], a - u[j])`: both results are computed into locals of their own, then assigned, so `correct` holds
whatever the destinations are. -/
def pm : KProc [.real] [.real, .int] [.real, .real] where
  name := "pm"
  spec := fun B xs => (xs.1 + B.1.read xs.2.1, xs.1 - B.1.read xs.2.1, ())
  impl := fun bs xs ds =>
    .letMut (.rbin .add (.var xs.head) (.load bs.head (.var xs.tail.head)))
      (.letMut (.rbin .sub (.var (.there xs.head)) (.load bs.head (.var (.there xs.tail.head))))
        (.seq (.assign (.there (.there ds.head)) (.var (.there .here)))
          (.assign (.there (.there ds.tail.head)) (.var .here))))
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval]

/-- A call with the arguments in two locals and the results in two others: `vcgen` takes it by the specification. -/
theorem pm_call (c : Ctx R ⟨[], [.real], []⟩) (x : R) :
    Triple (Stmt.At.mk (c := c) (pm.impl (.cons .here .nil) (.cons .here (.cons (.there .here) .nil))
        (.cons (.there (.there .here)) (.cons (.there (.there (.there .here))) .nil)) :
          Stmt _ [.real, .int, .real, .real]))
      (fun σ => σ.ρ.1 = x ∧ σ.ρ.2.1 = 0)
      (fun _ σ => σ.ρ.2.2.1 = x + c.bufs.1.read 0 ∧ σ.ρ.2.2.2.1 = x - c.bufs.1.read 0) eposts := by
  vcgen
  all_goals
    rename_i h ys hys
    subst hys
    simp only [kernel_eval, pm, h.1, h.2]

/-- One buffer, one argument and three results: the cells `j`, `j + 1`, `j + 2` (loaded into locals first). -/
def three : KProc [.real] [.int] [.real, .real, .real] where
  name := "three"
  spec := fun B xs => (B.1.read xs.1, B.1.read (xs.1 + 1), B.1.read (xs.1 + 2), ())
  impl := fun bs xs ds =>
    .letMut (.load bs.head (.var xs.head))
      (.letMut (.load bs.head (.ibin .add (.var (.there xs.head)) (.litInt 1)))
        (.letMut (.load bs.head (.ibin .add (.var (.there (.there xs.head))) (.litInt 2)))
          (.seq (.assign (.there (.there (.there ds.head))) (.var (.there (.there .here))))
            (.seq (.assign (.there (.there (.there ds.tail.head))) (.var (.there .here)))
              (.assign (.there (.there (.there ds.tail.tail.head))) (.var .here))))))
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval, IBin.eval]

/-- The same rule at five locals: the argument and the buffer, three results. -/
theorem three_call (c : Ctx R ⟨[], [.real], []⟩) (j : Int) :
    Triple (Stmt.At.mk (c := c) (three.impl (.cons .here .nil) (.cons .here .nil)
        (.cons (.there .here) (.cons (.there (.there .here)) (.cons (.there (.there (.there .here))) .nil))) :
          Stmt _ [.int, .real, .real, .real]))
      (fun σ => σ.ρ.1 = j)
      (fun _ σ => σ.ρ.2.2.2.1 = c.bufs.1.read (j + 2)) eposts := by
  vcgen
  rename_i h ys hys
  subst hys
  simp only [kernel_eval, three, h]

/-- info: kstmt% stmt := ↑(Stmt.assign d e) : Stmt { params := [], bufs := [] } [Ty.real] -/
#guard_msgs in
variable (d : Var [Ty.real] .real) (e : Expr ⟨[], [], []⟩ [Ty.real] .real) in
#check Stmt.assign d e

end NumLean.Tests.KernelLang.KProcIR
