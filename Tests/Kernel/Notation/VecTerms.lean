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
# `vec(…)` and `[[…]]` are terms that `rw` and `simp` match

`vec(a, b, c)` elaborates to `Expr.ofFn1 ![a, b, c]` and a matrix literal `[[a, b], [c, d]]` to
`Expr.ofFn2 ![![a, b], ![c, d]]`: the type of `![…]` (`Fin 3 → …`, `Fin 2 → Fin 2 → …`) is the type that `ofFn1`
and `ofFn2` take, so the term is type-correct at instance transparency and `rw [Expr.Lemmas.eval_ofFn1]` applies.
(`Expr.vofFn ![…]` at `Fin h(3).numel → …` was type-correct only after unfolding `numel`: `rw` and `simp` found no
instance, `erw` did.)

* `cell3_evalAt`: the value of `vec(u[3 gid], u[3 gid + 1], u[3 gid + 2])`, in every model, by `rw`;
* `mat2_evalAt`: the same for `[[u[gid], 0], [1, u[gid]]]`;
* `cell3_stmt`: a lemma stated on the IR of `vec(…)` as written by hand, `Expr.ofFn1 ![…]`, is used by `simp`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.VecTerms

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

def cell3 : ElemKernel (.vec 3) := kernel% [u] : real[3] =>
  return vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])

def mat2 : ElemKernel (.mat 2 2) := kernel% [u] : real[2, 2] =>
  return [[u[gid], 0.0], [1.0, u[gid]]]

section
variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

theorem cell3_evalAt (b : BufView R .real) (g : Nat) (gd : List Nat) :
    cell3.evalAt () (b, ()) g gd = SmallTensor.ofFn1 fun k : Fin 3 => b.read (3 * (g : Int) + (k : Nat)) := by
  simp only [ElemKernel.evalAt, cell3, Body.eval]
  rw [Expr.Lemmas.eval_ofFn1]
  congr 1
  funext k
  match k with
  | 0 => simp [Expr.eval, Expr.loadN, IBin.eval, Bufs.get]
  | 1 => simp [Expr.eval, Expr.loadN, IBin.eval, Bufs.get]
  | 2 => simp [Expr.eval, Expr.loadN, IBin.eval, Bufs.get]

theorem mat2_evalAt (b : BufView R .real) (g : Nat) (gd : List Nat) :
    mat2.evalAt () (b, ()) g gd = SmallTensor.ofFn2 fun (i j : Fin 2) =>
      (![![b.read g, litSciVal 0 true 1], ![litSciVal 10 true 1, b.read g]] i j) := by
  simp only [ElemKernel.evalAt, mat2, Body.eval]
  rw [Expr.Lemmas.eval_ofFn2]
  congr 1
  funext i j
  match i, j with
  | 0, 0 | 0, 1 | 1, 0 | 1, 1 => simp [Expr.eval, Expr.loadN, Bufs.get]

/-- The cell `j` of a buffer with three reals per cell, as Lanyon states it on the IR. -/
theorem eval_cell3 {S : Sig} {Γ : List Ty} (C : Ctx R S) (ρ : Env R Γ) (b : Var S.bufs .real)
    (e : Expr S Γ .int) :
    Expr.eval C ρ (Expr.ofFn1 ![Expr.loadN b [.ibin .mul (.litInt 3) e],
      Expr.loadN b [.ibin .add (.ibin .mul (.litInt 3) e) (.litInt 1)],
      Expr.loadN b [.ibin .add (.ibin .mul (.litInt 3) e) (.litInt 2)]])
      = SmallTensor.ofFn1 fun k : Fin 3 => (C.bufs.get b).read (3 * e.eval C ρ + (k : Nat)) := by
  rw [Expr.Lemmas.eval_ofFn1]
  congr 1
  funext k
  match k with
  | 0 => simp [Expr.eval, Expr.loadN, IBin.eval]
  | 1 => simp [Expr.eval, Expr.loadN, IBin.eval]
  | 2 => simp [Expr.eval, Expr.loadN, IBin.eval]

theorem cell3_stmt (b : BufView R .real) (g : Nat) (gd : List Nat) :
    cell3.evalAt () (b, ()) g gd = SmallTensor.ofFn1 fun k : Fin 3 => b.read (3 * (g : Int) + (k : Nat)) := by
  simp only [ElemKernel.evalAt, cell3, Body.eval, eval_cell3]
  rfl

end

end NumLean.Tests.KernelLang.VecTerms
