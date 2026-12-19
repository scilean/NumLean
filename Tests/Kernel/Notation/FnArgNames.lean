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
# The arguments of a kernel function may have any name

`kernel_fn` binds the tuple of the arguments and the destination of the result in the implementation
(`impl := fun xs d => …`); both binders are hygienic, so an argument named `d` or `xs` is the argument and the
result is written into the destination.

* `addD`: arguments `a` and `d`, its `correct` by `rfl` (with a destination named `d` the implementation stored
  into the argument and `correct` failed);
* `subXs`: arguments `xs` and `d`, the order of the arguments kept;
* `useAddD_getElem`: in every model, a kernel that calls both computes `(x + y) * (x - y)`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.FnArgNames

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- `a + d`. -/
kernel_fn addD (a d : real) : real where
  spec := a + d
  impl := return a + d
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- `xs - d`. -/
kernel_fn subXs (xs d : real) : real where
  spec := xs - d
  impl :=
    let t := xs - d
    return t
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- `addD(x, y) * subXs(x, y)` per element. -/
def useAddD : ElemKernel .real := kernel% [x, y] => return addD(x[gid], y[gid]) * subXs(x[gid], y[gid])

section
variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- In every model: the kernel computes `(x + y) * (x - y)`, by the `correct` fields of the two functions. -/
theorem useAddD_getElem {N : Nat} (x y : R^[N]) (i : Fin N) :
    (useAddD.run () (↑x, ↑y, ()) (Fin N))[i] = (x[i] + y[i]) * (x[i] - y[i]) := by
  refine (ElemKernel.Lemmas.getElem_run useAddD _ _ (Fin N) i).trans ?_
  simp only [useAddD, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Env.set, RBin.eval, KFun.correct,
    Vars.vals, Expr.loadN, Bufs.get, Ins.views]
  rw [BufView.Lemmas.read_natCast _ _ i.isLt, BufView.Lemmas.read_natCast _ _ i.isLt,
    AnyBuf.Lemmas.view_ofTensor_get, AnyBuf.Lemmas.view_ofTensor_get]
  rfl

end

end NumLean.Tests.KernelLang.FnArgNames
