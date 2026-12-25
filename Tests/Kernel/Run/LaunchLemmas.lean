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
# The launch lemmas on kernels written with literal tuples, and the literals of a model

* `kp`, `kv`: kernels declared `@[reducible] def`, launched with literal tuples of parameters and inputs
  (`kp.run (n, a, ()) (↑x, ()) …`). A literal tuple has the type `Int × R × Unit`, which is `Env R kp.sig.params`
  only after unfolding `kp`: with a plain `def`, `rw [ElemKernel.Lemmas.getElem_run]` finds no instance (the
  term is type-correct only at default transparency). With the kernel reducible, `rw` and `simp only` apply
  `getElem_run` and `getElem_runArr` (`kpRun_getElem`, `kvRun_getElem`);
* `size_ofTensor`, `dims_ofTensor`: the size and the extents of the buffer of a tensor, by `simp`: the size side
  condition of an in-place launch (`(Ins.get .here (↑u, ())).size = N`);
* `Ty.Lemmas.scalar_arr`, `scalar_vec`: a scalar of a small array is its flat component
  (`simp (disch := decide)`), the scalar `k : Fin n` of a vector is `v[k]` (`simp`);
* `axisIndex_toFin_pair_zero`, `_one`: the indices of the work item of the entry `(i, j)`;
* `kOne_getElem`: in every model, the kernel `x[gid] - 1.0`, against `x[i] - ((1 : ℕ) : R)` (the cast that generic
  code elaborates next to an entry), by `RealModelOps.Lemmas.litNatVal_eq_natCast`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.LaunchLemmas

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

@[reducible] def kp : ElemKernel .real := kernel% (n : int) (a : real) [x] => return a * x[gid] + real(n)

@[reducible] def kv : ElemKernel (.vec 2) := kernel% (n : int) (a : real) [x] : real[2] =>
  return vec(a * x[gid], real(n))

def kOne : ElemKernel .real := kernel% [x] => return x[gid] - 1

section
variable {R Rs : Type} [RealModelOps R Rs]

def kpRun {N : Nat} (n : Int) (a : R) (x : R^[N]) : R^[N] := kp.run (n, a, ()) (↑x, ()) (Fin N)

def kvRun {N : Nat} (n : Int) (a : R) (x : R^[N]) : Tensor (R^⟦2⟧) (Fin N) :=
  kv.runArr (n, a, ()) (↑x, ()) (Fin N)

theorem kpRun_getElem {N : Nat} (n : Int) (a : R) (x : R^[N]) (i : Fin N) :
    (kpRun n a x)[i] = kp.evalAt (n, a, ()) (Ins.views _ (↑x, ())) i [N] := by
  unfold kpRun
  rw [ElemKernel.Lemmas.getElem_run]
  rfl

theorem kpRun_getElem' {N : Nat} (n : Int) (a : R) (x : R^[N]) (i : Fin N) :
    (kpRun n a x)[i] = kp.evalAt (n, a, ()) (Ins.views _ (↑x, ())) i [N] := by
  unfold kpRun
  simp only [ElemKernel.Lemmas.getElem_run]
  rfl

theorem kvRun_getElem {N : Nat} (n : Int) (a : R) (x : R^[N]) (i : Fin N) :
    (kvRun n a x)[i] = kv.evalAt (n, a, ()) (Ins.views _ (↑x, ())) i [N] := by
  unfold kvRun
  rw [ElemKernel.Lemmas.getElem_runArr]
  rfl

example {N : Nat} (u : R^[N]) : (Ins.get (Γ := [.real]) .here ((↑u : AnyBuf R .real), ())).size = N := by
  simp [Ins.get]

example {a b : Nat} (u : R^[a, b]) : (AnyBuf.ofTensor u).dims = [a, b] := by
  simp

example (v : SmallTensor R h(3)) : Ty.scalar (.arr h(3)) v 1 = v.getFlat ⟨1, by decide⟩ := by
  simp (disch := decide) only [Ty.Lemmas.scalar_arr]

example (v : SmallTensor R h(3)) (k : Fin 3) : Ty.scalar (.vec 3) v k = v[k] := by
  simp

example {a b : Nat} (i : Fin a) (j : Fin b) :
    axisIndex [a, b] (IndexType.toFin (i, j)).val 2 0 = i.val ∧
      axisIndex [a, b] (IndexType.toFin (i, j)).val 2 1 = j.val := by
  simp

theorem kOne_getElem {N : Nat} (x : R^[N]) (i : Fin N) :
    (kOne.run () (↑x, ()) (Fin N))[i] = x[i] - ((1 : ℕ) : R) := by
  refine (ElemKernel.Lemmas.getElem_run kOne _ _ (Fin N) i).trans ?_
  simp only [kOne, ElemKernel.evalAt, Body.eval, Expr.eval, RBin.eval, Expr.loadN, Bufs.get, Ins.views,
    RealModelOps.Lemmas.litNatVal_eq_natCast]
  rw [BufView.Lemmas.read_natCast _ _ i.isLt, AnyBuf.Lemmas.view_ofTensor_get]
  rfl

end

/-- The laws at the host scalars and at `ℝ`. -/
example : ((1 : ℕ) : Float64) = 1 := RealModelOps.Lemmas.natCast_one
example : ((0 : ℕ) : Float32) = 0 := RealModelOps.Lemmas.natCast_zero
example : ((1 : ℕ) : ℝ) = 1 := RealModelOps.Lemmas.natCast_one (Rs := Array ℝ)
example (n : ℕ) : (((n : ℕ) : ℤ) : Float64) = (n : Float64) := RealModelOps.Lemmas.intCast_natCast n
example (n : ℕ) : (((n : ℕ) : ℤ) : Float32) = (n : Float32) := by simp
example (n : ℕ) : (((n : ℕ) : ℤ) : ℝ) = (n : ℝ) := RealModelOps.Lemmas.intCast_natCast (Rs := Array ℝ) n

-- the law in the compiled code, beyond the exact integers too
#guard ([0, 1, 2 ^ 24 + 1, 2 ^ 53 + 1, 2 ^ 53 + 3, 2 ^ 64 - 1, 2 ^ 64 + 2 ^ 11 + 1, 10 ^ 40, 10 ^ 400] : List ℕ).all fun n =>
  (((n : ℤ) : Float64).toBits == (n : Float64).toBits) && (((n : ℤ) : Float32).toBits == (n : Float32).toBits)

end NumLean.Tests.KernelLang.LaunchLemmas
