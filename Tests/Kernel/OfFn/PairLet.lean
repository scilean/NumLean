/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# `compile_ofFn` of a `let` of a pair

A `let` of a pair of scalars or small tensors is two locals of the kernel, one per component (Lanyon's `GAPS.md`,
"A `let` of a pair is substituted at each use in a kernel"): each component is computed once, not at each use of the
pair. The C of each kernel below has as many calls of `exp` as the body computes, and the launches agree with
`Tensor.ofFn` bit for bit.

* `pairK`: a pair literal, used three times;
* `facesK`: a pair returned by a function (as Lanyon's `rec.faces a b c`), of a scalar and a small tensor;
* `nestedK`: a pair of pairs;
* `sharedK`: a pair returned by a function whose components share a `let` (computed once).
-/

open NumLean NumLean.KernelLang NumLean.Tensor

namespace NumLean.Tests.KernelLang.OfFnPairLet

/-- A pair made by a function: the state and the flux of a face. -/
@[inline] def faces (a b : Float64) : Float64 × Float64^⟦2⟧ :=
  (ROps.exp (a - b), ⊞ k => a * (k.val.toFloat + 1) + b)

/-- A pair whose components share a value: `e` is computed once, not once per component. -/
@[inline] def shared2 (a b : Float64) : Float64 × Float64^⟦2⟧ :=
  let e := ROps.exp (a - b)
  (e, ⊞ k => e * (k.val.toFloat + 1))

@[jit_precompile Float64] def sharedK {n : Nat} (u : Float64^[n]) : Float64^[n] :=
  Tensor.ofFnK fun i =>
    let fs := shared2 u[i] 0.5
    fs.1 * fs.2[0] + fs.2[1]

@[jit_precompile Float64] def pairK {n : Nat} (u : Float64^[n]) : Float64^[n] :=
  Tensor.ofFnK fun i =>
    let p := (ROps.exp u[i], ROps.sin u[i])
    p.1 * p.1 + p.2 * p.1

@[jit_precompile Float64] def facesK {n : Nat} (u : Float64^[n]) : Float64^[n] :=
  Tensor.ofFnK fun i =>
    let fs := faces u[i] 0.5
    fs.1 * fs.2[0] + fs.1 * fs.2[1] + fs.1

@[jit_precompile Float64] def nestedK {n : Nat} (u : Float64^[n]) : Float64^[n] :=
  Tensor.ofFnK fun i =>
    let q := ((ROps.exp u[i], u[i] + 1), ROps.exp (2 * u[i]))
    q.1.1 * q.2 + q.1.1 * q.1.2 + q.2

/-- The calls of `exp` in the C of `k`. The C has the loop twice (all reads in range, and the checked loop), so a body
that computes `exp` once has two. -/
def exps {τ : Ty} (k : ElemKernel τ) : Nat := ((Kernel.toHostC k.toKernel .f64 .i32).splitOn "__builtin_exp(").length - 1

#guard exps pairK.ofFnK_1 == 2
#guard exps facesK.ofFnK_1 == 2
#guard exps nestedK.ofFnK_1 == 4
#guard exps sharedK.ofFnK_1 == 2

def N : Nat := 9
def u : Float64^[N] := Tensor.ofFn fun i => 0.1 * i.val.toFloat - 0.3

def same (a b : Float64^[N]) : Bool := (List.finRange N).all fun i => a[i].toBits == b[i].toBits

#guard same (pairK u) (Tensor.ofFn fun i => ROps.exp u[i] * ROps.exp u[i] + ROps.sin u[i] * ROps.exp u[i])
#guard same (facesK u) (Tensor.ofFn fun i =>
  let fs := faces u[i] 0.5
  fs.1 * fs.2[0] + fs.1 * fs.2[1] + fs.1)
#guard same (sharedK u) (Tensor.ofFn fun i =>
  let fs := shared2 u[i] 0.5
  fs.1 * fs.2[0] + fs.2[1])
#guard same (nestedK u) (Tensor.ofFn fun i =>
  ROps.exp u[i] * ROps.exp (2 * u[i]) + ROps.exp u[i] * (u[i] + 1) + ROps.exp (2 * u[i]))

end NumLean.Tests.KernelLang.OfFnPairLet
