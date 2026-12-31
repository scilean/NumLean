/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public meta import Lean

/-!
# `compile_ofFn` of a `let` at the head of the value of a `let`

`let F := (let s := w; t); b` computes `s` once, as a local of the kernel, and not once per use of an entry of `F` (`headLet?` in
`Kernel/OfFn/Internal/Meta.lean`). Counted are the operations in the term of the kernel, before the C compiler shares anything.

* `nested`: a scalar in the value of a small tensor;
* `scalarNested`: a scalar in the value of a scalar, twice nested;
* `foldNested`: the same as `nested` in the body of a loop;
* `inv2`, `inv3`: `SmallTensor.inv`, whose value begins with `let r := 1 / A.det`;
* `invTangent3`: `-(A⁻¹ H A⁻¹)`, the tangent of the inverse.
-/

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.SmallTensor
open Lean Elab

namespace NumLean.Tests.KernelLang.OfFnLetInLet

/-- `#kernel_ops k c`: how often the constant `c` of the kernel language occurs in the kernel `k`. -/
elab "#kernel_ops " k:ident c:ident : command => Command.liftTermElabM do
  let k ← realizeGlobalConstNoOverloadWithInfo k
  let c ← realizeGlobalConstNoOverloadWithInfo c
  let some v := ((← getEnv).find? k).bind (·.value? (allowOpaque := true)) | throwError "no kernel {k}"
  let rec count : Lean.Expr → Nat
    | .app g a => count g + count a
    | .lam _ t b _ | .forallE _ t b _ => count t + count b
    | .letE _ t v b _ => count t + count v + count b
    | .mdata _ e | .proj _ _ e => count e
    | .const m _ => if m == c then 1 else 0
    | _ => 0
  logInfo m!"{count v}"

variable {R Rs : Type} [RealModelOps R Rs] {n : Nat}

def nested (x : R^[n, 3]) : R^[n] := Tensor.ofFnK fun i =>
  let F : R^⟦3⟧ := (let s := x[i, 0] / (x[i, 1] + 2); ⊞ (k : Fin 3) => s + x[i, k])
  F[0] * F[1] * F[2]

def scalarNested (x : R^[n]) : R^[n] := Tensor.ofFnK fun i =>
  let y := (let s := (let r := x[i] / 3; r * r); s + s)
  y * y

def foldNested (x : R^[n, 2]) : R^[n] := Tensor.ofFnK fun i =>
  Fin.foldl 4 (fun a (_ : Fin 4) =>
    let F : R^⟦2⟧ := (let s := a / (x[i, 0] + 2); ⊞ (k : Fin 2) => s + x[i, k])
    F[0] * F[1] + F[0]) (x[i, 0])

@[inline] def row2 (A : R^[n, 4]) (i : Fin n) : R^⟦2, 2⟧ := ⊞ k l => A[i, (⟨2 * k.val + l.val, by omega⟩ : Fin 4)]
@[inline] def row3 (A : R^[n, 9]) (i : Fin n) : R^⟦3, 3⟧ := ⊞ k l => A[i, (⟨3 * k.val + l.val, by omega⟩ : Fin 9)]

def inv2 (A : R^[n, 4]) : R^[n] := Tensor.ofFnK fun i =>
  let B := (row2 A i).inv
  B[(0 : Fin 2), (0 : Fin 2)] + B[(0 : Fin 2), (1 : Fin 2)] + B[(1 : Fin 2), (0 : Fin 2)] + B[(1 : Fin 2), (1 : Fin 2)]

def invTangent3 (A H : R^[n, 9]) : (R^⟦3, 3⟧)^[n] := Tensor.ofFnK fun i =>
  let M := row3 A i
  let D := row3 H i
  let B := M.inv
  let C := B.matMul D
  (-(C.matMul B) : R^⟦3, 3⟧)

/-- info: 1 -/
#guard_msgs in #kernel_ops nested.ofFnK_1 RBin.div
/-- info: 1 -/
#guard_msgs in #kernel_ops scalarNested.ofFnK_1 RBin.div
/-- info: 2 -/
#guard_msgs in #kernel_ops scalarNested.ofFnK_1 RBin.mul
/-- info: 1 -/
#guard_msgs in #kernel_ops foldNested.ofFnK_1 RBin.div
/-- info: 1 -/
#guard_msgs in #kernel_ops inv2.ofFnK_1 RBin.div
/-- info: 1 -/
#guard_msgs in #kernel_ops invTangent3.ofFnK_1 RBin.div
-- 9 for `det`, 27 for the entries of the inverse, 27 for each of the two products
/-- info: 90 -/
#guard_msgs in #kernel_ops invTangent3.ofFnK_1 RBin.mul

/-! The launches agree with `Tensor.ofFn` of the same body, bit for bit. -/

def N : Nat := 5
def u (m : Nat) : Float64^[N, m] := Tensor.ofFn fun ij => 0.37 * ij.1.val.toFloat - 0.61 * ij.2.val.toFloat + 0.25

def same (a b : Float64^[N]) : Bool := (List.finRange N).all fun i => a[i].toBits == b[i].toBits

#guard same (nested (u 3)) (Tensor.ofFn fun i =>
  let x := u 3
  let s := x[i, 0] / (x[i, 1] + 2)
  (s + x[i, 0]) * (s + x[i, 1]) * (s + x[i, 2]))
#guard same (scalarNested (Tensor.ofFn fun i => 0.37 * i.val.toFloat + 0.1)) (Tensor.ofFn fun i =>
  let r := (0.37 * i.val.toFloat + 0.1) / 3
  (r * r + r * r) * (r * r + r * r))
#guard same (foldNested (u 2)) (Tensor.ofFn fun i =>
  let x := u 2
  Fin.foldl 4 (fun a (_ : Fin 4) =>
    let s := a / (x[i, 0] + 2)
    (s + x[i, 0]) * (s + x[i, 1]) + (s + x[i, 0])) (x[i, 0]))
#guard same (inv2 (u 4)) (Tensor.ofFn fun i =>
  let B := (row2 (u 4) i).inv
  B[(0 : Fin 2), (0 : Fin 2)] + B[(0 : Fin 2), (1 : Fin 2)] + B[(1 : Fin 2), (0 : Fin 2)] + B[(1 : Fin 2), (1 : Fin 2)])

end NumLean.Tests.KernelLang.OfFnLetInLet
