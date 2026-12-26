/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Model

/-!
# The entries of the real embedding and of the parts of a complex tensor

The theorems about `Kernel/Model.lean`, in the namespace `NumLean.Tensor.Lemmas`: `getElem_ofReal`, `getElem_re`, `getElem_im`.
In the namespace `RealModelOps.Lemmas`: the casts of `0` and `1` (`natCast_zero`, `natCast_one`, `@[simp]`), the cast of a natural
number through the integers (`intCast_natCast`, `@[simp]`), and
`litNatVal_eq_natCast`, the literal `n` of the kernels is the cast `(n : R)` in every model.
-/

@[expose] public section

namespace NumLean.RealModelOps.Lemmas

variable {R Rs : Type} [RealModelOps R Rs]

/-- `((0 : ℕ) : R) = 0`, a law of the model. -/
@[simp] theorem natCast_zero : ((0 : ℕ) : R) = 0 := RealModelOps.natCast_zero

/-- `((1 : ℕ) : R) = 1`, a law of the model. -/
@[simp] theorem natCast_one : ((1 : ℕ) : R) = 1 := RealModelOps.natCast_one

/-- `((n : ℤ) : R) = (n : R)` for a natural number `n`, a law of the model: the cast of a kernel is that of host code. -/
@[simp] theorem intCast_natCast (n : ℕ) : (((n : ℕ) : ℤ) : R) = (n : R) := RealModelOps.intCast_natCast n

/-- **The literal `n` of the kernels is the cast of `n`**, in every model: `KernelLang.litNatVal` is the model's
`0` and `1` at `0` and `1` (by definition) and the cast beyond. -/
theorem litNatVal_eq_natCast (n : ℕ) : (KernelLang.litNatVal n : R) = (n : R) :=
  match n with
  | 0 => natCast_zero.symm
  | 1 => natCast_one.symm
  | _ + 2 => rfl

end NumLean.RealModelOps.Lemmas

namespace NumLean.Tensor.Lemmas

/-! ## Real embedding, real and imaginary parts -/

section RealImag

variable {R Rs : Type} [RealModelOps R Rs] {K Ks : Type} [ComplexModelOps R K Ks]
  {I : Type v} {nI : Nat} [IndexType I nI]

@[simp] theorem getElem_ofReal (x : Tensor R I) (i : I) :
    (ofReal (K := K) x)[i] = RCOps.make x[i] 0 := by
  simp [getElem_eq_get, get, ofReal, offset, HasFlatRepr.get]

@[simp] theorem getElem_re (z : Tensor K I) (i : I) : (re z)[i] = RCOps.re z[i] := by
  simp [getElem_eq_get, get, re, offset, HasFlatRepr.get]

@[simp] theorem getElem_im (z : Tensor K I) (i : I) : (im z)[i] = RCOps.im z[i] := by
  simp [getElem_eq_get, get, im, offset, HasFlatRepr.get]

end RealImag

end NumLean.Tensor.Lemmas
