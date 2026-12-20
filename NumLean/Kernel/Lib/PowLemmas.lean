/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Matrix
public import NumLean.Scalar.Real

/-!
# Powers by products: `prodPow` at `ℝ`

`KernelLang.prodPow x k` (`IR/Matrix.lean`, `prodPow(x, k)` in the notation) is `k` products from `1`. At `ℝ` it is
the power `x ^ k` (`Lemmas.prodPow_real`); at the floats it is the products themselves, rounded one by one, which the
compiled code computes bit for bit.
-/

@[expose] public section

namespace NumLean.KernelLang

/-- At `ℝ`, `k` products from `1` are the power `x ^ k`. -/
theorem Lemmas.prodPow_real (x : ℝ) (k : Nat) : prodPow x k = x ^ k := by
  unfold prodPow
  induction k with
  | zero => rfl
  | succ k ih => rw [Fin.foldl_succ_last, ih, pow_succ]

end NumLean.KernelLang
