/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.ComplexLoops
public import NumLean.Interface.Host.ScalarLoopsLemmas

/-!
# The loops of the complex float scalars are the generic loops

`Lemmas.loopsC32_eq`, `loopsC64_eq`: `LoopsC32.ops` and `LoopsC64.ops` are `instTensorRingOpsOfArrayType`.
-/

@[expose] public section

namespace NumLean.Lemmas

open NumLean.Tensor

/-- **`LoopsC32.ops` are the generic loops.** -/
theorem loopsC32_eq : LoopsC32.ops = instTensorRingOpsOfArrayType := by
  unfold LoopsC32.ops LoopsC32.sum LoopsC32.axpy LoopsC32.axpySelf LoopsC32.scal LoopsC32.dot LoopsC32.mul LoopsC32.gemv
    LoopsC32.ger LoopsC32.gemm LoopsC32.gemvNew LoopsC32.gemmNew LoopsC32.axpy₁ LoopsC32.dot₁ LoopsC32.mul₁
  tensor_loops_eq

/-- **`LoopsC64.ops` are the generic loops.** -/
theorem loopsC64_eq : LoopsC64.ops = instTensorRingOpsOfArrayType := by
  unfold LoopsC64.ops LoopsC64.sum LoopsC64.axpy LoopsC64.axpySelf LoopsC64.scal LoopsC64.dot LoopsC64.mul LoopsC64.gemv
    LoopsC64.ger LoopsC64.gemm LoopsC64.gemvNew LoopsC64.gemmNew LoopsC64.axpy₁ LoopsC64.dot₁ LoopsC64.mul₁
  tensor_loops_eq

end NumLean.Lemmas
