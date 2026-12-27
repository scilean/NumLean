/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Complex.AutoLemmas
public import NumLean.Kernel.Host.Complex.RealActionLemmas
public import NumLean.Kernel.Host.Complex.ScatterAddLemmas
public import NumLean.Kernel.Host.CopyAutoLemmas
public import NumLean.Kernel.Host.ScatterAddLemmas
public import NumLean.Tensor.Algebra.Ops

/-!
# The code that runs for the float scalars: every `@[csimp]` swap of the host

Instances of the float scalars that are, for the logic, NumLean's generic instances under names of their own
(`Interface/Host/Float.lean`, `Interface/Host/Internal/Complex64/RealAction.lean`, `Tensor/Algebra/Ops.lean`),
declared below the kernel language so that every module sees the same instance. **The code that runs** for them
in this module and in every module that imports it (every program that imports `NumLean`) is a dispatch of the
host between NumLean's loops and the compiled kernels, attached by the `@[csimp]` theorems below. Each dispatch is
**equal** to the generic instance (the theorem named in its line), so nothing changes for the logic and no bit of
a result depends on the replacement.

| instance (logic) | code | equality |
|---|---|---|
| `instTensorRingOpsBufferComplex32`, `…64` | `Host.Cx.tensorRingOpsAuto32`, `…64` (`Host/Complex/Auto.lean`) | `Host.Cx.Lemmas.tensorRingOpsAuto32_eq_generic` |
| `instTensorScatterAddOpsBufferFloat32`, `…64` | `Host.tensorScatterAddOpsAuto32`, `…64` (`Host/ScatterAdd.lean`) | `Host.Lemmas.tensorScatterAddOpsAuto32_eq` |
| `instTensorScatterAddOpsBufferComplex32`, `…64` | `Host.Cx.tensorScatterAddOpsAuto32`, `…64` (`Host/Complex/ScatterAdd.lean`) | `Host.Cx.Lemmas.tensorScatterAddOpsAuto32_eq` |
| `instTensorTypeBufferFloat32`, `…64` | `Host.tensorTypeAuto32`, `…64` (`Host/CopyAuto.lean`) | `Host.Lemmas.tensorTypeAuto32_eq` |
| `instTensorTypeBufferComplex32`, `…64` | `Host.Cx.tensorTypeAuto32`, `…64` (`Host/CopyAuto.lean`) | `Host.Lemmas.Cx.tensorTypeAuto32_eq` |
| `Complex64.realScal`, `realAxpy` | `Complex64.realScalCode`, `realAxpyCode` (`Host/Complex/RealAction.lean`) | `Complex64.Lemmas.realScalCode_eq` |
| `Tensor.instSMulRealComplex64`, `instAxpyRealComplex64` | `Complex64.smulRealCode`, `axpyRealCode` | `Complex64.Lemmas.realScalCode_eq` |

One name per swap: `Lemmas.<instance>_eq_code` in the namespace of the instance.

Not here: the real `TensorRingOps` of `Float32` and `Float64`, whose dispatch is not equal to the generic loops
(the compiled kernels fuse and reorder): the dispatch is itself the instance (`Host/Auto.lean`). The model instances of the float
scalars, compiled after these swaps, are in `Kernel/Host/Model.lean`.
-/

@[expose] public section

namespace NumLean

/-! ### The tensor algebra of the complex scalars -/

/-- **The code of the tensor algebra of `Complex64` is the dispatch** `KernelLang.Host.Cx.tensorRingOpsAuto64`
(the generic loops for small operands, the compiled kernels otherwise); the two are equal. -/
@[csimp] theorem Lemmas.instTensorRingOpsBufferComplex64_eq_code :
    @instTensorRingOpsBufferComplex64 = @KernelLang.Host.Cx.tensorRingOpsAuto64 :=
  KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto64_eq_generic.symm

/-- **The code of the tensor algebra of `Complex32` is the dispatch** `KernelLang.Host.Cx.tensorRingOpsAuto32`. -/
@[csimp] theorem Lemmas.instTensorRingOpsBufferComplex32_eq_code :
    @instTensorRingOpsBufferComplex32 = @KernelLang.Host.Cx.tensorRingOpsAuto32 :=
  KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto32_eq_generic.symm

/-! ### The ordered scatter-add -/

/-- **The code of the ordered scatter-add of `Float32` is the dispatch**
`KernelLang.Host.tensorScatterAddOpsAuto32`. -/
@[csimp] theorem Lemmas.instTensorScatterAddOpsBufferFloat32_eq_code :
    @instTensorScatterAddOpsBufferFloat32 = @KernelLang.Host.tensorScatterAddOpsAuto32 :=
  KernelLang.Host.Lemmas.tensorScatterAddOpsAuto32_eq.symm

/-- **The code of the ordered scatter-add of `Float64` is the dispatch**
`KernelLang.Host.tensorScatterAddOpsAuto64`. -/
@[csimp] theorem Lemmas.instTensorScatterAddOpsBufferFloat64_eq_code :
    @instTensorScatterAddOpsBufferFloat64 = @KernelLang.Host.tensorScatterAddOpsAuto64 :=
  KernelLang.Host.Lemmas.tensorScatterAddOpsAuto64_eq.symm

/-- **The code of the ordered scatter-add of `Complex32` is the dispatch** on the parts
`KernelLang.Host.Cx.tensorScatterAddOpsAuto32`. -/
@[csimp] theorem Lemmas.instTensorScatterAddOpsBufferComplex32_eq_code :
    @instTensorScatterAddOpsBufferComplex32 = @KernelLang.Host.Cx.tensorScatterAddOpsAuto32 :=
  KernelLang.Host.Cx.Lemmas.tensorScatterAddOpsAuto32_eq.symm

/-- **The code of the ordered scatter-add of `Complex64` is the dispatch** on the parts
`KernelLang.Host.Cx.tensorScatterAddOpsAuto64`. -/
@[csimp] theorem Lemmas.instTensorScatterAddOpsBufferComplex64_eq_code :
    @instTensorScatterAddOpsBufferComplex64 = @KernelLang.Host.Cx.tensorScatterAddOpsAuto64 :=
  KernelLang.Host.Cx.Lemmas.tensorScatterAddOpsAuto64_eq.symm

/-! ### The data movement -/

/-- **The code of the data movement of `Float32` is the dispatch** `KernelLang.Host.tensorTypeAuto32`. -/
@[csimp] theorem Lemmas.instTensorTypeBufferFloat32_eq_code :
    @instTensorTypeBufferFloat32 = @KernelLang.Host.tensorTypeAuto32 :=
  KernelLang.Host.Lemmas.tensorTypeAuto32_eq.symm

/-- **The code of the data movement of `Float64` is the dispatch** `KernelLang.Host.tensorTypeAuto64`. -/
@[csimp] theorem Lemmas.instTensorTypeBufferFloat64_eq_code :
    @instTensorTypeBufferFloat64 = @KernelLang.Host.tensorTypeAuto64 :=
  KernelLang.Host.Lemmas.tensorTypeAuto64_eq.symm

/-- **The code of the data movement of `Complex32` is** `KernelLang.Host.Cx.tensorTypeAuto32`. -/
@[csimp] theorem Lemmas.instTensorTypeBufferComplex32_eq_code :
    @instTensorTypeBufferComplex32 = @KernelLang.Host.Cx.tensorTypeAuto32 :=
  KernelLang.Host.Lemmas.Cx.tensorTypeAuto32_eq.symm

/-- **The code of the data movement of `Complex64` is** `KernelLang.Host.Cx.tensorTypeAuto64`. -/
@[csimp] theorem Lemmas.instTensorTypeBufferComplex64_eq_code :
    @instTensorTypeBufferComplex64 = @KernelLang.Host.Cx.tensorTypeAuto64 :=
  KernelLang.Host.Lemmas.Cx.tensorTypeAuto64_eq.symm

/-! ### The real action on `Complex64` tensors -/

/-- **The code of `Complex64.realScal` is the dispatch** `Complex64.realScalCode`. -/
@[csimp] theorem Complex64.Lemmas.realScal_eq_code : @Complex64.realScal = @Complex64.realScalCode := by
  funext X I nX nI _ _ _ a x
  exact (realScalCode_eq a x).symm

/-- **The code of `Complex64.realAxpy` is the dispatch** `Complex64.realAxpyCode`. -/
@[csimp] theorem Complex64.Lemmas.realAxpy_eq_code : @Complex64.realAxpy = @Complex64.realAxpyCode := by
  funext X I nX nI _ _ _ a x y
  exact (realAxpyCode_eq a x y).symm

/-- **The code of the instance `Tensor.instSMulRealComplex64` is** `Complex64.smulRealCode`, whose method is the
dispatch `Complex64.realScalCode`. -/
@[csimp] theorem Tensor.Lemmas.instSMulRealComplex64_eq_code :
    @Tensor.instSMulRealComplex64 = @Complex64.smulRealCode := by
  funext X I nX nI _ _ _
  exact congrArg SMul.mk (funext fun a => funext fun x => (Complex64.Lemmas.realScalCode_eq a x).symm)

/-- **The code of the instance `Tensor.instAxpyRealComplex64` is** `Complex64.axpyRealCode`, whose method is the
dispatch `Complex64.realAxpyCode`. -/
@[csimp] theorem Tensor.Lemmas.instAxpyRealComplex64_eq_code :
    @Tensor.instAxpyRealComplex64 = @Complex64.axpyRealCode := by
  funext X I nX nI _ _ _
  exact congrArg Axpy.mk (funext fun a => funext fun x => funext fun y =>
    (Complex64.Lemmas.realAxpyCode_eq a x y).symm)

end NumLean
