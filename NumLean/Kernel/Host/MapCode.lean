module

public import NumLean.Kernel.Host.MapAutoLemmas

/-!
# The code of the element-wise maps of the real float scalars

The instances `instTensorKernelOpsBufferFloat32`, `instTensorKernelOpsBufferFloat64`
(`Interface/Host/FloatTensorKernel.lean`) are, for the logic, NumLean's instance of `Buffer` (the Lean function
`f`); **the code that runs** for them in this module and in every module that imports it is
`KernelLang.Host.tensorKernelOpsAuto32` and `tensorKernelOpsAuto64` (`Host/MapAuto.lean`: the tree of the map by
the compiled steps where that is faster, NumLean's loop elsewhere), by the two `@[csimp]` theorems below. The two
are equal (`Host.Lemmas.tensorKernelOpsAuto64_eq`), so no bit of a result depends on the replacement.
`Scalar/Model/Float.lean` imports this file, so every program that imports `NumLean` runs the dispatch.

Proof obligations kept here, the two `@[csimp]`: `Lemmas.instTensorKernelOpsBufferFloat32_eq_auto`,
`…Float64_eq_auto`.
-/

@[expose] public section

namespace NumLean

/-- **The code of the element-wise maps of `Float32` is the dispatch** `KernelLang.Host.tensorKernelOpsAuto32`;
the two are equal (`KernelLang.Host.Lemmas.tensorKernelOpsAuto32_eq`). -/
@[csimp] theorem Lemmas.instTensorKernelOpsBufferFloat32_eq_auto :
    @instTensorKernelOpsBufferFloat32 = @KernelLang.Host.tensorKernelOpsAuto32 :=
  KernelLang.Host.Lemmas.tensorKernelOpsAuto32_eq.symm

/-- **The code of the element-wise maps of `Float64` is the dispatch** `KernelLang.Host.tensorKernelOpsAuto64`;
the two are equal (`KernelLang.Host.Lemmas.tensorKernelOpsAuto64_eq`). -/
@[csimp] theorem Lemmas.instTensorKernelOpsBufferFloat64_eq_auto :
    @instTensorKernelOpsBufferFloat64 = @KernelLang.Host.tensorKernelOpsAuto64 :=
  KernelLang.Host.Lemmas.tensorKernelOpsAuto64_eq.symm

end NumLean
