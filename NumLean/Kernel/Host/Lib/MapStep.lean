module

public import NumLean.Kernel.Host.Attr
public meta import NumLean.Kernel.Host.Attr
public import NumLean.Kernel.Lib.MapStep
public meta import NumLean.Kernel.Lib.MapStep

/-!
# The steps of an element-wise map, compiled on the host

`@[kernel_extern]` on the family `mapStepN` (`Lib/MapStep.lean`): its members `0, …, 61`, one per code of
`MapStep.code` (an operation of a tree with its operands), each with the launch in place on its operands
`mapStepN.m<i>.launchIn32`, `…launchIn64` (`Host/Attr.lean`), and a second build for a CPU with AVX-512
(`wide := "avx512f"`). `Host.MapSteps` (`Host/MapSteps.lean`) collects the launches; `Host.mapRange`
(`Host/MapRun.lean`) runs the tree of a map with them.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

attribute [kernel_extern (members := 61) (wide := "avx512f")] mapStepN

end NumLean.KernelLang
