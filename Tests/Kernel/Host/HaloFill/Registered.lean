/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Host.HaloFill.Kernel
public meta import Tests.Kernel.Host.HaloFill.Kernel

/-!
# The halo fills, registered

`kernel_precompile` runs the bounds analysis of each kernel and prints the test of its launch: this module compiles in
seconds when the conditions of the runs of the analysis are kept as alternatives, and takes minutes when they are joined.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.HaloFill

open NumLean.KernelLang

kernel_precompile fill.ofFnK_1 at Float64, Float32
kernel_precompile fill2.ofFnK_1 at Float64

end NumLean.Tests.KernelLang.Host.HaloFill
