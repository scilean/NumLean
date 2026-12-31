/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.ComplexLoops
public import NumLean.Kernel.Host.Complex.Ring
public import NumLean.Kernel.Host.Dispatch
public import NumLean.Kernel.Host.Tuning.Built

/-!
# `TensorRingOps` of a complex scalar on the host, by size: the loops for small operands, the compiled kernels for large ones

A launch of a compiled kernel has a fixed cost (the test of the launch, the numbers of the layouts, the call),
and NumLean's loops have none; a compiled kernel is faster per entry for the methods where the C compiler has
something to vectorise. So the structure for a program chooses per call, by the dispatch of the host
(`Host/Dispatch.lean`) **by the size of the call only** (`Host.Choice.ofFloors`): a call whose size is below the
floor of its method in the tuning table of the scalar runs the loops, a call from that size on runs the compiled
kernel. The size of a call is the number of entries of its shape: `shape.numel` for the methods over one shape,
`rows.numel * cols.numel` for `tensorGemv`, `tensorGemvNew` and `tensorGer`, `bs.numel * is.numel * js.numel *
ks.numel` for `tensorGemm` and `tensorGemmNew`. A matrix product also needs `gemmCols` columns for the compiled
kernel, and a matrix-vector product `gemvRows` rows.

* `Host.Cx.tensorRingOpsAuto32 : TensorRingOps (Buffer Complex32) Complex32` and
  `Host.Cx.tensorRingOpsAuto64 : TensorRingOps (Buffer Complex64) Complex64`: NumLean's generic loops, compiled once for the
  scalar (`LoopsC32.ops`, `LoopsC64.ops`, `Interface/Host/ComplexLoops.lean`), below the
  floors of the tables `c32` and `c64` of the tuning of this build (`Host.Tuning.current`: by default the cutoffs
  measured on the host, `Host.Tuning.complexCutoffs32`, or those of a tuning file; `numleanTune host` measures
  them), `Host.Cx.tensorRingOps32` and `Host.Cx.tensorRingOps64` from them on, in a compiled program and under
  the interpreter of Lean (`#eval`) alike: the interpreter calls the compiled code of the library
  (`precompileLibrary` in `lakefile.lean`).

**The choice changes no bit**: both branches compute the `Vector` specification of the method (the compiled
kernels are lawful, `Host.Cx.Lemmas.lawfulTensorRingOps`), so the two structures are NumLean's generic instance
(`Host.Cx.Lemmas.tensorRingOpsAuto32_eq_generic`, `tensorRingOpsAuto64_eq_generic`, in
`Host/Complex/AutoLemmas.lean`), whatever the cutoffs.

They are definitions, not instances: the instances of the two scalars are `instTensorRingOpsBufferComplex32`
and `instTensorRingOpsBufferComplex64` (`Interface/Host/Float.lean`, the generic instance under
two names), and **these structures are the code that runs for them** in every module that imports
`Kernel/Host/CsimpSwaps.lean` (the `@[csimp]` theorems there). There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Cx

open NumLean.Tensor

/-- **The floors of `Complex32` in this build**: those of the table `c32` of `Host.Tuning.current`, computed once. -/
def floors32 : Array Nat := Tuning.current.c32.floors

/-- **The floors of `Complex64` in this build**: those of the table `c64` of `Host.Tuning.current`. -/
def floors64 : Array Nat := Tuning.current.c64.floors

/-- **The tensor algebra interface of `Complex32` on `Buffer Complex32`, by size**: NumLean's generic loops below
the floors of the table `c32` of the tuning of this build, the compiled kernels `Host.Cx.tensorRingOps32` from
them on. The same bits as either (`Host.Cx.Lemmas.tensorRingOpsAuto32_eq_generic`). Not an instance: the code
that runs for the instance `instTensorRingOpsBufferComplex32` (`Kernel/Host/CsimpSwaps.lean`). -/
@[instance_reducible, inline] def tensorRingOpsAuto32 : TensorRingOps (Buffer Complex32) Complex32 :=
  tensorRingOpsDispatch (Choice.ofFloors floors32) LoopsC32.ops tensorRingOps32

/-- **The tensor algebra interface of `Complex64` on `Buffer Complex64`, by size**: NumLean's generic loops below
the floors of the table `c64` of the tuning of this build, the compiled kernels `Host.Cx.tensorRingOps64` from
them on. The same bits as either (`Host.Cx.Lemmas.tensorRingOpsAuto64_eq_generic`). Not an instance: the code
that runs for the instance `instTensorRingOpsBufferComplex64` (`Kernel/Host/CsimpSwaps.lean`). -/
@[instance_reducible, inline] def tensorRingOpsAuto64 : TensorRingOps (Buffer Complex64) Complex64 :=
  tensorRingOpsDispatch (Choice.ofFloors floors64) LoopsC64.ops tensorRingOps64

end NumLean.KernelLang.Host.Cx
