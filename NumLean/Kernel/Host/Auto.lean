/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.ScalarLoops
public import NumLean.Kernel.Host.Dispatch
public import NumLean.Kernel.Host.Tuning.Built
public import NumLean.Kernel.Host.Ring

/-!
# The size-aware tensor algebra of the host: a dispatch between NumLean's loops and the compiled kernels

The `TensorRingOps` of `Float32` and `Float64` is **a dispatch on the size of the problem** (`Host/Dispatch.lean`)
between NumLean's generic loops and the compiled kernels:

* `Host.choice32`, `Host.choice64`: the decisions of the two scalars, `Host.Choice.ofTable` of their tables **in
  the tuning of this build** (`Host.Tuning.current`: the default tables, or the tables of a tuning file, chosen by
  the setting `NUMLEAN_TUNING_HOST` or `NUMLEAN_TUNING` when NumLean is built). They are the same
  in a compiled program and under the interpreter of Lean (`#eval`): the interpreter calls the compiled code of
  the library (`precompileLibrary` in `lakefile.lean`);
* `Host.tensorRingOpsAuto ch K`: the dispatch between **NumLean's generic instance**
  (`instTensorRingOpsOfArrayType`, the loops of `NumLean/Interface/Host/`) and **the compiled
  kernels** `Host.tensorRingOps t` (`Host/Ring.lean`);
* `Host.tensorRingOpsAutoSpec ch`: the same with the specification `Host.tensorRingOpsSpec` (the launches
  through `KernelOps`) in the place of the compiled kernels: what `Host.tensorRingOpsAuto` is equal to
  (`Host.Lemmas.tensorRingOpsAuto_eq`);
* **`Host.tensorRingOpsAuto32 : TensorRingOps (Buffer Float32) Float32`** and
  **`Host.tensorRingOpsAuto64 : TensorRingOps (Buffer Float64) Float64`**: **the instances** of the two float
  scalars (the last lines of this file), and the only ones: the generic loops are a definition
  (`instTensorRingOpsOfArrayType`), not an instance.

**The bits of a result depend on the size class and on the class of the layout.** The two branches are
different programs: the generic loop adds in the order of the entries and does not fuse; the compiled kernels fuse
(`fma`) and sum in the order of the
host's chunks. On floats a sum of 100 entries and the same sum as part of a call above the threshold may differ in
their last bits. This is within the contract of the class on floats: **only the rounding laws are promised**
(`LawfulRoundingTensorRingOps`: every method within its error bound of the exact real result), not the bits, and
both branches satisfy them, so the dispatch does (`Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`). A given
call (the same shapes and layouts) always takes the same branch, in a compiled program and under `#eval` alike, so
a result is reproducible. Over `ℝ` nothing depends on the branch: the dispatch is every lawful `TensorRingOps`
(`Host.Lemmas.tensorRingOpsAutoSpec_real_eq`).

**A module below this one has no instance of `TensorRingOps` at the floats**: instance search for
`TensorRingOps (Buffer Float64) Float64` or `TensorRingOps (Buffer Float32) Float32` fails there (an error, not
another structure); the modules of `NumLean/Kernel/` name the structure they mean.
`Tests/Scalar/FloatTensorRingOpsDiamonds.lean` checks that no declaration of the library names the generic
structure at a float, and that the instance, the parent of `RealModelOps` (`Kernel/Host/Model.lean`) and the
structure of the rounding instance (`Rounding/Instances.lean`) are one. The theorems are in
`Host/AutoLemmas.lean`. The instances of the other classes at the floats are declared in other ways: see
`Kernel/Host.lean`, "How the instances of the float scalars are declared".
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- **The size-aware tensor algebra over the specification**: NumLean's generic instance where `ch` says so, the
specification `Host.tensorRingOpsSpec` (the launches through `KernelOps`) otherwise. What
`Host.tensorRingOpsAuto` is equal to (`Host.Lemmas.tensorRingOpsAuto_eq`). Not an instance. -/
@[instance_reducible] noncomputable def tensorRingOpsAutoSpec [KernelOps R] (ch : Choice) : TensorRingOps Rs R :=
  tensorRingOpsDispatch ch instTensorRingOpsOfArrayType tensorRingOpsSpec

/-- **The size-aware tensor algebra of a real scalar on the host**: NumLean's generic instance where `ch` says
so, the compiled kernels `Host.tensorRingOps t` otherwise. Not an instance. -/
@[instance_reducible, inline, jit_unfold] def tensorRingOpsAuto [KernelOps R] (ch : Choice) (t : Ops.GemmTune) :
    TensorRingOps Rs R :=
  tensorRingOpsDispatch ch instTensorRingOpsOfArrayType (tensorRingOps t)

/-- **The decisions of `Float32`**: `Host.Choice.ofTable` of its table in the tuning of this build
(`Host.Tuning.current`). -/
@[inline] def choice32 : Choice :=
  Choice.ofTable Tuning.current.f32 fun I J => gemmTune32.room I J

/-- **The decisions of `Float64`**: `Host.Choice.ofTable` of its table in the tuning of this build
(`Host.Tuning.current`). -/
@[inline] def choice64 : Choice :=
  Choice.ofTable Tuning.current.f64 fun I J => gemmTune64.room I J

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The size-aware tensor algebra of `Float32` on `Buffer Float32`**: NumLean's loops below
the tuning of `Host.choice32`, the compiled kernels from them on. **The instance
`TensorRingOps (Buffer Float32) Float32`** (below). Its rounding laws:
`Host.Lemmas.lawfulRoundingTensorRingOpsAuto32`, the instance in `Rounding/Instances.lean`. -/
@[instance_reducible] def tensorRingOpsAuto32 : TensorRingOps (Buffer Float32) Float32 :=
  tensorRingOpsDispatch choice32 Loops32.ops (tensorRingOps gemmTune32)

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The size-aware tensor algebra of `Float64` on `Buffer Float64`**: NumLean's loops below
the tuning of `Host.choice64`, the compiled kernels from them on. **The instance
`TensorRingOps (Buffer Float64) Float64`** (below). Its rounding laws:
`Host.Lemmas.lawfulRoundingTensorRingOpsAuto64`, the instance in `Rounding/Instances.lean`. -/
@[instance_reducible] def tensorRingOpsAuto64 : TensorRingOps (Buffer Float64) Float64 :=
  tensorRingOpsDispatch choice64 Loops64.ops (tensorRingOps gemmTune64)

/-! ### The instances of the float scalars

The only instances of `TensorRingOps` at the two scalars: the generic `instTensorRingOpsOfArrayType` is a
definition. -/

attribute [instance] tensorRingOpsAuto32 tensorRingOpsAuto64

end NumLean.KernelLang.Host
