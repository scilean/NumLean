/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Auto
public import NumLean.Kernel.Host.AutoLemmas
public import NumLean.Kernel.Host.Complex.Auto
public import NumLean.Kernel.Host.Complex.AutoLemmas
public import NumLean.Kernel.Host.Complex.RealAction
public import NumLean.Kernel.Host.Complex.RealActionLemmas
public import NumLean.Kernel.Host.Complex.Ring
public import NumLean.Kernel.Host.Complex.RingLemmas
public import NumLean.Kernel.Host.Complex.ScatterAdd
public import NumLean.Kernel.Host.Complex.ScatterAddLemmas
public import NumLean.Kernel.Host.CopyAuto
public import NumLean.Kernel.Host.CopyAutoLemmas
public import NumLean.Kernel.Host.CsimpSwaps
public import NumLean.Kernel.Host.Dispatch
public import NumLean.Kernel.Host.DispatchLemmas
public import NumLean.Kernel.Host.Gemm
public import NumLean.Kernel.Host.Internal.ComplexScatterAdd
public import NumLean.Kernel.Host.Internal.Dispatch
public import NumLean.Kernel.Host.Jit
public import NumLean.Kernel.Host.Model
public import NumLean.Kernel.Host.OfFnVerdict
public import NumLean.Kernel.Host.Par
public import NumLean.Kernel.Host.Precompiled
public import NumLean.Kernel.Host.Ring
public import NumLean.Kernel.Host.RingLemmas
public import NumLean.Kernel.Host.ScatterAdd
public import NumLean.Kernel.Host.ScatterAddLemmas
public import NumLean.Kernel.Host.Team
public import NumLean.Kernel.Host.Test
public import NumLean.Kernel.Host.TestLemmas
public import NumLean.Kernel.Host.Tuning
public import NumLean.Kernel.Host.Tuning.Built

/-!
# Host: the operations of the tensor algebra on the host, by kernels compiled to C

`Kernel/Ops/` says what an operation is and how it is launched, once for every backend. `Kernel/Host/` is what the host
adds: how a kernel becomes compiled C and runs, which operations and loops a call of a given size takes, and the
instances of the float scalars.

The map of the folder, from the C upward.

* **`Test`: the test of a launch** (`Host.verdict`): whether the C may run, with or without bounds tests.
* **`Jit` and `Jit/`: the compiled launch** (`docs/design/host-jit.md`). `Jit/Body` the text of the body of a kernel (around
  `Kernel.toHostCRange` of `Kernel/Codegen/`), `Jit/Text` the whole text and its key;
  `Jit/Entry` the C that reads and tests a launch; `Jit/System` the compiler, the cache, the locks, the loading;
  `Jit/Launch` the launch, with the one trusted statement about compiled kernels (`Host.Jit.launchWith`);
  `Jit/KernelOps` the host's `KernelOps` at the float scalars; `Jit/Register` the kernels compiled with a module;
  `Jit/Precompile` (`@[jit_precompile]`) and `Jit/Collect` those that a declaration launches.
* **`Precompiled`: the kernels of the library, compiled when it is built.** The text is the one that the JIT would compile at
  the first launch, so the list decides when a kernel is compiled, never what it computes.
* **The choices of the host.** `Gemm` (the tiles of the matrix product for the machine that runs), `Tuning` (the tuning
  table; `Tuning/Built`: the table of the build), `Par` and `Team` (the pool of threads, the threads of a launch), `Dispatch` (`Host.Choice`,
  `tensorRingOpsDispatch`: NumLean's loops or the kernels, by the size of a call).
* **The structures of the classes, and the instances.** `Ring` (`Host.tensorRingOps`: every method the operation of
  `Kernel/Ops/` that is fastest on a CPU; `Host.tensorRingOpsSpec`: the plain operations it is equal to), `Auto`
  (`Host.tensorRingOpsAuto`, the dispatch that **is** the instance `TensorRingOps` of `Float32` and `Float64`;
  `Host.tensorRingOpsAutoSpec`, what it is equal to); `Complex/Ring`, `Complex/Auto`, `Complex/RealAction` (a complex tensor times
  a real number), `CopyAuto` (`TensorType`), `ScatterAdd`, `Complex/ScatterAdd`; `CsimpSwaps` (the code of the other
  float instances, every `@[csimp]` swap); `Model` (the scalar models of the float scalars).

## Names

* An operation is in the namespace `Ops`, whoever runs it; `Ops.Lemmas.X_eq…` relates two operations of `Kernel/Ops/`
  (`gerByRows_eq`: it is `gerGathered`; `gemmNewByTiles_eq`: it is `gemmNew`), and `X_eq_tensorY` is the equality with
  the class method over `ℝ`.
* What depends on the machine or on the size of a call is in the namespace `Host`, with its theorems in `Host.Lemmas`:
  `Host.gemmNew` is `Ops.gemmNewByTiles` with the tiles of the machine, and `Host.Lemmas.gemmNew_eq` says it is
  `Ops.gemmNew`.
* A theorem `Host.Lemmas.…Auto_eq` is about a dispatch: the dispatch is NumLean's loop (`copySliceAuto_eq`,
  `scatterAddAuto_eq`), or the dispatch over the structure that runs is the dispatch over the specification
  (`tensorRingOpsAuto_eq`).

## How the instances of the float scalars are declared

Three ways, by what the compiled code may promise:

* `TensorRingOps`: the dispatch itself is the instance, `attribute [instance]` on `Host.tensorRingOpsAuto32`,
  `tensorRingOpsAuto64` (`Auto`). The compiled kernels fuse and reorder, so the dispatch is not equal to the
  generic loops and cannot replace them by `@[csimp]`.
* `TensorType` and `TensorScatterAddOps`: the generic instance under a name (`Interface/Host/Float.lean`), and a
  `@[csimp]` theorem that swaps its code for the dispatch of the host (`CsimpSwaps`: `Host.tensorTypeAuto64` of
  `CopyAuto`, `Host.tensorScatterAddOpsAuto64` of `ScatterAdd`). The dispatch is equal to the generic instance.
* `KernelOps`: a plain `instance` (`Jit.instKernelOpsHost`, `Jit/KernelOps`), which the models carry as the field `toKernelOps` (`Model`).

## Reading one operation from the top

### An update: `Axpy.axpy a x y` at `Float64`

1. `Tensor/Algebra/Ops.lean`: the update is one call of `TensorRingOps.tensorAxpy` on the flat storages, through
   `Layout.id`.
2. `Auto`, `Dispatch`: the instance `Host.tensorRingOpsAuto64` runs NumLean's loop for a small call (`Loops64.axpy₁`,
   `Interface/Host/ScalarLoops.lean`), the method of `Host.tensorRingOps` otherwise.
3. `Ring`: `Host.tensorRingOps` has `tensorAxpy := Ops.axpy`.
4. `Kernel/Ops/Update.lean`: `Ops.axpy` is `Ops.update .axpy`. Its run-time body (`@[csimp]`,
   `Ops/Internal/UpdateImpl.lean`) normalises the axes once and launches the kernel `updN .axpy r` for their number `r`, as a constant of
   the module (`Kernel/Lib/Update/Layout.lean`): for at most one axis a launch on operands
   (`StoreKernel.runOperands`, `KernelOps.launchOperands`), which builds no tuple, else a launch on tuples.
5. `Jit/KernelOps`, `Jit/Launch`: the host's `launchOperands` is one call of C (`Host.Jit.launchOn`,
   `c/numlean_jit.c`), which finds the code of the kernel by the address of its object, runs the test of the launch and then the body.
6. The code is the one compiled with the library (`Precompiled`), else that of the JIT.

What the update means is the launch of `Ops.axpy` in the interpreter: an instance of `KernelOps` carries the proof
that its launch is that one.

### A matrix product: `A * B` at `Float64`

1. `Tensor/LinAlg.lean`: `matMul` is one call of `TensorRingOps.tensorGemmNew`.
2. `Auto`, `Dispatch`, `Ring`: as above; `Host.tensorRingOps` has `tensorGemmNew := Host.gemmNew`.
3. `Gemm`: `Host.gemmNew` is `Ops.gemmNewByTiles` with the tiles of the scalar (`Host.gemmTune64`) and the machine that
   runs (`Host.machine`, a `Trunc`: the product is the same for every machine, which is proved).
4. `Kernel/Ops/GemmTiles.lean`: `gemmNewByTiles` reads each operand where it is, through its offset and strides (gathered only
   when a group of axes is not one axis), and launches the tiles `gemmTileC` over every matrix of a batch, or packs
   `B` into panels (`gemmPackB`) and launches `gemmTileCP`. A product smaller than a tile runs `gemmEntryA`. The dispatch
   decides a batch of matrices with room for a tile as one of its matrices (`Host.mulSmall`), so such a batch has the
   bits of its matrices multiplied one by one.
5. The kernels: `Kernel/Lib/Gemm/`, compiled for the tile sizes in `Precompiled`.

What the product means is the plain `Ops.gemmNew` (`Kernel/Ops/Gemm.lean`): `Ops.Lemmas.gemmNewByTiles_eq`.

### A reduction: `x.dot y` at `Float64`

1. `Tensor/LinAlg.lean`: `Tensor.dot` is one call of `TensorRingOps.tensorDot`.
2. `Auto`, `Dispatch`, `Ring`: as above; `Host.tensorRingOps` has `tensorDot` the entry `0` of `Ops.dotByBlocksDense`.
3. `Kernel/Ops/ReduceDense.lean`: `dotByChunksDense` reads a matrix stored by columns as its contiguous range and calls
   `Ops.dotByChunks` (`Reduce.lean`), which launches `dotChunkN4` (`Kernel/Lib/Reduce/Chunk.lean`): `16` lanes over
   consecutive entries.

A device adds in another order (`Ops.dotByLanes`): a reduction promises the rounding laws, not the bits.

### A map: `x.map f` at `Float64`

1. `Kernel/Map.lean`: `Tensor.map f x` has one argument that a tactic fills: `compile_map` translates `f` to a per-element
   kernel `c : ∀ x, MapKernel R … x`, a constant of the module, and finds the input buffer that is the storage of `x`.
2. `KernelOps.loopOr` (`Kernel/Run/Launch.lean`) compares the number of entries with `loopBelow` (`Jit.loopFloor`; one number
   for the maps, one for the sum, one for the maximum): below it the
   Lean loop of `f` runs (`Tensor.updateLoop`), and so it does when there is no compiled code (`KernelOps.compiled`).
3. `MapKernel.run`: one launch of the kernel over the entries, in the storage of `x` (`ElemKernel.runFlatInPlace`), through the
   instance `Jit.instKernelOpsHost`: `Jit/Launch` calls the body that was compiled with the module (`@[jit_precompile …]`) or by
   the JIT at the first launch.

What the map means is `Tensor.Lemmas.getElem_map` (`Kernel/MapLemmas.lean`): the entry `i` is `f x[i]`.

### `copySlice` and the scatter-add at `Float64`

* `TensorType.copySlice`: the instance is `instTensorTypeBufferFloat64` (`Interface/Host/Float.lean`), the generic
  one. Its code is swapped by `@[csimp]` (`CsimpSwaps`) for `Host.tensorTypeAuto64` (`CopyAuto`), whose
  `copySlice` is the dispatch `Host.copySliceAuto`: NumLean's loop for a small call or one axis, else the launch of
  `Ops.copySlice`. The dispatch is NumLean's loop (`Host.Lemmas.copySliceAuto_eq`).
* `TensorScatterAddOps.tensorScatterAdd`: the instance is `instTensorScatterAddOpsBufferFloat64`
  (`Interface/Host/Float.lean`). Its code is swapped (`CsimpSwaps`) for `Host.tensorScatterAddOpsAuto64`
  (`ScatterAdd`), whose method is the dispatch `Host.scatterAddAuto`: NumLean's loop for a small call or when the
  plan does not apply (`ScatterAdd.ok`), else `Ops.scatterAdd` (the kernel `scatterRedN`). The dispatch is
  NumLean's loop (`Host.Lemmas.scatterAddAuto_eq`).
-/
