/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.Buffers
public import NumLean.Kernel.Run.BuffersLemmas
public import NumLean.Kernel.Run.Cached
public import NumLean.Kernel.Run.ElemKernel
public import NumLean.Kernel.Run.ElemKernelLemmas
public import NumLean.Kernel.Run.ElemSplit
public import NumLean.Kernel.Run.ElemSplitLemmas
public import NumLean.Kernel.Run.Group
public import NumLean.Kernel.Run.GroupLemmas
public import NumLean.Kernel.Run.InPlace
public import NumLean.Kernel.Run.InPlaceLemmas
public import NumLean.Kernel.Run.Independent
public import NumLean.Kernel.Run.IndependentLemmas
public import NumLean.Kernel.Run.Internal.ElemKernel
public import NumLean.Kernel.Run.Internal.ElemKernelInPlace
public import NumLean.Kernel.Run.Internal.ElemSplit
public import NumLean.Kernel.Run.Internal.ElemSplitValues
public import NumLean.Kernel.Run.Internal.Group
public import NumLean.Kernel.Run.Internal.GroupState
public import NumLean.Kernel.Run.Internal.Layout
public import NumLean.Kernel.Run.Internal.StoreKernel
public import NumLean.Kernel.Run.Internal.Stores
public import NumLean.Kernel.Run.JitUnfold
public import NumLean.Kernel.Run.Launch
public import NumLean.Kernel.Run.LaunchLemmas
public import NumLean.Kernel.Run.Layout
public import NumLean.Kernel.Run.LayoutLemmas
public import NumLean.Kernel.Run.Semantics
public import NumLean.Kernel.Run.SharedLemmas
public import NumLean.Kernel.Run.StoreKernel
public import NumLean.Kernel.Run.StoreKernel.Run
public import NumLean.Kernel.Run.StoreKernel.RunLemmas
public import NumLean.Kernel.Run.StoreKernelLemmas
public import NumLean.Kernel.Run.Stores
public import NumLean.Kernel.Run.StoresLemmas

/-!
# Run: a kernel on tensors

`Kernel.run k params ins gdims init h` and the other launches of `Run/Launch.lean` are **what a launch means**.

* Each is equal to the reference, the stores of the launch in the sequential order of the semantics:
  `Kernel.evalTensor` for one output, `Kernel.evalAll` for every output (`Kernel.Lemmas.run_eq`, `runAll_eq`,
  `runNew_eq`, … in `Run/LaunchLemmas.lean`; `runInPlace_eq`, … in `Run/InPlaceLemmas.lean`).
* They are definitions over the class `KernelOps R`. NumLean has two instances: the interpreter `instKernelOpsDefault` (low
  priority), which runs the reference through `runSemanticsLarge` (`Run/Semantics.lean`), and that of the host,
  `Host.Jit.instKernelOpsHost` (`Kernel/Host/Jit/KernelOps.lean`), which runs compiled code at `Float32` and `Float64`.
* A device backend, outside this repository, supplies an instance of `KernelOps`.
* A model `RealModelOps R Rs` (`Kernel/Model.lean`) carries the backend of its scalar, which code generic in the model launches on.

A kernel is written as a `Kernel`, or as a per-element kernel (`ElemKernel`) or a store kernel (`StoreKernel`),
which run through their kernel (`ElemKernel.toKernel`, `StoreKernel.toKernel`); the three ways to write a kernel
are described in `Kernel/IR.lean`.

## The launches

Every launch takes its proofs (independence, and for an update in place that it may store into the buffer it
reads) as arguments, erased at run time; a launch checks nothing.

On a `Kernel` (`Run/Launch.lean`):

| launch | output | field of `KernelOps` |
|---|---|---|
| `Kernel.run` | the output `0`, from the tensor `init` | `launch` |
| `Kernel.runNew` | the output `0`, fresh: logically from zeros | `launchNew`, `covered = false` |
| `Kernel.runNewCovered` | the same, with the proof that every position is stored | `launchNew`, `covered = true` |
| `Kernel.runInPlace` | the output `0` is the storage of an input buffer of reals | `launch` |
| `Kernel.runInPlaceArr` | the output `0` is the storage of an input buffer of small arrays | `launch` |
| `Kernel.runAll` | every output, each from its tensor | `launch` |
| `Kernel.runAllNew` | every output, fresh | `launchNew`, `covered = false` |
| `Kernel.runAllInPlace` | every output, each stored as its `OutDecl` says | `launch` |

On a `StoreKernel` (`Run/StoreKernel/Run.lean`): `StoreKernel.run`, `runNew`, `runInPlace`, `runInPlaceArr`, the
launches of the same names of its kernel, over a `Grid`.

On an `ElemKernel` (`Run/ElemKernel.lean`), which needs no proof of independence:

| launch | result |
|---|---|
| `ElemKernel.runFlat` | the flat storage of the output (its compiled body is `ElemKernel.runFlatNew`) |
| `ElemKernel.run` | a tensor of reals over an index type `J` |
| `ElemKernel.runArr` | a tensor of small arrays over an index type `J` |
| `ElemKernel.runInPlace` | the input buffer of reals that is the output |

Two names are irregular. `ElemKernel.run` returns a tensor over an index type `J`, while `Kernel.run` and
`StoreKernel.run` return flat tensors. `Arr` in `Kernel.runInPlaceArr` and `StoreKernel.runInPlaceArr` means that
the buffer updated is a buffer of small arrays; in `ElemKernel.runArr` it means that the elements of the output
are small arrays.

The launches of a per-element kernel and of a store kernel take an optional kernel object built once
(`(K := scalS.built)`): see `Kernel.built` (`Run/Launch.lean`).

## The files

* `Buffers`: the inputs of a launch, NumLean tensors as buffers (`AnyBuf`, `Ins`, `Ins.views`).
* `Stores`: lists of stores, their sequential meaning and their independence (`Stores.run`,
  `Stores.Independent`).
* `Independent`: the propositions a launch demands: `Kernel.IndependentAll`, `Kernel.Independent`,
  `Kernel.Covers`, and for an update in place `Kernel.InPlaceAt`, `Kernel.InPlace`, `Kernel.InPlaceW`.
* `InPlace`: the in-place propositions proved step by step (`Stmt.StepInPlace`, `Prog.InPlaceSteps`).
* `Launch`: the reference, the class `KernelOps`, the launches of a `Kernel`, `Kernel.built`.
* `StoreKernel`: store kernels `StoreKernel out P`, their specification and their kernel; `StoreKernel/Run`:
  their launches.
* `ElemKernel`: the launches of a per-element kernel; `ElemSplit`: of one with several outputs (an element of
  `m` reals into `m` outputs, `ElemKernel.runSplit`, `runSplitInPlace`).
* `Layout`: NumLean's layouts as the integers of a launch (offsets, strides, normalised axes of one or two
  layouts) and the row-major tests (`Layout.plain`, `Layout.isRowMajor`); the operations of `Ops/`, `Host/` and
  `Complex/` read their layouts through it.
* `Cached`: the kernel objects of a family of kernels, built once in a table.
* `Semantics`: the reference at run time (`runSemantics`): a stop of the program, or an opt-in.

The lemma files: `LaunchLemmas` (the laws of the launches), `IndependentLemmas` (race-freedom, independence, the
state of a work-group step by step, proved in `Internal/GroupState`), `InPlaceLemmas`, `StoreKernelLemmas`,
`StoreKernel/RunLemmas`, `ElemKernelLemmas`, `LayoutLemmas`, `StoresLemmas`, `BuffersLemmas`, `SharedLemmas` (the
stores of a step, one by one), `GroupLemmas` (the value of a work-group by work item: the owner of a shared
position, the steps *compute, share, use*; `Group` holds what they speak of).
-/
