/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Codegen
public import NumLean.Kernel.Complex
public import NumLean.Kernel.Host
public import NumLean.Kernel.IR
public import NumLean.Kernel.Internal.Scan
public import NumLean.Kernel.Lib
public import NumLean.Kernel.Machine
public import NumLean.Kernel.Map
public import NumLean.Kernel.Map.Compile
public import NumLean.Kernel.MapLemmas
public import NumLean.Kernel.Model
public import NumLean.Kernel.ModelLemmas
public import NumLean.Kernel.ModelProc
public import NumLean.Kernel.ModelProcLemmas
public import NumLean.Kernel.Notation
public import NumLean.Kernel.OfFn
public import NumLean.Kernel.OfFn.Compile
public import NumLean.Kernel.OfFn.Internal.ComplexRules
public import NumLean.Kernel.OfFn.Internal.Lookup
public import NumLean.Kernel.OfFn.Internal.Meta
public import NumLean.Kernel.OfFn.Internal.Rules
public import NumLean.Kernel.OfFnLemmas
public import NumLean.Kernel.OfFnSplit
public import NumLean.Kernel.OfFnSplitLemmas
public import NumLean.Kernel.Ops
public import NumLean.Kernel.Relation
public import NumLean.Kernel.Ring
public import NumLean.Kernel.Run
public import NumLean.Kernel.Scan
public import NumLean.Kernel.ScanLemmas
public import NumLean.Kernel.Softmax
public import NumLean.Kernel.SoftmaxLemmas
public import NumLean.Kernel.TuningFiles
public import NumLean.Kernel.Window
public import NumLean.Kernel.WindowLemmas

/-!
# Kernel: expressions and programs that a backend runs as one kernel

The kernel language (namespace `NumLean.KernelLang`): a typed tree per kernel with a meaning in every model,
written with `kernel%`, its analyses, its code generator, and the operations of the tensor classes written in it.
It is above `Tensor/` and `Interface/` in the import order. The design and the open items are in
`docs/design/kernels.md`.

## The folders, in reading order

Every folder `X/` has an umbrella `X.lean` with its own map.

1. `Kernel/IR/`: the language. The trees (`Expr`, `Stmt`, `ElemKernel`, `Kernel`), their semantics
   (`Expr.eval`, `Kernel.evalGroup`), kernel functions and primitives. `Kernel/IR.lean` has a glossary, the
   forms of a kernel, a reading order and an example: start there.
2. `Kernel/Notation/`: `kernel%` and `kernel_fn`, the notation that produces the trees; the grammar is in
   `Notation/Syntax.lean`.
3. `Kernel/Run/`: a kernel on tensors. The inputs of a launch (`Ins`), what a launch means
   (`Kernel.evalTensor`), the propositions a caller proves (`Kernel.Independent`), the class `KernelOps` of a
   backend with the launches `Kernel.run`, …; store kernels (`StoreKernel`); NumLean's layouts as the integers
   of a launch (`Run/Layout.lean`).
4. `Kernel/Machine/`: a kernel on machine integers. The bound of every integer of a kernel (`Kernel.bound`) and
   the conditions under which every load and store of a launch is inside its buffer (`Kernel.boundsWhen`), with
   their soundness.
5. `Kernel/Lib/`: functions to call from kernels (`Lib.fma`, `KFun.matmul`, unsigned integers, small arrays of
   integers) and the kernels of the library with what they compute, by family; the table of the families is in
   `Kernel/Lib.lean`.
6. `Kernel/Ops/`: the operations of `TensorRingOps` and `TensorScatterAddOps` on tensors read through layouts, each a launch (or a few) of a kernel of `Lib/`, with its equality with NumLean's
   operation over the reals; the table of the methods is in `Kernel/Ops.lean`.
7. `Kernel/Ring/`: `tensorRingOpsByLanes`, a structure `TensorRingOps` of a real scalar made of the operations
   of `Ops/`, with its laws and rounding bounds.
8. `Kernel/Complex/`: complex scalars as `real[2]`: the arithmetic on pairs, the complex kernels and
   operations, and the structures `Cx.tensorRingOps` and `Cx.tensorRingOpsLanes`.
9. `Kernel/Codegen/`: a kernel as C text: the arguments of a launch (`Kernel.launchSig`), a small C tree, the
   lowering, the dialects and the printer (`Kernel.toHostC`, `Kernel.toOpenCL`).
10. `Kernel/Host/`: the host backend: a kernel as compiled C, made with its module (`@[jit_precompile]`) or at its first launch; the
    launch of compiled code (one trusted statement, `Host.Jit.launchWith`); the kernels of the library compiled at `Float32` and
    `Float64`; the instances of the float scalars.

On the side:

* `Kernel/Model.lean`: the scalar models `RealModelOps`, `ComplexModelOps`: a scalar with its storage, its tensor operations and the backend
  of its launches. The instances are in `Kernel/Host/Model.lean`.
* `Kernel/ModelProc.lean`: `KProcM`, a kernel procedure specified at the models `RealModelOps` (`kernel_fn … at
  RealModelOps`); its rule of `vcgen` in `Kernel/ModelProcLemmas.lean`.
* `Kernel/OfFn.lean`, `Kernel/OfFn/`: `Tensor.ofFnK`, `Tensor.ofFn` as one launch of a per-element kernel that
  the tactic `compile_ofFn` translates from the body of a lambda.
* `Kernel/Map.lean`, `Kernel/Map/`: `Tensor.map`, `zipWith`, `mapSum`, `mapMax`, the launches of a kernel that `compile_map`
  translates from a function of entries; `Kernel/Softmax.lean`: `maxEntry`, `logSumExp`, `softmax`, written with them.
* `Kernel/Scan.lean`: `Tensor.scan`, the prefix sums over the axes a layout selects, by `ofFnK` launches over blocks of
  `4` (`docs/design/scan.md`); its law over `ℝ` in `Kernel/ScanLemmas.lean`.
* `Kernel/Relation/`: index maps given with their transpose (`Rel`) and as expressions (`AccessPattern`), for
  the reverse mode of NumLeanAD.
* `Kernel/TuningFiles.lean`: how the tuning table of a backend is chosen when the library is built.

## Which tuning is which

* `Kernel/TuningFiles.lean`: for any backend, how its table is chosen at build time (the setting
  `NUMLEAN_TUNING`, the built file, `Tuning.readBuilt`). It has no table of its own.
* `Kernel/Host/Tuning.lean`: the table of the host (`Host.Tuning.Tables`): from which size a call runs a
  compiled kernel instead of NumLean's loop, and on how many threads.
* `Kernel/Ops/DeviceTune.lean`: `DeviceTune`, the numbers of groups, lanes and tiles of the operations for a
  device backend. The host does not read it.

## Host and device

The host is the backend of this repository. It runs a kernel as C compiled into the module that tags it
(`Kernel/Host/`), and its launches do not go through a class: the instance `TensorRingOps` of `Float32` and
`Float64` is the dispatch `Host.tensorRingOpsAuto32`, `Host.tensorRingOpsAuto64` between NumLean's loops and the
compiled operations. The
kernels and operations written for it take consecutive memory in order: the `…ByChunks` operations of `Ops/`,
the tiles of `Lib/Gemm/TileC.lean`, the strips of `Complex/Lib/Strip.lean`.

The following exist for a device backend, which is outside this repository:

* the class `KernelOps` (`Run/Launch.lean`). A device backend supplies an instance and puts it in the model of its scalar
  (`RealModelOps.toKernelOps`, `Kernel/Model.lean`), and every launch `Kernel.run` goes through it. The instances here are the interpreter
  `instKernelOpsDefault` and the host's, `Host.Jit.instKernelOpsHost`;
* `Kernel.toOpenCL` and the device lowering `Kernel.lowerDevice` (`Kernel/Codegen/`);
* the `…ByLanes` and `…ByBlocks` operations of `Ops/` (`Ops.sumByLanes`, `Ops.gemvNewByLanes`,
  `Ops.gemmNewByBlocks`), the structure `tensorRingOpsByLanes` that is made of them, and `DeviceTune`;
* in `Complex/`, the operations by lanes and by tiles (`Complex/Ops/Lanes.lean`, `Complex/Ops/GemmTiled.lean`,
  `Complex/Ops/GemmFused.lean`) and the structure `Cx.tensorRingOpsLanes`.

The host is specified with operations of `Ops/` as well: the compiled structure is proved equal to
`Host.tensorRingOpsSpec` (`Kernel/Host/Ring.lean`), which takes the reductions by chunks and the plain matrix
product `Ops.gemmNew`, not the device forms above.

To follow one operation from the instance down to the C, read the trace in `Kernel/Host.lean`.
-/
