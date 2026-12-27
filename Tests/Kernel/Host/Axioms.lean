/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# The axioms of the theorems the host instances rest on

The backend adds no axiom: every theorem below depends on Lean's three (`propext`, `Classical.choice`,
`Quot.sound`) at most. What is trusted of the compiled code is the `implemented_by` of `Host.Jit.launchWith`, which
is no axiom of the logic (`scripts/check_trusted.py`).

The theorems are the ones the instances of the float scalars stand on:

* the launches: what a verdict of the test of a launch says, a launch (on tuples, on operands) is the reference semantics;
* the real `TensorRingOps`: the structure of the host is the model, its rounding laws, the rounding laws of the dispatch that is the
  instance, and the products by tiles;
* the complex `TensorRingOps`: the structure of the host is the model and lawful, the dispatch is the generic instance, the rounding
  laws;
* the scatter-add, `copySlice`, the real action on `Complex64`: each dispatch is the generic instance;
* every `@[csimp]` theorem that replaces the code of an instance (`Kernel/Host/CsimpSwaps.lean`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.Axioms

open Lean

/-- The theorems the instances of the host rest on. -/
meta def theorems : List Name := [
  -- launches
  ``NumLean.KernelLang.Host.Lemmas.verdict_sound,
  ``NumLean.KernelLang.Host.Lemmas.verdict_inBounds,
  ``NumLean.KernelLang.StoreKernel.Lemmas.runOperands_eq,
  ``NumLean.KernelLang.Kernel.Lemmas.callsPre_of_preLoads,
  ``NumLean.KernelLang.AnyBuf.Lemmas.forall_read_ofTensor,
  -- the real tensor algebra
  ``NumLean.KernelLang.Host.Lemmas.tensorRingOps_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorRingOps32_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorRingOps64_eq,
  ``NumLean.KernelLang.Host.Lemmas.lawfulRoundingTensorRingOps32,
  ``NumLean.KernelLang.Host.Lemmas.lawfulRoundingTensorRingOps64,
  ``NumLean.KernelLang.Host.Lemmas.tensorRingOpsAuto32_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorRingOpsAuto64_eq,
  ``NumLean.KernelLang.Host.Lemmas.lawfulRoundingTensorRingOpsAuto32,
  ``NumLean.KernelLang.Host.Lemmas.lawfulRoundingTensorRingOpsAuto64,
  ``NumLean.KernelLang.Host.Lemmas.lawfulRoundingTensorRingOpsDispatch,
  ``NumLean.KernelLang.Ops.Lemmas.gemmNewByTiles_eq,
  ``NumLean.KernelLang.Ops.Lemmas.gemmByTiles_eq,
  ``NumLean.KernelLang.Host.Lemmas.gemmNew_eq,
  ``NumLean.KernelLang.Host.Lemmas.gemm_eq,
  -- the complex tensor algebra
  ``NumLean.KernelLang.Host.Cx.Lemmas.lawfulTensorRingOps32,
  ``NumLean.KernelLang.Host.Cx.Lemmas.lawfulTensorRingOps64,
  ``NumLean.KernelLang.Host.Cx.Lemmas.tensorRingOps32_eq_generic,
  ``NumLean.KernelLang.Host.Cx.Lemmas.tensorRingOps64_eq_generic,
  ``NumLean.KernelLang.Host.Cx.Lemmas.lawfulRoundingComplexTensorRingOps32,
  ``NumLean.KernelLang.Host.Cx.Lemmas.lawfulRoundingComplexTensorRingOps64,
  ``NumLean.KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto32_eq_generic,
  ``NumLean.KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto64_eq_generic,
  ``NumLean.KernelLang.Host.Cx.Lemmas.lawfulRoundingComplexTensorRingOpsAuto32,
  ``NumLean.KernelLang.Host.Cx.Lemmas.lawfulRoundingComplexTensorRingOpsAuto64,
  -- the data movement and the real action
  ``NumLean.KernelLang.Host.Lemmas.scatterAddAuto_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorScatterAddOpsAuto32_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorScatterAddOpsAuto64_eq,
  ``NumLean.KernelLang.Host.Cx.Lemmas.tensorScatterAddOpsAuto32_eq,
  ``NumLean.KernelLang.Host.Cx.Lemmas.tensorScatterAddOpsAuto64_eq,
  ``NumLean.KernelLang.Host.Lemmas.copySliceAuto_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorTypeAuto32_eq,
  ``NumLean.KernelLang.Host.Lemmas.tensorTypeAuto64_eq,
  ``NumLean.Complex64.Lemmas.realScalCode_eq,
  ``NumLean.Complex64.Lemmas.realAxpyCode_eq,
  -- the code of the instances (`@[csimp]`)
  ``NumLean.Lemmas.instTensorRingOpsBufferComplex32_eq_code,
  ``NumLean.Lemmas.instTensorRingOpsBufferComplex64_eq_code,
  ``NumLean.Lemmas.instTensorScatterAddOpsBufferFloat32_eq_code,
  ``NumLean.Lemmas.instTensorScatterAddOpsBufferFloat64_eq_code,
  ``NumLean.Lemmas.instTensorScatterAddOpsBufferComplex32_eq_code,
  ``NumLean.Lemmas.instTensorScatterAddOpsBufferComplex64_eq_code,
  ``NumLean.Lemmas.instTensorTypeBufferFloat32_eq_code,
  ``NumLean.Lemmas.instTensorTypeBufferFloat64_eq_code,
  ``NumLean.Lemmas.instTensorTypeBufferComplex32_eq_code,
  ``NumLean.Lemmas.instTensorTypeBufferComplex64_eq_code,
  ``NumLean.Complex64.Lemmas.realScal_eq_code,
  ``NumLean.Complex64.Lemmas.realAxpy_eq_code,
  ``NumLean.Tensor.Lemmas.instSMulRealComplex64_eq_code,
  ``NumLean.Tensor.Lemmas.instAxpyRealComplex64_eq_code]

run_meta do
  for n in theorems do
    let axs ← collectAxioms n
    for a in axs do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains a do
        throwError "{n} depends on the axiom {a}"

end NumLean.Tests.KernelLang.Host.Axioms
