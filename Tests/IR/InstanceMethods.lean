/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public meta import NumLean
public meta import NumLean.Meta.CodegenCheck
public import NumLean

/-!
# No instance of the library has an unspecialized loop

`CodegenCheck.unspecializedInstances` over all modules of NumLean: an instance at concrete types whose method calls a
`@[specialize]` loop with boxed scalars, itself or in a definition that it calls, fails here, whatever its name, so a new
instance or a new method cannot bring one (`docs/design/instance-methods.md`). The exceptions are named here with the reason;
one that is not needed fails too.

`lake exe hostInstanceBench` measures the methods from generic and from concrete code.
-/

@[expose] public section

namespace NumLean.Tests.IR.InstanceMethods

open Lean NumLean.CodegenCheck

/-- The functions that a method may call as they are, by name or by namespace. -/
meta def allowedCallees : List Name := [
  -- one step per axis of a shape: they see neither the storage nor a scalar
  ``Tensor.layoutCountRec, ``Tensor.layoutContiguousRec, ``HTupleMap.eval,
  ``TensorIndexType.instTensorIndexTypeOfRankLeafLeafNat,
  -- the set-up of the launch of a compiled kernel, once per call: the loop over the entries is in the kernel
  `NumLean.KernelLang.Ops, `NumLean.KernelLang.Cx, `NumLean.KernelLang.Host.Jit, ``KernelLang.instPairStorageBuffer,
  ``KernelLang.Host.gemm, ``KernelLang.Host.gemmNew,
  -- methods of the storage `Buffer K`, which a method passes on in the structure `ArrayType` and does not call
  ``Buffer.replicate, ``Buffer.ofFn, ``Buffer.ofFnBlocks, ``Buffer.ofArray]

/-- The definitions whose calls are no fault. -/
meta def allowedCallers : List Name := [
  -- the profile classes of `for` loops: their methods are inlined into the loop at every use, no loop calls the instance
  ``HTuple.Range.instForInProfileLeaf, ``HTuple.Range.instEnumForInProfileLeaf, ``HTuple.Range.instEnumForInProfileUnit,
  ``HTuple.Range.instFoldProfileLeaf,
  -- the loop of `ofUFn m f` calls the function `f` of the caller, a closure whoever compiles it
  ``IndexArray.instIndexWordUInt64, ``IndexArray.instIndexWordUInt32, ``instIndexIntegerUInt64, ``instIndexIntegerUInt32,
  -- small tensors of a shape without a generated structure: `ofFn` calls the function of the caller, `const` is made of it
  ``SmallTensor.Float32.ofFn, ``SmallTensor.Float64.ofFn, ``SmallTensor.Float32.const, ``SmallTensor.Float64.const,
  -- rational numbers are objects in any code
  ``SmallTensor.instSmallTensorOpsRat,
  -- an empty array, built once
  ``IndexArray.instInhabited,
  -- decisions, not numerical loops: equality of index arrays, the bounds of a table of the kernel language, of a sparse vector
  ``IndexArray.instDecidableEq, ``KernelLang.Rel.instDecidableTableOk, ``SparseVector.Internal.instDecidableCompactFit,
  ``SparseVector.Internal.instDecidableScatterFit,
  -- the generic loops under a name: the code that runs is another structure (`Kernel/Host/CsimpSwaps.lean`)
  ``instTensorRingOpsBufferComplex32, ``instTensorRingOpsBufferComplex64, ``instTensorTypeBufferFloat32,
  ``instTensorTypeBufferFloat64, ``instTensorScatterAddOpsBufferFloat32,
  ``instTensorScatterAddOpsBufferFloat64, ``instTensorScatterAddOpsBufferComplex32, ``instTensorScatterAddOpsBufferComplex64]

/-- The definitions that still have the fault (`gemm-few-columns`, step 3). -/
meta def notYet : List Name := [
  -- the copies of the models of the complex scalars (`TensorType`)
  ``instComplexModelOpsFloat32BufferComplex32, ``instComplexModelOpsFloat64BufferComplex64,
  -- the copies and the scatter-add
  ``KernelLang.Host.tensorTypeAuto32, ``KernelLang.Host.tensorTypeAuto64, ``KernelLang.Host.tensorScatterAddOpsAuto32,
  ``KernelLang.Host.tensorScatterAddOpsAuto64, ``KernelLang.Host.Cx.tensorScatterAddOpsAuto32,
  ``KernelLang.Host.Cx.tensorScatterAddOpsAuto64]

run_meta do
  let found ← unspecializedInstances `NumLean
  let rest := found.filter fun (_, f) => !allowedCallees.any (·.isPrefixOf f)
  let bad := rest.filter fun (c, _) => !(allowedCallers ++ notYet).contains c
  unless bad.isEmpty do
    throwError "instances with a loop that is not specialized (docs/design/instance-methods.md):\n{
      "\n".intercalate (bad.toList.map fun (c, f) => s!"{c} calls {f}")}"
  -- an exception that nothing needs hides the next fault
  let unused := allowedCallees.filter (fun n => !found.any fun (_, f) => n.isPrefixOf f) ++
    (allowedCallers ++ notYet).filter fun n => !rest.any (·.1 == n)
  unless unused.isEmpty do throwError "exceptions without a finding: {unused}"

end NumLean.Tests.IR.InstanceMethods
