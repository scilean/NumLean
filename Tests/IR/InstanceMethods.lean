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
instance or a new method cannot bring one (`docs/design/instance-methods.md`). `allowed` names the exceptions with the reason.

`lake exe hostInstanceBench` measures the methods from generic and from concrete code.
-/

@[expose] public section

namespace NumLean.Tests.IR.InstanceMethods

open Lean NumLean.CodegenCheck

/-- Recursions over the axes of a shape, one step per axis: they see neither the storage nor a scalar. -/
meta def perAxis : List Name := [``Tensor.layoutCountRec, ``Tensor.layoutContiguousRec, ``HTuple.map]

/-- The exceptions: the definition whose code calls the loop. -/
meta def allowed : List Name := [
  -- the profile classes of `for` loops: their methods are inlined into the loop at every use, no loop calls the instance
  ``HTuple.Range.instForInProfileLeaf, ``HTuple.Range.instEnumForInProfileLeaf, ``HTuple.Range.instEnumForInProfileUnit,
  ``HTuple.Range.instFoldProfileLeaf,
  -- the loop of `ofUFn m f` calls the function `f` of the caller, a closure whoever compiles it
  ``IndexArray.instIndexWordUInt64, ``IndexArray.instIndexWordUInt32, ``instIndexIntegerUInt64, ``instIndexIntegerUInt32,
  -- small tensors of a shape without a generated structure: `ofFn` calls the function of the caller, `const` is made of it
  ``SmallTensor.Float32.ofFn, ``SmallTensor.Float64.ofFn, ``SmallTensor.Float32.const, ``SmallTensor.Float64.const,
  -- an empty array, built once
  ``IndexArray.instInhabited,
  -- decisions, not numerical loops: equality of index arrays, the bounds of a table of the kernel language, of a sparse vector
  ``IndexArray.instDecidableEq, ``KernelLang.Rel.instDecidableTableOk, ``SparseVector.Internal.instDecidableCompactFit,
  ``SparseVector.Internal.instDecidableScatterFit,
  -- NOT YET: the loops of the complex scalars, of the copies and of the scatter-add are still written in the methods
  ``KernelLang.Host.Cx.tensorRingOpsAuto32, ``KernelLang.Host.Cx.tensorRingOpsAuto64,
  ``instComplexModelOpsFloat32BufferComplex32, ``instComplexModelOpsFloat64BufferComplex64,
  ``KernelLang.Host.tensorTypeAuto32, ``KernelLang.Host.tensorTypeAuto64, ``KernelLang.Host.tensorScatterAddOpsAuto32,
  ``KernelLang.Host.tensorScatterAddOpsAuto64, ``KernelLang.Host.Cx.tensorScatterAddOpsAuto32,
  ``KernelLang.Host.Cx.tensorScatterAddOpsAuto64]

run_meta do
  let bad := (← unspecializedInstances `NumLean).filter fun (i, c) => !allowed.contains i && !perAxis.contains c
  unless bad.isEmpty do
    throwError "instances with a loop that is not specialized (docs/design/instance-methods.md):\n{
      "\n".intercalate (bad.toList.map fun (i, c) => s!"{i} calls {c}")}"

end NumLean.Tests.IR.InstanceMethods
