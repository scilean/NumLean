module

public import NumLean.Kernel.Host.Internal.MapAuto

/-!
# The element-wise maps of `Float32` and `Float64`: the dispatch is the instance

The theorems about `Host/MapAuto.lean`, in the namespace `Host.Lemmas`, proved in `Host/Internal/MapAuto.lean`:

* `mem_rangeNat_leaf`, `rangeNatInv_leaf`: a layout of one axis of stride `1` reads the entries `o, …, o + e - 1`;
* `mapRange_eq_tensorMap`, `mapRange_eq_tensorZip`: **the compiled steps of the node of a tree that computes `f`
  are the map (zip) of `f`** through such layouts (`ArrayType.tensorMap`, the exact specification);
* `tensorMapAuto_eq`, `tensorZipAuto_eq`: the dispatches are NumLean's loops (`Buffer.tensorMap`,
  `Buffer.tensorZip`) as tensors;
* `tensorKernelOpsAuto32_eq`, `tensorKernelOpsAuto64_eq`: **the structures are the instances**
  `instTensorKernelOpsBufferFloat32`, `…64`, the proof obligation of the `@[csimp]` of `Kernel/Host/MapCode.lean`.
-/
