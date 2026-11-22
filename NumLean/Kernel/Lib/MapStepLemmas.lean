module

public import NumLean.Kernel.Lib.Internal.MapStep

/-!
# One operation of an element-wise map: what a step computes

The theorems about the step kernels `mapStepK c` (`Lib/MapStep.lean`), in the namespace `MapStep.Lemmas`, proved
in `Lib/Internal/MapStep.lean`:

* `countAt`, `destAt`, `valAt`: the work item `i` has one slot, at `od + i`, with the operation of the code on the
  values of its operands (`MapStep.srcVal`), in every model;
* `independent`: the work items store to different places; `inPlace`: a launch may store into the buffer `D` it
  reads (it loads `D` only at its destination);
* `getElem_evalTensorAt`: **an entry of the output of a launch over `e` work items**: the operation of the code at
  the entries `od, …, od + e - 1`, the entry of `D` elsewhere.
-/
