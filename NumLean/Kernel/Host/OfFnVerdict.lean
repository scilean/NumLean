/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn
public import NumLean.Kernel.Host.Test

/-!
# The verdict of a `Tensor.ofFnK` call

`Tensor.ofFnKVerdict f c` is the verdict (`Host.verdict`) that a launch of `Tensor.ofFnK f c` takes on the host: at the
parameters and the buffers that `compile_ofFn` built for `f`, over the axes of the index type, into one fresh output. A
test of a call site states that it runs without bounds tests (`= .i64In`) by restating `f`, not the tuples of the
kernel. The C test of a launch is `Host.verdict` or safer, so `.i64In` here is what the logic allows, and
`Host.Jit.testedLaunches` is what ran (`docs/design/kernels.md`, "No silent fall-backs").
-/

@[expose] public section

namespace NumLean.Tensor

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh]

/-- **The verdict a launch of `Tensor.ofFnK f c` takes**: `Host.verdict` at the parameters and buffers of `c`, over the
axes of `J`, without a proof of the preconditions of the calls (as `Tensor.ofFnK` launches). -/
def ofFnKVerdict {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
    [ke : KernelElem X R] (f : J → X) (c : OfFnKernel R f := by compile_ofFn) : Host.Verdict :=
  Host.verdict c.kernel.toKernel c.params c.ins sh.toList [axesSize sh.toList * ke.out.outWidth] false

end NumLean.Tensor
