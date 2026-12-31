/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Internal.Dispatch
public import NumLean.Kernel.Ring.TensorRingOpsLemmas

/-!
# The dispatch of the host: the laws

* `Host.Lemmas.tensorRingOpsDispatch_self`: a dispatch between a structure and itself is that structure, for any
  scalar and any decisions; `tensorRingOpsDispatch_eq_of_eq`: between two equal structures;
* `Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`: **a dispatch between two structures that satisfy the
  rounding laws satisfies them**, for any decisions (every call runs one of the two, on the arguments of the
  call; the proof is in `Host/Internal/Dispatch.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Lemmas

open NumLean.Tensor

section

variable {Rs R : Type} [RingOps R] [Star R] [ArrayType Rs R] [HasDefaultFlatRepr R Rs]

/-- **A dispatch between a structure and itself is that structure**, whatever the decisions. -/
theorem tensorRingOpsDispatch_self (ch : Choice) (a : TensorRingOps Rs R) :
    tensorRingOpsDispatch ch a a = a := by
  refine TensorRingOps.Lemmas.ext _ _ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ <;>
    · funext
      exact ite_self _

/-- A dispatch between two equal structures is that structure. -/
theorem tensorRingOpsDispatch_eq_of_eq (ch : Choice) {small big a : TensorRingOps Rs R} (hs : small = a)
    (hb : big = a) : tensorRingOpsDispatch ch small big = a := by
  subst hs
  subst hb
  exact tensorRingOpsDispatch_self ch _

end

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [ToReal R]

/-- **A dispatch between two structures that satisfy the rounding laws satisfies them**, for any decisions:
every call runs the method of one of the two on its own arguments, and the laws are stated call by call. -/
theorem lawfulRoundingTensorRingOpsDispatch (ch : Choice) {small big : TensorRingOps Rs R}
    (hs : @LawfulRoundingTensorRingOps Rs R _ _ _ _ small) (hb : @LawfulRoundingTensorRingOps Rs R _ _ _ _ big) :
    @LawfulRoundingTensorRingOps Rs R _ _ _ _ (tensorRingOpsDispatch ch small big) :=
  Internal.lawfulRoundingTensorRingOpsDispatch ch hs hb

end

end NumLean.KernelLang.Host.Lemmas
