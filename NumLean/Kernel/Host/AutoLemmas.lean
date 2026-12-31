/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.ScalarLoopsLemmas
public import NumLean.Kernel.Host.Auto
public import NumLean.Kernel.Host.DispatchLemmas
public import NumLean.Kernel.Host.RingLemmas
public import NumLean.Rounding.Internal.Host

/-!
# The size-aware tensor algebra of the host: the laws

The laws of any dispatch (`tensorRingOpsDispatch_self`, `lawfulRoundingTensorRingOpsDispatch`)
are in `Host/DispatchLemmas.lean`.

* `Host.Lemmas.tensorRingOpsAuto_eq`: the dispatch over the compiled kernels is the dispatch over the
  specification `Host.tensorRingOpsSpec` (`Host.tensorRingOpsAutoSpec`),
  through any instance of `KernelOps R`; `tensorRingOpsAuto32_eq`, `tensorRingOpsAuto64_eq`;
* `Host.Lemmas.tensorRingOpsAuto32_eq_auto`, `tensorRingOpsAuto64_eq_auto`: the instances of the two scalars, whose loops are
  definitions of their own (`Loops32.ops`, `Loops64.ops`), are `Host.tensorRingOpsAuto` at the decisions and tiles of the scalar;
* `Host.Lemmas.tensorRingOpsAutoSpec_real_eq`: **over `ℝ` the dispatch is every lawful `TensorRingOps`** whose
  storage has the generic instance lawful (the two branches are then the same function);
  `tensorRingOpsDispatch_real_eq` is the form for any two branches that are lawful;
* `Host.Lemmas.lawfulRoundingTensorRingOpsAutoSpec`, `lawfulRoundingTensorRingOpsAuto`: the rounding laws of
  the dispatch over the specification and over the compiled kernels, for a real scalar with `LawfulRoundingROps`
  where adding a zero is exact;
* **`Host.Lemmas.lawfulRoundingTensorRingOpsAuto32`, `lawfulRoundingTensorRingOpsAuto64`**: the rounding laws of
  `Host.tensorRingOpsAuto32` and `Host.tensorRingOpsAuto64`: they hold for any decisions, so for the thresholds
  of every tuning table.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Lemmas

open NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- **The size-aware tensor algebra over the compiled kernels is the one over the specification**, for any decisions and
tiles and through any instance of `KernelOps R`. -/
theorem tensorRingOpsAuto_eq [KernelOps R] (ch : Choice) (t : Ops.GemmTune) :
    (tensorRingOpsAuto ch t : TensorRingOps Rs R) = tensorRingOpsAutoSpec ch := by
  unfold tensorRingOpsAuto tensorRingOpsAutoSpec
  rw [tensorRingOps_eq]

variable [ToReal R] [LawfulRoundingROps R]

/-- **The rounding laws of the size-aware tensor algebra over the specification**, for any decisions, for a real scalar
with `LawfulRoundingROps` where adding a zero is exact. -/
theorem lawfulRoundingTensorRingOpsAutoSpec [KernelOps R] (h0 : AddZeroExact R) (ch : Choice) :
    @LawfulRoundingTensorRingOps Rs R _ _ _ _ (tensorRingOpsAutoSpec ch) :=
  lawfulRoundingTensorRingOpsDispatch ch ArrayType.lawfulRoundingTensorRingOps
    (lawfulRoundingTensorRingOpsSpec h0)

/-- **The rounding laws of the size-aware tensor algebra of the host**, for any decisions and tiles:
`LawfulRoundingTensorRingOps Rs R` for `Host.tensorRingOpsAuto ch t`. -/
theorem lawfulRoundingTensorRingOpsAuto [KernelOps R] (h0 : AddZeroExact R) (ch : Choice) (t : Ops.GemmTune) :
    @LawfulRoundingTensorRingOps Rs R _ _ _ _ (tensorRingOpsAuto ch t) := by
  unfold tensorRingOpsAuto
  exact lawfulRoundingTensorRingOpsDispatch ch ArrayType.lawfulRoundingTensorRingOps
    (lawfulRoundingTensorRingOps h0 t)

end

/-- `Host.tensorRingOpsAuto32` is `Host.tensorRingOpsAuto` at the decisions and the tiles of `Float32`: `Loops32.ops` are the
generic loops. -/
theorem tensorRingOpsAuto32_eq_auto : tensorRingOpsAuto32 = tensorRingOpsAuto choice32 gemmTune32 := by
  unfold tensorRingOpsAuto32 tensorRingOpsAuto
  rw [NumLean.Lemmas.loops32_eq, NumLean.Lemmas.realLoops_eq fun _ => rfl]

/-- `Host.tensorRingOpsAuto64` is `Host.tensorRingOpsAuto` at the decisions and the tiles of `Float64`: `Loops64.ops` are the
generic loops. -/
theorem tensorRingOpsAuto64_eq_auto : tensorRingOpsAuto64 = tensorRingOpsAuto choice64 gemmTune64 := by
  unfold tensorRingOpsAuto64 tensorRingOpsAuto
  rw [NumLean.Lemmas.loops64_eq, NumLean.Lemmas.realLoops_eq fun _ => rfl]

/-- **`Host.tensorRingOpsAuto32` is the dispatch over the specification on `Float32`**. -/
theorem tensorRingOpsAuto32_eq :
    tensorRingOpsAuto32 = (tensorRingOpsAutoSpec choice32 : TensorRingOps (Buffer Float32) Float32) :=
  tensorRingOpsAuto32_eq_auto.trans (tensorRingOpsAuto_eq choice32 gemmTune32)

/-- **`Host.tensorRingOpsAuto64` is the dispatch over the specification on `Float64`**. -/
theorem tensorRingOpsAuto64_eq :
    tensorRingOpsAuto64 = (tensorRingOpsAutoSpec choice64 : TensorRingOps (Buffer Float64) Float64) :=
  tensorRingOpsAuto64_eq_auto.trans (tensorRingOpsAuto_eq choice64 gemmTune64)

section Real

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

/-- **Over `ℝ` a dispatch between two lawful structures is every lawful `TensorRingOps`**: a lawful structure is
determined by its laws, so the two branches are the same function. Here the branch for the big problems is the
specification `Host.tensorRingOpsSpec`. -/
theorem tensorRingOpsDispatch_real_eq (ch : Choice) (small : TensorRingOps Rs ℝ)
    (hs : @LawfulTensorRingOps Rs ℝ _ _ _ _ small) [inst : TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ] :
    tensorRingOpsDispatch ch small tensorRingOpsSpec = inst := by
  have e1 : (tensorRingOpsSpec : TensorRingOps Rs ℝ) = inst := tensorRingOpsSpec_real_eq
  have e2 : (tensorRingOpsSpec : TensorRingOps Rs ℝ) = small :=
    @tensorRingOpsSpec_real_eq Rs Rt _ _ _ _ small hs
  exact tensorRingOpsDispatch_eq_of_eq ch (e2.symm.trans e1) e1

/-- **Over `ℝ` the size-aware tensor algebra is every lawful `TensorRingOps`**, on a storage where the generic
instance is lawful (`Array ℝ`): nothing depends on the size class. -/
theorem tensorRingOpsAutoSpec_real_eq (ch : Choice)
    (hg : @LawfulTensorRingOps Rs ℝ _ _ _ _ instTensorRingOpsOfArrayType) [inst : TensorRingOps Rs ℝ]
    [LawfulTensorRingOps Rs ℝ] : (tensorRingOpsAutoSpec ch : TensorRingOps Rs ℝ) = inst :=
  tensorRingOpsDispatch_real_eq ch _ hg

end Real

/-- **The rounding laws of the size-aware tensor algebra of `Float32`.** -/
theorem lawfulRoundingTensorRingOpsAuto32 :
    @LawfulRoundingTensorRingOps (Buffer Float32) Float32 _ _ _ _ tensorRingOpsAuto32 := by
  rw [tensorRingOpsAuto32_eq_auto]
  exact lawfulRoundingTensorRingOpsAuto AddZeroExact.of_ieeeBinary choice32 gemmTune32

/-- **The rounding laws of the size-aware tensor algebra of `Float64`.** -/
theorem lawfulRoundingTensorRingOpsAuto64 :
    @LawfulRoundingTensorRingOps (Buffer Float64) Float64 _ _ _ _ tensorRingOpsAuto64 := by
  rw [tensorRingOpsAuto64_eq_auto]
  exact lawfulRoundingTensorRingOpsAuto AddZeroExact.of_ieeeBinary choice64 gemmTune64

end NumLean.KernelLang.Host.Lemmas
