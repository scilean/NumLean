/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.GemvLemmas
public import NumLean.Kernel.Ops.GerLemmas
public import NumLean.Kernel.Host.Ring
public import NumLean.Kernel.Ring.TensorRingOpsLemmas
public import NumLean.Kernel.Ring.ReduceDenseLemmas
public import NumLean.Kernel.Ops.ReduceBlocksLemmas

/-!
# `TensorRingOps` of the host: the laws

* `Host.Lemmas.tensorRingOps_eq`: **the compiled structure is the specification**,
  `Host.tensorRingOps t = Host.tensorRingOpsSpec`, for any tiles and through any instance of `KernelOps R`
  (the two differ in `tensorGer`, `Ops.Lemmas.gerByEntry_eq_gerByRows`, and in the matrix product, `Host/Gemm.lean`);
* `Host.Lemmas.tensorRingOps32_eq`, `tensorRingOps64_eq`: the two structures of the host, for every
  `KernelOps Float32`, `KernelOps Float64`;
* `Host.Lemmas.tensorRingOpsSpec_real_eq`: **over `ℝ` the specification is every lawful `TensorRingOps`** (field
  by field, from the theorems `…_eq_tensor…` of `NumLean/Kernel/Ops/*Lemmas.lean`);
* `Host.Lemmas.lawfulRoundingTensorRingOpsSpec`: `LawfulRoundingTensorRingOps Rs R` for the specification, every
  field as the class states it, for a real scalar with `LawfulRoundingROps` where adding a zero is exact, from the
  bounds of the operations (`Ring/RoundingLemmas.lean`, `Ring/ReduceDenseLemmas.lean`): `axpy_error_le`,
  `axpySelf_error_le`, `scal_error_le`, `mul_error_le`, `gerByEntry_error_le` (the five methods it shares with
  `tensorRingOpsByLanes`), `sumByBlocksDense_error_le`, `dotByBlocksDense_error_le` (`Ops/ReduceBlocksLemmas.lean`), `gemvByChunks_error_le`,
  `gemvNewByChunks_error_le`, `gemm_error_le`, `gemmNew_error_le`;
  `Host.Lemmas.lawfulRoundingTensorRingOps`: the same for `Host.tensorRingOps t`;
* **`Host.Lemmas.lawfulRoundingTensorRingOps32`, `lawfulRoundingTensorRingOps64`**: the rounding laws of the two
  structures of the host.

The compiled structure is not the device structure `tensorRingOpsByLanes` on floats: its four reductions add in
the order of the host (`Ops.sumByBlocksDense`, …), not in the lanes of a device. Both satisfy the same rounding
laws.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Lemmas

open NumLean.Tensor

/-- **The tensor algebra by compiled kernels is its specification** `Host.tensorRingOpsSpec`, for any tiles and through any
instance of `KernelOps R`. -/
theorem tensorRingOps_eq {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [ops : KernelOps R] (t : Ops.GemmTune) :
    (tensorRingOps t : TensorRingOps Rs R) = tensorRingOpsSpec := by
  simp only [tensorRingOps, tensorRingOpsSpec, ← KernelLang.Ops.Lemmas.gerByEntry_eq_gerByRows, Lemmas.gemm_eq, Lemmas.gemmNew_eq]
  rfl

/-- **`Host.tensorRingOps32` is the specification on `Float32`**, through the `KernelOps Float32` of the host. -/
theorem tensorRingOps32_eq : tensorRingOps32 = (tensorRingOpsSpec : TensorRingOps (Buffer Float32) Float32) :=
  tensorRingOps_eq gemmTune32

/-- **`Host.tensorRingOps64` is the specification on `Float64`**, through the `KernelOps Float64` of the host. -/
theorem tensorRingOps64_eq : tensorRingOps64 = (tensorRingOpsSpec : TensorRingOps (Buffer Float64) Float64) :=
  tensorRingOps_eq gemmTune64

section Real

open NumLean.KernelLang.Ops.Lemmas

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

/-- **Over `ℝ` the specification is every lawful `TensorRingOps`**: equal to it, field by field (the theorems
`…_eq_tensor…` of the operations of `Kernel/Ops/`). -/
theorem tensorRingOpsSpec_real_eq [inst : TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ] :
    (tensorRingOpsSpec : TensorRingOps Rs ℝ) = inst := by
  have hstar : ∀ x : ℝ, star x = x := fun _ => rfl
  refine TensorRingOps.Lemmas.ext _ _ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · funext r n shape xs xmap; exact sumByBlocksDense_eq_tensorSum xs xmap
  · funext r m n shape a xs xmap ys ymap hymap; exact axpy_eq_tensorAxpy_real a xs xmap ys ymap hymap
  · funext r n shape a data srcMap dstMap hdst h; exact axpySelf_eq_tensorAxpySelf a data srcMap dstMap hdst h
  · funext r n shape a xs xmap hxmap; exact scal_eq_tensorScal a xs xmap hxmap
  · funext r m n shape xs xmap ys ymap; exact dotByBlocksDense_eq_tensorDot hstar xs xmap ys ymap
  · funext r m n shape xs xmap ys ymap hymap; exact mul_eq_tensorMul xs xmap ys ymap hymap
  · funext an xn yn ra rc rows cols conjA alpha beta A amap x xmap y ymap hymap
    exact gemvByChunks_eq_tensorGemv conjA alpha beta A amap x xmap y ymap hymap
  · funext an xn yn rr rc rows cols alpha x xmap y ymap A amap hamap
    exact gerByEntry_eq_tensorGer alpha x xmap y ymap A amap hamap
  · funext an bn cn rb ri rj rk bs is js ks conjA conjB alpha beta A amap B bmap C cmap hcmap
    exact (gemm_eq_tensorGemm alpha beta A amap B bmap C cmap hcmap).trans
      (TensorRingOps.tensorGemm_conj_eq hstar conjA conjB alpha beta A amap B bmap C cmap hcmap).symm
  · funext an xn ra rc rows cols conjA alpha A amap x xmap
    exact gemvNewByChunks_eq_tensorGemvNew conjA alpha A amap x xmap
  · funext an bn rb ri rj rk bs is js ks conjA conjB alpha A amap B bmap
    exact (gemmNew_eq_tensorGemmNew alpha A amap B bmap).trans
      (TensorRingOps.tensorGemmNew_conj_eq hstar conjA conjB alpha A amap B bmap).symm

end Real

section Rounding

open NumLean.KernelLang.Ops.Lemmas

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [ToReal R] [LawfulRoundingROps R]

/-- **The rounding laws of the specification**, as the class states them, for a real scalar with
`LawfulRoundingROps` where adding a zero is exact: every field is the bound of the operation the method is
(`Ring/RoundingLemmas.lean`, `Ring/ReduceDenseLemmas.lean`). -/
theorem lawfulRoundingTensorRingOpsSpec [KernelOps R] (h0 : AddZeroExact R) :
    @LawfulRoundingTensorRingOps Rs R _ _ _ _ tensorRingOpsSpec :=
  letI : TensorRingOps Rs R := tensorRingOpsSpec
  { tensorSum_error_le := sumByBlocksDense_error_le h0
    tensorDot_error_le := dotByBlocksDense_error_le h0
    tensorScal_error_le := scal_error_le
    tensorMul_error_le := mul_error_le
    tensorAxpy_error_le := axpy_error_le
    tensorAxpySelf_error_le := axpySelf_error_le
    tensorGer_error_le := gerByEntry_error_le
    tensorGemv_error_le := fun _ => gemvByChunks_error_le h0
    tensorGemm_error_le := fun _ _ alpha beta A amap B bmap C cmap hcmap =>
      gemm_error_le alpha beta A amap B bmap C cmap hcmap
    tensorGemvNew_error_le := fun _ => gemvNewByChunks_error_le h0
    tensorGemmNew_error_le := fun _ _ alpha A amap B bmap => gemmNew_error_le alpha A amap B bmap }

/-- **The rounding laws of the tensor algebra by compiled kernels**: `LawfulRoundingTensorRingOps Rs R` for
`Host.tensorRingOps t`, for a real scalar with `LawfulRoundingROps` where adding a zero is exact. -/
theorem lawfulRoundingTensorRingOps [KernelOps R] (h0 : AddZeroExact R) (t : Ops.GemmTune) :
    @LawfulRoundingTensorRingOps Rs R _ _ _ _ (tensorRingOps t) :=
  (tensorRingOps_eq (R := R) (Rs := Rs) t).symm ▸ lawfulRoundingTensorRingOpsSpec h0

end Rounding

/-- **The rounding laws of the tensor algebra by compiled kernels on `Float32`.** -/
theorem lawfulRoundingTensorRingOps32 :
    @LawfulRoundingTensorRingOps (Buffer Float32) Float32 _ _ _ _ tensorRingOps32 :=
  lawfulRoundingTensorRingOps AddZeroExact.of_ieeeBinary gemmTune32

/-- **The rounding laws of the tensor algebra by compiled kernels on `Float64`.** -/
theorem lawfulRoundingTensorRingOps64 :
    @LawfulRoundingTensorRingOps (Buffer Float64) Float64 _ _ _ _ tensorRingOps64 :=
  lawfulRoundingTensorRingOps AddZeroExact.of_ieeeBinary gemmTune64

end NumLean.KernelLang.Host.Lemmas
