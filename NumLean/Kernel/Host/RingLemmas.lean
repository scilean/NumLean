module

public import NumLean.Kernel.Host.DirectLemmas
public import NumLean.Kernel.Host.GemmFastLemmas
public import NumLean.Kernel.Host.GemvMatLemmas
public import NumLean.Kernel.Host.OpsLemmas
public import NumLean.Kernel.Host.ReduceFastLemmas
public import NumLean.Kernel.Host.Ring
public import NumLean.Kernel.Ring.TensorRingOpsLemmas
public import NumLean.Kernel.Ring.ReduceDenseLemmas

/-!
# `TensorRingOps` from the compiled kernels: the laws

* `Host.Lemmas.tensorRingOps_eq`: **the structure of the compiled kernels is the model**,
  `Host.tensorRingOps T C = Host.tensorRingOpsModel`, for any codes and through any instance of `KernelOps R`
  (every instance computes the reference semantics, and so does the compiled code: field by field, from the
  theorems of `Host/OpsLemmas.lean`, `Host/ReduceFastLemmas.lean`, `Host/GemmFastLemmas.lean`);
* `Host.Lemmas.tensorRingOps32_eq`, `tensorRingOps64_eq`: the two structures of the host, for every
  `KernelOps Float32`, `KernelOps Float64`;
* `Host.Lemmas.tensorRingOpsModel_real_eq`: **over `ℝ` the model is every lawful `TensorRingOps`** (field by
  field, from the theorems `…_eq_tensor…` of `NumLean/Kernel/Ops/*Lemmas.lean`, the ones the structure of the
  kernels is proved with);
* `Host.Lemmas.lawfulRoundingTensorRingOpsModel`: `LawfulRoundingTensorRingOps Rs R` for the model, every field
  as the class states it, for a real scalar with `LawfulRoundingROps` where adding a zero is exact, from the bounds
  of the operations (`Ring/RoundingLemmas.lean`): the seven fields it shares with `tensorRingOpsOfKernels` have the
  same bounds, the four reductions by chunks their own (`Ops.Lemmas.sumByChunksDense_error_le`, `dotByChunksDense_error_le`,
  `gemvByChunks_error_le`, `gemvNewByChunks_error_le`);
  `Host.Lemmas.lawfulRoundingTensorRingOps`: the same for `Host.tensorRingOps T C`;
* **`Host.Lemmas.lawfulRoundingTensorRingOps32`, `lawfulRoundingTensorRingOps64`**: the rounding laws of the two
  structures of the host.

The compiled structure is not `tensorRingOpsOfKernels` on floats: its four reductions add in the order of the
host (`Ops.sumByChunksDense`, …), not in the lanes of a device. Both satisfy the same rounding laws.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Lemmas

open NumLean.Tensor

/-- **The tensor algebra by compiled kernels is the model**, for any codes and through any instance of
`KernelOps R`. -/
theorem tensorRingOps_eq {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [ops : KernelOps R] [Direct R] (T : TileCodes R) (C : ChunkCodes R)
    (X : XCodes R) : (tensorRingOps T C X : TensorRingOps Rs R) = tensorRingOpsModel := by
  have hg : ∀ {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
      (alpha : R) (beta : Option R) (A : R^[an]) (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn])
      (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (Cm : R^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn))
      (hc : cmap.Injective),
      gemmTile T alpha beta A amap B bmap Cm cmap hc
        = KernelLang.Ops.gemm alpha beta A amap B bmap Cm cmap hc :=
    fun alpha beta A amap B bmap Cm cmap hc => Lemmas.gemmTile_eq T alpha beta A amap B bmap Cm cmap hc
  simp only [tensorRingOps, tensorRingOpsModel, Ops.Lemmas.sumByChunksP_eq, Ops.Lemmas.dotByChunksP_eq,
    Ops.Lemmas.axpyP_eq, Ops.Lemmas.scalP_eq, Ops.Lemmas.mulP_eq, Ops.Lemmas.axpySelfP_eq,
    Ops.Lemmas.gerByRowsP_eq, ← KernelLang.Ops.Lemmas.gerByEntry_eq_gerByRows, Ops.Lemmas.gemvByChunks_eq,
    Ops.Lemmas.gemvNewByChunks_eq, hg, Lemmas.gemmNewTile_eq]
  rfl

/-- **`Host.tensorRingOps32` is the model on `Float32`**, for every `KernelOps Float32` (the interpreter, a
backend). -/
theorem tensorRingOps32_eq (ops : KernelOps Float32) :
    tensorRingOps32 = @tensorRingOpsModel Float32 (Buffer Float32) _ _ _ _ _ ops :=
  tensorRingOps_eq tiles32 chunkCodes32 xcodes32

/-- **`Host.tensorRingOps64` is the model on `Float64`**, for every `KernelOps Float64` (the interpreter, a
backend). -/
theorem tensorRingOps64_eq (ops : KernelOps Float64) :
    tensorRingOps64 = @tensorRingOpsModel Float64 (Buffer Float64) _ _ _ _ _ ops :=
  tensorRingOps_eq tiles64 chunkCodes64 xcodes64

section Real

open NumLean.KernelLang.Ops.Lemmas

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

/-- **Over `ℝ` the model is every lawful `TensorRingOps`**: equal to it, field by field (the theorems the
structure of the kernels is proved with, `KernelLang.Lemmas.tensorRingOpsOfKernels_real_eq`, and those of the
four reductions by chunks). -/
theorem tensorRingOpsModel_real_eq [inst : TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ] :
    (tensorRingOpsModel : TensorRingOps Rs ℝ) = inst := by
  have hstar : ∀ x : ℝ, star x = x := fun _ => rfl
  refine TensorRingOps.Lemmas.ext _ _ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
  · funext r n shape xs xmap; exact sumByChunksDense_eq_tensorSum xs xmap
  · funext r m n shape a xs xmap ys ymap hymap; exact axpy_eq_tensorAxpy_real a xs xmap ys ymap hymap
  · funext r n shape a data srcMap dstMap hdst h; exact axpySelf_eq_tensorAxpySelf a data srcMap dstMap hdst h
  · funext r n shape a xs xmap hxmap; exact scal_eq_tensorScal a xs xmap hxmap
  · funext r m n shape xs xmap ys ymap; exact dotByChunksDense_eq_tensorDot hstar xs xmap ys ymap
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

/-- **The rounding laws of the model**, as the class states them, for a real scalar with `LawfulRoundingROps`
where adding a zero is exact: every field is the bound of the operation the method is (`Ring/RoundingLemmas.lean`);
the seven fields shared with `tensorRingOpsOfKernels` are its bounds, the four reductions by chunks have their
own. -/
theorem lawfulRoundingTensorRingOpsModel [KernelOps R] (h0 : AddZeroExact R) :
    @LawfulRoundingTensorRingOps Rs R _ _ _ _ tensorRingOpsModel :=
  letI : TensorRingOps Rs R := tensorRingOpsModel
  { tensorSum_error_le := sumByChunksDense_error_le h0
    tensorDot_error_le := dotByChunksDense_error_le h0
    tensorScal_error_le := scal_error_le
    tensorMul_error_le := mul_error_le
    tensorAxpy_error_le := axpy_error_le
    tensorAxpySelf_error_le := axpySelf_error_le
    tensorGer_error_le := gerByEntry_error_le
    tensorGemv_error_le := fun _ => gemvByChunks_error_le h0
    tensorGemm_error_le := fun _ _ alpha beta A amap B bmap C cmap hcmap =>
      gemm_error_le alpha beta A amap B bmap C cmap hcmap false
    tensorGemvNew_error_le := fun _ => gemvNewByChunks_error_le h0
    tensorGemmNew_error_le := fun _ _ alpha A amap B bmap => gemmNew_error_le alpha A amap B bmap false }

/-- **The rounding laws of the tensor algebra by compiled kernels**: `LawfulRoundingTensorRingOps Rs R` for
`Host.tensorRingOps T C`, for a real scalar with `LawfulRoundingROps` where adding a zero is exact. -/
theorem lawfulRoundingTensorRingOps [Direct R] (h0 : AddZeroExact R) (T : TileCodes R) (C : ChunkCodes R)
    (X : XCodes R) : @LawfulRoundingTensorRingOps Rs R _ _ _ _ (tensorRingOps T C X) :=
  tensorRingOps_eq (ops := instKernelOpsDefault) T C X ▸ lawfulRoundingTensorRingOpsModel h0

end Rounding

/-- **The rounding laws of the tensor algebra by compiled kernels on `Float32`.** -/
theorem lawfulRoundingTensorRingOps32 :
    @LawfulRoundingTensorRingOps (Buffer Float32) Float32 _ _ _ _ tensorRingOps32 :=
  lawfulRoundingTensorRingOps AddZeroExact.of_ieeeBinary tiles32 chunkCodes32 xcodes32

/-- **The rounding laws of the tensor algebra by compiled kernels on `Float64`.** -/
theorem lawfulRoundingTensorRingOps64 :
    @LawfulRoundingTensorRingOps (Buffer Float64) Float64 _ _ _ _ tensorRingOps64 :=
  lawfulRoundingTensorRingOps AddZeroExact.of_ieeeBinary tiles64 chunkCodes64 xcodes64

end NumLean.KernelLang.Host.Lemmas
