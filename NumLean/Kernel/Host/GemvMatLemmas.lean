module

public import NumLean.Kernel.Host.GemvMat
public import NumLean.Kernel.Host.ReduceFastLemmas
public import NumLean.Kernel.Lib.Reduce.ColLemmas
public import NumLean.Kernel.Ops.GemvLemmas

/-!
# The matrix-vector product of a matrix with compiled launches: it is the operation of `Ops/`

The theorems about the operations of `Host/GemvMat.lean`, in the namespace `Host.Ops.Lemmas`: each compiled form,
for any codes, is the operation in the order of the host of `Ops/Gemv.lean`, through any instance of
`KernelOps R`.

* `gemvRowsMat_eq`, `gemvNewMat_eq`, `gemvSetMat_eq`: the compiled `gemvRowsMat`, `gemvNewMat`, `gemvSetMat` are
  `Ops.gemvRowsMat`, `Ops.gemvNewMat`, `Ops.gemvSetMat`;
* `gemvRowsByChunksBuf_eq`: the launch of `gemvChunkN4` on a buffer that is read as the gathered vector is
  `Ops.gemvRowsByChunks`;
* **`gemvRowsByChunksMat_eq`, `gemvNewByChunks_eq`, `gemvByChunks_eq`**: the compiled `gemvRowsByChunksMat`,
  `gemvNewByChunks`, `gemvByChunks` are `Ops.gemvRowsByChunks`, `Ops.gemvNewByChunks`, `Ops.gemvByChunks`.

So the theorems of `Ops/GemvLemmas.lean` (the entries in every model, the equality with NumLean's `TensorRingOps`
over the reals) and the rounding bounds of `Ring/RoundingLemmas.lean` hold for them.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

end

end NumLean.KernelLang.Host

namespace NumLean.KernelLang.Host.Ops

open NumLean.Tensor NumLean.KernelLang.Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The compiled `gemvRowsMat` is `Ops.gemvRowsMat`. -/
theorem Lemmas.gemvRowsMat_eq (M : MatCodes R) {I K an xn : Nat} (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvRowsMat M A amap x xmap zero = KernelLang.Ops.gemvRowsMat A amap x xmap zero := by
  unfold gemvRowsMat
  split
  · exact Code.Lemmas.run_eq_run _ _ _ _ _ _
  · exact Code.Lemmas.run_eq_run M.gemvMatChunk4Narrow _ _ _ _ _

/-- The compiled `gemvNewMat` is `Ops.gemvNewMat`. -/
theorem Lemmas.gemvNewMat_eq (M : MatCodes R) {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvNewMat M alpha A amap x xmap zero = KernelLang.Ops.gemvNewMat alpha A amap x xmap zero := by
  unfold gemvNewMat
  split
  · -- a matrix stored by columns: the rows of `gemvCol`, which are those of `gemvMatSet`
    rename_i hc
    simp only [colOK, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, decide_eq_true_eq] at hc
    obtain ⟨⟨hr, -⟩, hI⟩ := hc
    refine (Code.Lemmas.run_eq_run M.col _ _ _ _ _).trans ?_
    refine Tensor.Lemmas.ext fun i => ?_
    rw [KernelLang.Ops.Lemmas.getElem_gemvNewMat, hr]
    exact Kernel.Lemmas.getElem_run_of_store (gemvCol 32) _ (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) _ _ _
      i.val _ i.isLt (Gemv.Lemmas.col_store_mem 32 I K (by decide) hI _ _ _ _ alpha _ _ i.val i.isLt)
  · split
    · exact Code.Lemmas.run_eq_run _ _ _ _ _ _
    · exact Code.Lemmas.run_eq_run M.gemvMatSet4Narrow _ _ _ _ _

/-- The compiled `gemvSetMat` is `Ops.gemvSetMat`. -/
theorem Lemmas.gemvSetMat_eq (M : MatCodes R) {I K an xn yn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) :
    gemvSetMat M alpha A amap x xmap y ymap hy = KernelLang.Ops.gemvSetMat alpha A amap x xmap y ymap hy := by
  unfold gemvSetMat
  split
  · exact Code.Lemmas.run_eq_run _ _ _ _ _ _
  · exact Code.Lemmas.run_eq_run M.gemvMatSet4Narrow _ _ _ _ _

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-- The compiled launch of the rows on a buffer is the launch of the kernel, for integers given by any equal
function. -/
theorem Lemmas.gemvRunB_eq (C : ChunkCodes R) {an : Nat} (A : R^[an]) (gx : AnyBuf R .real) (r K G : Nat)
    (f g : Nat → Int) (hfg : f = g) (zero : R^[G]) :
    C.gemvChunkN4.run r ((K : Int), Env.ints f _) (AnyBuf.ofTensor A, (gx, ())) [G] zero
        (Reduce.Lemmas.gemvChunkN_independent 4 _ _ _ _ _ G G)
      = (gemvChunkN4 r).run ((K : Int), Env.ints g _) (AnyBuf.ofTensor A, (gx, ())) [G] zero
        (Reduce.Lemmas.gemvChunkN_independent 4 _ _ _ _ _ G G) := by
  subst hfg
  exact Family.Lemmas.run_eq_run _ _ _ _ _ _ _

/-- **The launch of `gemvChunkN4` on a buffer that is read as the gathered vector is `Ops.gemvRowsByChunks`**: the
lanes of a row read the entries below the number of columns only. -/
theorem Lemmas.gemvRowsByChunksBuf_eq (C : ChunkCodes R) {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (gx : AnyBuf R .real) (zero : R^[rows.numel])
    (hgx : ∀ e : Nat, e < cols.numel →
      gx.view.read (e : Int) = (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (e : Int)) :
    gemvRowsByChunksBuf C A amap gx zero = KernelLang.Ops.gemvRowsByChunks A amap x xmap zero := by
  unfold gemvRowsByChunksBuf
  rw [Lemmas.gemvRunB_eq C A gx _ _ _ _ _
    ((Host.Lemmas.getD_axesIntsArr _ _).trans (Host.Lemmas.ints1_eq amap)) zero]
  refine Tensor.Lemmas.ext fun i => ?_
  rw [KernelLang.Ops.Lemmas.getElem_gemvRowsByChunks]
  have hL : (((2 ^ 4 : Nat)) : Int) = (2 : Int) ^ 4 := by norm_num
  have hlane : (fun v : Nat => Reduce.rowLane (AnyBuf.ofTensor A).view gx.view
        (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
        (cols.numel : Int) (2 ^ 4) (i.val : Int) (v : Int))
      = fun v : Nat => Reduce.rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
        (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
        (cols.numel : Int) (2 ^ 4) (i.val : Int) (v : Int) := by
    funext v
    rw [← hL]
    exact Reduce.Lemmas.rowLane_congr _ _ _ _ cols.numel (2 ^ 4) (by norm_num) _ v hgx
  rw [← hlane]
  refine Kernel.Lemmas.getElem_run_of_store (gemvChunkN 4 (Layout.dims1 amap).length) _ _ _ _ _ i.val _ i.isLt ?_
  show _ ∈ (gemvChunkN 4 (Layout.dims1 amap).length).outStores
    ((cols.numel : Int), Env.ints (Layout.ints1 amap) (3 * (Layout.dims1 amap).length + 1))
    ((AnyBuf.ofTensor A).view, (gx.view, ())) [rows.numel] 0
  rw [Reduce.Lemmas.outStores_gemvChunkN]
  exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_map.mpr ⟨0, by simp, rfl⟩⟩

/-- **The rows of `A x` read `x` through its gathered entries only**: two vectors whose gathered entries are
the same give the same rows. In every model. -/
theorem Lemmas.gemvRowsByChunks_congr_x {an xn xn' : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (x' : R^[xn']) (xmap' : Layout cols h(xn')) (zero : R^[rows.numel])
    (h : ∀ e : Nat, e < cols.numel → (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (e : Int)
      = (AnyBuf.ofTensor (Layout.gather x' xmap')).view.read (e : Int)) :
    KernelLang.Ops.gemvRowsByChunks A amap x xmap zero = KernelLang.Ops.gemvRowsByChunks A amap x' xmap' zero := by
  refine Tensor.Lemmas.ext fun i => ?_
  rw [KernelLang.Ops.Lemmas.getElem_gemvRowsByChunks, KernelLang.Ops.Lemmas.getElem_gemvRowsByChunks]
  have hL : (((2 ^ 4 : Nat)) : Int) = (2 : Int) ^ 4 := by norm_num
  congr 1
  funext v
  rw [← hL]
  exact Reduce.Lemmas.rowLane_congr _ _ _ _ cols.numel (2 ^ 4) (by norm_num) _ v h

/-- **A vector and its entries gathered** (read row-major, `Layout.rowMajor`) have the same gathered entries. -/
theorem Lemmas.read_gather_gather (L : LibCodes R) {K xn : Nat} (x : R^[xn]) (xmap : Layout (.leaf K) h(xn))
    (e : Nat) (he : e < K) :
    (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (e : Int)
      = (AnyBuf.ofTensor (Layout.gather (gather L x xmap) (Layout.rowMajor (.leaf K)))).view.read (e : Int) := by
  rw [Lemmas.gather_eq]
  have he' : e < (h(K) : Shape .leaf).numel := he
  rw [AnyBuf.Lemmas.read_ofTensor _ ⟨e, he'⟩, AnyBuf.Lemmas.read_ofTensor _ ⟨e, he'⟩,
    Layout.Lemmas.getElem_gather (Layout.gather x xmap)]
  congr 1
  have hp : Layout.plain (Layout.rowMajor (.leaf K)) = true := by
    simp [Layout.plain, Layout.rowGo, Layout.rowMajor, FinHTupleMap.rowMajorMap, HTupleMap.rowMajorMap,
      HTuple.rowMajorStride]
  apply Fin.ext
  exact (Layout.Lemmas.pos_plain _ hp ⟨e, he'⟩).symm

/-- `gemvRowsMat` on the gathered vector is `Ops.gemvRowsByChunks` of the vector. -/
theorem Lemmas.gemvRowsMat_gather (M : MatCodes R) (L : LibCodes R) {I K an xn : Nat} (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvRowsMat M A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) zero
      = KernelLang.Ops.gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero :=
  (Lemmas.gemvRowsMat_eq M A amap _ _ zero).trans ((KernelLang.Ops.Lemmas.gemvRowsMat_eq A amap _ _ zero).trans
    (Lemmas.gemvRowsByChunks_congr_x A amap x xmap _ _ zero fun e he => Lemmas.read_gather_gather L x xmap e he).symm)

/-- `gemvNewMat` on the gathered vector is `Ops.gemvRowsByChunks` of the vector, scaled. -/
theorem Lemmas.gemvNewMat_gather (M : MatCodes R) (L : LibCodes R) {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvNewMat M alpha A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) zero
      = KernelLang.Ops.scalAll alpha (KernelLang.Ops.gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap
          zero) := by
  rw [Lemmas.gemvNewMat_eq, KernelLang.Ops.Lemmas.gemvNewMat_eq,
    Lemmas.gemvRowsByChunks_congr_x A amap x xmap _ _ zero fun e he => Lemmas.read_gather_gather L x xmap e he]

/-- `gemvSetMat` on the gathered vector is the rows of `Ops.gemvRowsByChunks` of the vector, scaled and stored
through the layout of `y`. -/
theorem Lemmas.gemvSetMat_gather (M : MatCodes R) (L : LibCodes R) {I K an xn yn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) (zero : R^[I]) :
    gemvSetMat M alpha A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) y ymap hy
      = KernelLang.Ops.scatterOpt (shape := .leaf I) none
          (KernelLang.Ops.scalAll alpha (KernelLang.Ops.gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x
            xmap zero)) y ymap hy := by
  rw [Lemmas.gemvSetMat_eq, KernelLang.Ops.Lemmas.gemvSetMat_eq alpha A amap _ _ y ymap hy zero,
    Lemmas.gemvRowsByChunks_congr_x A amap x xmap _ _ zero fun e he => Lemmas.read_gather_gather L x xmap e he]

/-- **The compiled `gemvRowsByChunksMat` is `Ops.gemvRowsByChunks`**: the same rows of `A x`, for shapes of any rank. -/
theorem Lemmas.gemvRowsByChunksMat_eq (M : MatCodes R) (L : LibCodes R) (C : ChunkCodes R) {an xn : Nat} (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) :
    gemvRowsByChunksMat M L C A amap x xmap zero = KernelLang.Ops.gemvRowsByChunks A amap x xmap zero := by
  unfold gemvRowsByChunksMat
  split
  · split
    · exact Lemmas.gemvRowsMat_gather M L A _ x _ _
    · exact (Lemmas.gemvRowsMat_eq M A _ x _ _).trans (KernelLang.Ops.Lemmas.gemvRowsMat_eq A _ x _ _)
  · exact Lemmas.gemvRowsByChunksBuf_eq C A _ x _ _ _ fun e he => Lemmas.read_rowMajorBuf L x _ e he

/-- **The compiled `gemvNewByChunks` is `Ops.gemvNewByChunks`**: the fresh product `alpha * A x`. -/
theorem Lemmas.gemvNewByChunks_eq (M : MatCodes R) (L : LibCodes R) (C : ChunkCodes R) {an xn : Nat} (alpha : R)
    (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) :
    gemvNewByChunks M L C alpha A amap x xmap = KernelLang.Ops.gemvNewByChunks alpha A amap x xmap := by
  refine Eq.trans ?_ (KernelLang.Ops.Internal.gemvNewByChunks_eq alpha A amap x xmap).symm
  unfold gemvNewByChunks
  split
  · split
    · exact Lemmas.gemvNewMat_gather M L alpha A _ x _ _
    · exact (Lemmas.gemvNewMat_eq M alpha A _ x _ _).trans (KernelLang.Ops.Lemmas.gemvNewMat_eq alpha A _ x _ _)
  · unfold KernelLang.Ops.gemvNewByChunksRef
    rw [Lemmas.scalAll_eq, Lemmas.gemvRowsByChunksBuf_eq C A _ x _ _ _ fun e he => Lemmas.read_rowMajorBuf L x _ e he]

/-- **The compiled `gemvByChunks` is `Ops.gemvByChunks`**: `y := alpha A x + beta y` through layouts of any
rank. -/
theorem Lemmas.gemvByChunks_eq (M : MatCodes R) (L : LibCodes R) (C : ChunkCodes R) {an xn yn : Nat} (alpha : R)
    (beta : Option R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn))
    (y : R^[yn]) (ymap : Layout rows h(yn)) (hy : ymap.Injective) :
    gemvByChunks M L C alpha beta A amap x xmap y ymap hy
      = KernelLang.Ops.gemvByChunks alpha beta A amap x xmap y ymap hy := by
  refine Eq.trans ?_ (KernelLang.Ops.Internal.gemvByChunks_eq alpha beta A amap x xmap y ymap hy).symm
  unfold gemvByChunks
  split
  · split
    · cases beta with
      | none => exact Lemmas.gemvSetMat_gather M L alpha A _ x _ y _ _ _
      | some β =>
        exact (Lemmas.scatterOpt_eq L (some β) _ y _ _).trans
          (congrArg (fun P => KernelLang.Ops.scatterOpt (some β) P y _ _) (Lemmas.gemvNewMat_gather M L alpha A _ x _ _))
    · cases beta with
      | none =>
        dsimp only
        split
        · exact (Lemmas.scatterOpt_eq L none _ y _ _).trans
            (congrArg (fun P => KernelLang.Ops.scatterOpt none P y _ _)
              ((Lemmas.gemvNewMat_eq M alpha A _ x _ _).trans (KernelLang.Ops.Lemmas.gemvNewMat_eq alpha A _ x _ _)))
        · exact (Lemmas.gemvSetMat_eq M alpha A _ x _ y _ _).trans
            (KernelLang.Ops.Lemmas.gemvSetMat_eq alpha A _ x _ y _ _ _)
      | some β =>
        exact (Lemmas.scatterOpt_eq L (some β) _ y _ _).trans
          (congrArg (fun P => KernelLang.Ops.scatterOpt (some β) P y _ _)
            ((Lemmas.gemvNewMat_eq M alpha A _ x _ _).trans (KernelLang.Ops.Lemmas.gemvNewMat_eq alpha A _ x _ _)))
  · unfold KernelLang.Ops.gemvByChunksRef KernelLang.Ops.gemvNewByChunksRef
    rw [Lemmas.scatterOpt_eq, Lemmas.scalAll_eq,
      Lemmas.gemvRowsByChunksBuf_eq C A _ x _ _ _ fun e he => Lemmas.read_rowMajorBuf L x _ e he]

end NumLean.KernelLang.Host.Ops
