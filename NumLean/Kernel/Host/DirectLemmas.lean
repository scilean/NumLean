module

public import NumLean.Kernel.Host.Direct
public import NumLean.Kernel.Host.AxpySelfLemmas
public import NumLean.Kernel.Host.GerRowsLemmas
public import NumLean.Kernel.Host.OpsLemmas
public import NumLean.Kernel.Host.ReduceFastLemmas

/-!
# Launches on the operands themselves: the operations are the operations

`Host.Ops.Lemmas.axpyP_eq`, `scalP_eq`, `mulP_eq`, `axpySelfP_eq`, `sumByChunksP_eq`, `dotByChunksP_eq`,
`gerByRowsP_eq`: the operation by the launch on the operands is the compiled operation of `Host/Ops.lean`
(`Host/ReduceFast.lean`, …), for any codes, so it is the operation of `Ops/` it is named after.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Ops.Lemmas

open NumLean.Tensor NumLean.KernelLang.Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] {q : Rank} {shape : Shape q}

/-- `axpyP` is the compiled `axpy`, so `Ops.axpy`. -/
theorem axpyP_eq [Direct R] (L : LibCodes R) {n m : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n))
    (ys : R^[m]) (ymap : Layout shape h(m)) (hymap : ymap.Injective) :
    axpyP L a xs xmap ys ymap hymap = KernelLang.Ops.axpy a xs xmap ys ymap hymap := by
  refine Eq.trans ?_ (Lemmas.axpy_eq L a xs xmap ys ymap hymap)
  unfold axpyP
  split
  · split
    · rfl
    · next he =>
      unfold axpy update
      simp only [he, ↓reduceDIte]
      unfold updateWith Family.runInPlaceS
      refine (Direct.axpy1_eq _ _ _ _ _ _ _ _).trans (Eq.symm ?_)
      exact Family.Lemmas.runInPlace_eq L.updAxpy 1
        (a, (Layout.offZ _, (Layout.leafStride _, (Layout.offZ _, (Layout.leafStride _, ())))))
        (AnyBuf.ofTensor ys, (AnyBuf.ofTensor xs, ())) [_] .here _ _
  · rfl

/-- `scalP` is the compiled `scal`, so `Ops.scal`. -/
theorem scalP_eq [Direct R] (L : LibCodes R) {n : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n))
    (hx : xmap.Injective) : scalP L a xs xmap hx = KernelLang.Ops.scal a xs xmap hx := by
  refine Eq.trans ?_ (Lemmas.scal_eq L a xs xmap hx)
  unfold scalP
  split
  · split
    · rfl
    · next he =>
      unfold scal
      simp only [he, ↓reduceDIte]
      unfold scalWith Family.runInPlaceS
      refine (Direct.scal1_eq _ _ _ _ _).trans (Eq.symm ?_)
      exact Family.Lemmas.runInPlace_eq L.scalN 1 (a, (Layout.offZ _, (Layout.leafStride _, ())))
        (AnyBuf.ofTensor xs, ()) [_] .here _ _
  · rfl

/-- `mulP` is the compiled `mul`, so `Ops.mul`. -/
theorem mulP_eq [Direct R] (L : LibCodes R) {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) (hy : ymap.Injective) :
    mulP L xs xmap ys ymap hy = KernelLang.Ops.mul xs xmap ys ymap hy := by
  refine Eq.trans ?_ (Lemmas.mul_eq L xs xmap ys ymap hy)
  unfold mulP
  split
  · split
    · rfl
    · next he =>
      unfold mul update
      simp only [he, ↓reduceDIte]
      unfold updateWith Family.runInPlaceS
      refine (Direct.mul1_eq _ _ _ _ _ _ _ _).trans (Eq.symm ?_)
      exact Family.Lemmas.runInPlace_eq L.updMul 1
        ((0 : R), (Layout.offZ _, (Layout.leafStride _, (Layout.offZ _, (Layout.leafStride _, ())))))
        (AnyBuf.ofTensor ys, (AnyBuf.ofTensor xs, ())) [_] .here _ _
  · rfl

/-- `axpySelfP` is the compiled `axpySelf`, so `Ops.axpySelf`. -/
theorem axpySelfP_eq [Direct R] (F : Family (fun r => (axpySelfN r).toKernel) R) {n : Nat} (a : R) (data : R^[n])
    (srcMap dstMap : Layout shape h(n)) (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) :
    axpySelfP F a data srcMap dstMap hd h = KernelLang.Ops.axpySelf a data srcMap dstMap hd h := by
  refine Eq.trans ?_ (Lemmas.axpySelf_eq F a data srcMap dstMap hd h)
  unfold axpySelfP
  split
  · split
    · rfl
    · next he =>
      unfold axpySelf
      simp only [he, ↓reduceDIte]
      unfold axpySelfWith Family.runInPlaceS
      refine (Direct.axpySelf1_eq _ _ _ _ _ _ _).trans (Eq.symm ?_)
      exact Family.Lemmas.runInPlace_eq F 1
        (a, (Layout.offZ _, (Layout.leafStride _, (Layout.offZ _, (Layout.leafStride _, ())))))
        (AnyBuf.ofTensor data, ()) [_] .here _ _
  · rfl

omit [KernelOps R] in
/-- A launch of a member of a family is the reference. -/
theorem run_eval {fam : Nat → Kernel} (F : Family fam R) (r : Nat) (params : Env R (fam r).sig.params)
    (ins : Ins R (fam r).sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m))
    (h : (fam r).Independent params (Ins.views (fam r).sig.bufs ins) gdims m) :
    F.run r params ins gdims init h = (fam r).evalTensorAt params ins gdims 0 init := by
  let _ : KernelOps R := instKernelOpsDefault
  exact (Family.Lemmas.run_eq_run F r params ins gdims init h).trans
    (Kernel.Lemmas.run_eq (fam r) params ins gdims init h)

omit [KernelOps R] in
/-- The launch of the sum on one normalised axis is the reference of `sumChunkN4 1`. -/
theorem sumByChunksAxes_one (C : ChunkCodes R) {n : Nat} (xs : R^[n]) (N e : Nat) (off s : Int) (zero1 : R^[1]) :
    sumByChunksAxes C xs N off [(e, [s])] zero1
      = (sumChunkN4 1).evalTensorAt ((N : Int), ((1 : Int), ((e : Int), (off, (s, ()))))) (AnyBuf.ofTensor xs, ())
          [1] 0 zero1 := by
  unfold sumByChunksAxes
  exact run_eval C.sumChunkN4 1 _ _ _ _ _

/-- `sumByChunksP` is the compiled `sumByChunksDense`, so `Ops.sumByChunksDense`. -/
theorem sumByChunksP_eq [Direct R] (C : ChunkCodes R) {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) :
    sumByChunksP C xs xmap = KernelLang.Ops.sumByChunksDense xs xmap := by
  refine Eq.trans ?_ (Lemmas.sumByChunksDense_eq C xs xmap)
  unfold sumByChunksP
  split
  · simp only [sumByChunksDense]
    split
    · rfl
    · next e xmap he =>
      unfold sumByChunks
      rw [KernelLang.Ops.Lemmas.one_axes1 xmap he, sumByChunksAxes_one, Direct.sum1_eq]
      rfl
  · rfl

omit [KernelOps R] in
/-- The launch of the dot product on one normalised axis is the reference of `dotChunkN4 1`. -/
theorem dotByChunksAxes_one (C : ChunkCodes R) {n m : Nat} (xs : R^[n]) (ys : R^[m]) (N e : Nat) (offx offy sx sy : Int)
    (zero1 : R^[1]) :
    dotByChunksAxes C xs ys N offx offy [(e, [sx, sy])] zero1
      = (dotChunkN4 1).evalTensorAt ((N : Int), ((1 : Int), ((e : Int), (offx, (sx, (offy, (sy, ())))))))
          (AnyBuf.ofTensor xs, (AnyBuf.ofTensor ys, ())) [1] 0 zero1 := by
  unfold dotByChunksAxes
  exact run_eval C.dotChunkN4 1 _ _ _ _ _

/-- `dotByChunksP` is the compiled `dotByChunksDense`, so `Ops.dotByChunksDense`. -/
theorem dotByChunksP_eq [Direct R] (C : ChunkCodes R) {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) : dotByChunksP C xs xmap ys ymap = KernelLang.Ops.dotByChunksDense xs xmap ys ymap := by
  refine Eq.trans ?_ (Lemmas.dotByChunksDense_eq C xs xmap ys ymap)
  unfold dotByChunksP
  split
  · simp only [dotByChunksDense]
    split
    · rfl
    · next e xmap ymap he =>
      unfold dotByChunks
      rw [show Layout.axes2 xmap ymap = Layout.axes2 xmap ymap from rfl, KernelLang.Ops.Lemmas.one_axes2 xmap ymap he, dotByChunksAxes_one,
        Direct.dot1_eq]
      rfl
  · rfl

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-- `gerByRowsP` is the compiled `gerByRows`, so `Ops.gerByRows`. -/
theorem gerByRowsP_eq [Direct R] (G : GerCodes R) (L : LibCodes R) {an xn yn : Nat} (alpha : R) (x : R^[xn])
    (xmap : Layout rows h(xn)) (y : R^[yn]) (ymap : Layout cols h(yn)) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective) :
    gerByRowsP G L alpha x xmap y ymap A amap ha = KernelLang.Ops.gerByRows alpha x xmap y ymap A amap ha := by
  refine Eq.trans ?_ (Lemmas.gerByRows_eq G L alpha x xmap y ymap A amap ha)
  unfold gerByRowsP
  split
  · next I J xmap ymap amap ha =>
    show _ = gerByRowsMat G alpha x xmap y ymap A amap ha
    unfold gerByRowsMat
    by_cases hcs : Layout.colStride amap ≤ Layout.rowStride amap
    · simp only [hcs, ↓reduceIte]
      unfold gerRowsMat StoreKernel.runInPlaceHost
      refine (Direct.gerRows_eq _ _ _ _ _ _ _ _ _ _ _ _ _).trans (Eq.symm ?_)
      exact Code.Lemmas.runInPlace_eq G.rows _ (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, (AnyBuf.ofTensor y, ())))
        [_] .here _ _
    · simp only [hcs, ↓reduceIte]
      unfold gerColsMat StoreKernel.runInPlaceHost
      refine (Direct.gerCols_eq _ _ _ _ _ _ _ _ _ _ _ _ _).trans (Eq.symm ?_)
      exact Code.Lemmas.runInPlace_eq G.cols _ (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, (AnyBuf.ofTensor y, ())))
        [_] .here _ _
  · next h =>
    unfold gerByRows
    split
    · exact (h _ _ _ _ _ _ rfl HEq.rfl rfl HEq.rfl HEq.rfl HEq.rfl HEq.rfl HEq.rfl).elim
    · rfl

end NumLean.KernelLang.Host.Ops.Lemmas
