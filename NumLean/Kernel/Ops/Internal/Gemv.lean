/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.AxesLemmas
public import NumLean.Kernel.Lib.GatherLemmas
public import NumLean.Kernel.Lib.Reduce.ChunkLemmas
public import NumLean.Kernel.Lib.Reduce.LanesLemmas
public import NumLean.Kernel.Lib.Reduce.RealLemmas
public import NumLean.Kernel.Ops.Gemv
public import NumLean.Kernel.Ops.GemmLemmas
public import NumLean.Kernel.Ops.Internal.Reduce
public import NumLean.Kernel.Ops.UpdateLemmas
public import NumLean.Kernel.Run.BuffersLemmas
public import NumLean.Kernel.Run.LayoutLemmas
public import NumLean.Kernel.Run.LaunchLemmas
public import NumLean.Interface.TensorAlgebraLemmas

/-!
# The matrix-vector product: the proofs

The proofs of the theorems of `Ops/GemvLemmas.lean`, in the namespace `Ops.Internal`, and the forms `…Ref` they
go through. A form `…Ref` is not an operation that a structure calls: it has the tensor of zeros as an extra
argument and does in several launches what the operation does in one, so that a proof can take it apart.

* `Ops.gemvRowsRef lg A amap x xmap zero`, `Ops.gemvNewRef`, `Ops.gemvRef`: **the forms `…Ref` of the products by
  lanes**: `x` gathered, one launch of `gemvLanesN lg` (a group per row) into a tensor of zeros, the scaling by
  `alpha` in place (`scalAll`), the store into `y` (`scatterOpt`); `getElem_gemvRowsRef` (every model),
  `gemvRowsRef_real`,
  `gemvNewRef_eq_tensorGemvNew`, `gemvRef_eq_tensorGemv` (over `ℝ`);
* `posZ_shift`, `posZ_congr`, `tree_congrD`: the position of a layout read from integers that start at an offset or
  agree on the `3 r + 1` it reads, and the halving tree depends on its `2 ^ lg` lanes only;
  `gemvNewByLanes_eq`, `gemvByLanes_eq`: **`gemvNewByLanes` and `gemvByLanes` are `gemvNewRef` and `gemvRef`** in
  every model, for any tensor of zeros (bit for bit on floats);
* `Ops.gemvNewByChunksRef alpha A amap x xmap zero`, `Ops.gemvByChunksRef`: **the forms `…Ref` of the products by
  chunks**:
  the rows of `gemvRowsHost`; `getElem_gemvRowsByChunks`, `gemvRowsByChunks_real`,
  `gemvNewByChunksRef_eq_tensorGemvNew`, `gemvByChunksRef_eq_tensorGemv`;
* `gemvRowsHost`: the rows of the host: one lane for a matrix stored by columns, else `gemvRowsByChunks`; `getElem_gemvNewCols`,
  `gemvNewCols_eq`, `gemvAddCols_eq`: the launches by columns are these rows, scaled and put into `y`;
* `getElem_gemvRowsMat`, `gemvRowsMat_eq`, `getElem_gemvNewMat`,
  `gemvNewMat_eq`, `getElem_run_untouched`, `gemvSetMat_eq`: the launches for a matrix are the rows by chunks;
  `gemvRowsByChunksMat_eq`, `gemvNewByChunks_eq`, `gemvByChunks_eq`: **`gemvNewByChunks` and `gemvByChunks` are
  their forms `…Ref`** with the tensor of zeros they make, in every model.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops

open NumLean.Tensor

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-! ### The forms `…Ref` -/

/-- The rows of `A x`, row-major over `rows`, into `zero`: one launch, a group of `2 ^ lg` lanes per row. -/
@[jit_unfold]
def gemvRowsRef (lg : Nat) {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) : R^[rows.numel] :=
  (gemvLanesN lg (Layout.dims1 amap).length).run ((cols.numel : Int), Env.ints (Layout.ints1 amap) _)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor (Layout.gather x xmap), ())) [rows.numel] zero
    (Reduce.Lemmas.gemvN_independent lg _ _ _ _ _ rows.numel rows.numel)

/-- The fresh product `alpha * A x`, row-major over `rows`. -/
@[jit_unfold]
def gemvNewRef (lg : Nat) {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) : R^[rows.numel] :=
  scalAll alpha (gemvRowsRef lg A amap x xmap zero)

/-- **`y := alpha A x + beta y` through layouts of any rank**: what NumLean's `tensorGemv` takes. -/
@[jit_unfold]
def gemvRef (lg : Nat) {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) (zero : R^[rows.numel]) : R^[yn] :=
  scatterOpt beta (gemvNewRef lg alpha A amap x xmap zero) y ymap hy

/-- The rows of `A x` in the order of the host: one lane for a matrix stored by columns (`gemvRowsRef 0`), else `16` (`gemvRowsByChunks`). -/
@[jit_unfold]
def gemvRowsHost {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) : R^[rows.numel] :=
  if byCols amap then gemvRowsRef 0 A amap x xmap zero else gemvRowsByChunks A amap x xmap zero

/-- The fresh product `alpha * A x`, row-major over `rows`, in the order of the host: what NumLean's
`tensorGemvNew` takes. -/
@[jit_unfold]
def gemvNewByChunksRef {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) : R^[rows.numel] :=
  scalAll alpha (gemvRowsHost A amap x xmap zero)

/-- **`y := alpha A x + beta y` through layouts of any rank, in the order of the host**: what NumLean's
`tensorGemv` takes. -/
@[jit_unfold]
def gemvByChunksRef {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn]) (ymap : Layout rows h(yn)) (hy : ymap.Injective)
    (zero : R^[rows.numel]) : R^[yn] :=
  scatterOpt beta (gemvNewByChunksRef alpha A amap x xmap zero) y ymap hy

end NumLean.KernelLang.Ops

namespace NumLean.KernelLang.Ops.Internal

open NumLean.Tensor NumLean.KernelLang.Ops.Lemmas

/-! ### By lanes -/

section Lanes

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The rows of `gemvRowsRef`, in every model**: the halving tree over the lanes of the row. -/
theorem getElem_gemvRowsRef (lg : Nat) {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) (i : Fin rows.numel) :
    (gemvRowsRef lg A amap x xmap zero)[i]
      = Reduce.tree lg (fun v => Reduce.rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
          (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
          (cols.numel : Int) (2 ^ lg) (i.val : Int) (v : Int)) lg 0 := by
  refine Kernel.Lemmas.getElem_run_of_store (gemvLanesN lg (Layout.dims1 amap).length) _ _ _ _ _ i.val _ i.isLt ?_
  show _ ∈ (gemvLanesN lg (Layout.dims1 amap).length).outStores _
    ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor (Layout.gather x xmap)).view, ())) [rows.numel] 0
  rw [Reduce.Lemmas.outStores_gemvN]
  exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_map.mpr ⟨0, by simp, rfl⟩⟩

end

/-- **Over `ℝ` the row of `gemvRowsRef` is the row of the product.** -/
theorem gemvRowsRef_real {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ]
    (lg : Nat) {an xn : Nat} (A : ℝ^[an]) (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn])
    (xmap : Layout cols h(xn)) (zero : ℝ^[rows.numel]) (ti : FinHTuple rows) :
    (gemvRowsRef lg A amap x xmap zero)[IndexType.toFin ti]
      = ∑ tk : FinHTuple cols,
          A[amap (ti.prod tk).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt amap _ (ti.prod tk).isLt) *
            x[xmap tk.val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ tk.isLt) := by
  rw [getElem_gemvRowsRef, Reduce.Lemmas.tree_eq_sum]
  have h := Reduce.Lemmas.sum_rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
    (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
    cols.numel (2 ^ lg) (by positivity) ((IndexType.toFin ti).val : Int)
  have hL : (((2 ^ lg : Nat)) : Int) = (2 : Int) ^ lg := by push_cast; rfl
  rw [hL] at h
  rw [h, Finset.sum_range (fun k =>
    (AnyBuf.ofTensor A).view.read (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0
      (2 * (Layout.dims1 amap).length) (((IndexType.toFin ti).val : Int) * (cols.numel : Int) + (k : Int))) *
    (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (k : Int)),
    ← FinHTuple.Lemmas.sum_fromFin cols]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hk : (IndexType.toFin (IndexType.fromFin (I := FinHTuple cols) k)).val = k.val := by
    rw [IndexType.toFin_fromFin]
  have pa : ((IndexType.toFin ti).val : Int) * (cols.numel : Int) + (k.val : Int)
      = (((IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).val : Nat) : Int) := by
    rw [Axes.Lemmas.toFin_prod, hk]; push_cast; ring
  have hlt := (IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).isLt
  rw [pa, Axes.Lemmas.posZ_ints1 amap _ hlt]
  have hft : IndexType.fromFin (I := FinHTuple (rows.prod cols))
      ⟨(IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).val, hlt⟩
      = ti.prod (IndexType.fromFin (I := FinHTuple cols) k) := IndexType.fromFin_toFin _
  rw [hft]
  have hx : (AnyBuf.ofTensor (Layout.gather x xmap)).view.read ((k.val : Nat) : Int)
      = x[xmap (IndexType.fromFin (I := FinHTuple cols) k).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _
          (IndexType.fromFin (I := FinHTuple cols) k).isLt) := by
    have h0 := Layout.Lemmas.read_gather x xmap (IndexType.fromFin (I := FinHTuple cols) k)
    simp only [IndexType.toFin_fromFin] at h0
    exact h0
  refine congrArg₂ (· * ·) ?_ hx
  exact AnyBuf.Lemmas.read_ofTensor A ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt amap _
    (ti.prod (IndexType.fromFin (I := FinHTuple cols) k)).isLt⟩

open Classical in
/-- **Over `ℝ`, `gemvRef` is NumLean's `tensorGemv`**, for layouts of any rank, `beta` given or not. -/
theorem gemvRef_eq_tensorGemv {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ] [TensorRingOps Rs ℝ]
    [LawfulTensorRingOps Rs ℝ]
    (lg : Nat) {an xn yn : Nat} (alpha : ℝ) (beta : Option ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (y : ℝ^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) (zero : ℝ^[rows.numel]) :
    gemvRef lg alpha beta A amap x xmap y ymap hy zero
      = TensorRingOps.tensorGemv (Ks := Rs) false alpha beta A amap x xmap y ymap hy := by
  refine Tensor.Lemmas.ext fun j => ?_
  unfold gemvRef gemvNewRef
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat,
    getElem_scatterOpt, TensorRingOps.getElem_tensorGemv]
  split
  · rename_i hi
    rw [getElem_scalAll, gemvRowsRef_real lg]
    cases beta with
    | none => simp [scatterOptValue, starIf]
    | some β =>
      show β * y[j.val] + _ = _ + β * y[j.val]
      rw [add_comm]
      simp [starIf]
  · rfl

/-- **Over `ℝ`, `gemvNewRef` is NumLean's `tensorGemvNew`**, for layouts of any rank and every value of the
conjugation flag. -/
theorem gemvNewRef_eq_tensorGemvNew {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ] [TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ]
    (lg : Nat) {an xn : Nat} (conjA : Bool) (alpha : ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (zero : ℝ^[rows.numel]) :
    gemvNewRef lg alpha A amap x xmap zero = TensorRingOps.tensorGemvNew (Ks := Rs) conjA alpha A amap x xmap := by
  refine Tensor.Lemmas.ext fun g => ?_
  obtain ⟨t, rfl⟩ : ∃ t : FinHTuple rows, g = IndexType.toFin t :=
    ⟨IndexType.fromFin g, (IndexType.toFin_fromFin g).symm⟩
  unfold gemvNewRef
  rw [TensorRingOps.getElem_tensorGemvNew, getElem_scalAll, gemvRowsRef_real lg]
  simp [starIf]

end Lanes

section LanesD

/-- **The position from integers that start at the offset `s`** is the position from the shifted integers. -/
theorem posZ_shift (f : Nat → Int) (r s D B : Nat) (E : Int) :
    Axes.posZ f r (s + D) (s + B) E = Axes.posZ (fun j => f (s + j)) r D B E := by
  unfold Axes.posZ Axes.digitZ
  simp only [Nat.add_assoc]

/-- **The position of a layout over `r` axes reads the integers below `3 r + 1` only.** -/
theorem posZ_congr {f g : Nat → Int} (r : Nat) (h : ∀ j, j < 3 * r + 1 → f j = g j) (E : Int) :
    Axes.posZ f r 0 (2 * r) E = Axes.posZ g r 0 (2 * r) E := by
  unfold Axes.posZ Axes.digitZ
  rw [h (2 * r) (by omega)]
  congr 1
  refine congrArg List.sum (List.map_congr_left fun k _ => ?_)
  have hk := k.isLt
  simp only [Nat.zero_add]
  rw [h (2 * r + 1 + k.val) (by omega), h k.val (by omega), h (r + k.val) (by omega)]

section

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The tree depends on the values of its `2 ^ lg` lanes only, level by level. -/
theorem tree_congrD_aux (lg : Nat) {f f' : Nat → R} (h : ∀ v, v < 2 ^ lg → f v = f' v) :
    ∀ (k : Nat), k ≤ lg → ∀ v, v < 2 ^ (lg - k) → Reduce.tree lg f k v = Reduce.tree lg f' k v
  | 0, _, v, hv => h v (by simpa using hv)
  | k + 1, hk, v, hv => by
    have hs : lg - (k + 1) = lg - 1 - k := by omega
    have h2 : 2 ^ (lg - k) = 2 * 2 ^ (lg - 1 - k) := by rw [← Nat.pow_succ']; congr 1; omega
    rw [hs] at hv
    show (if v < 2 ^ (lg - 1 - k) then Reduce.tree lg f k v + Reduce.tree lg f k (v + 2 ^ (lg - 1 - k))
        else Reduce.tree lg f k v)
      = (if v < 2 ^ (lg - 1 - k) then Reduce.tree lg f' k v + Reduce.tree lg f' k (v + 2 ^ (lg - 1 - k))
        else Reduce.tree lg f' k v)
    rw [ite_eq_left hv, ite_eq_left hv, tree_congrD_aux lg h k (by omega) v (by omega),
      tree_congrD_aux lg h k (by omega) (v + 2 ^ (lg - 1 - k)) (by omega)]

/-- **The halving tree depends on the values of its `2 ^ lg` lanes only.** -/
theorem tree_congrD (lg : Nat) {f f' : Nat → R} (h : ∀ v, v < 2 ^ lg → f v = f' v) :
    Reduce.tree lg f lg 0 = Reduce.tree lg f' lg 0 :=
  tree_congrD_aux lg h lg (Nat.le_refl _) 0 (by simp)

end

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **`gemvNewByLanes` is `gemvNewRef`**, in every model, for any tensor of zeros: the same lanes, the same tree, the same
product with `alpha`. -/
theorem gemvNewByLanes_eq {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (tune : DeviceTune) (zero : R^[rows.numel]) :
    gemvNewByLanes alpha A amap x xmap tune = gemvNewRef (gemvLanesD rows.numel tune) alpha A amap x xmap zero := by
  generalize hlg : gemvLanesD rows.numel tune = lg
  have hrun : gemvNewByLanes alpha A amap x xmap tune
      = (gemvLanesAN lg (Layout.dims1 amap).length (Layout.dims1 xmap).length).runNew
          ((cols.numel : Int), (alpha, Env.ints (gemvInts amap xmap) _))
          (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [rows.numel] rows.numel
          (Reduce.Lemmas.gemvAN_independent lg _ _ _ _ _ _ _ rows.numel rows.numel) := by
    subst hlg
    unfold gemvNewByLanes gemvNewByLanesWith
    exact runNew_congrD _ (by rw [KernelLang.Lemmas.ofList_eq, gemvList_ints]; rfl) _ _ _ _ _
  rw [hrun]
  refine Tensor.Lemmas.ext fun i => ?_
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat]
  unfold gemvNewRef
  rw [← Tensor.Lemmas.getElem_fin_eq_getElem_nat (scalAll alpha _), getElem_scalAll, getElem_gemvRowsRef lg]
  have hst := Reduce.Lemmas.outStores_gemvAN lg (Layout.dims1 amap).length (Layout.dims1 xmap).length
    (cols.numel : Int) alpha (gemvInts amap xmap) (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view rows.numel
  refine (Kernel.Lemmas.getElem_runNew_of_store _ _ _ _ _ _ i.val
    (alpha * Reduce.tree lg (fun v => Reduce.rowLaneX (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view
      (Axes.posZ (gemvInts amap xmap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
      (Axes.posZ (gemvInts amap xmap) (Layout.dims1 xmap).length (3 * (Layout.dims1 amap).length + 1)
        (3 * (Layout.dims1 amap).length + 1 + 2 * (Layout.dims1 xmap).length))
      (cols.numel : Int) (2 ^ lg) (i.val : Int) (v : Int)) lg 0) i.isLt ?_).trans ?_
  · show _ ∈ (gemvLanesAN lg (Layout.dims1 amap).length (Layout.dims1 xmap).length).outStores _
      ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor x).view, ())) [rows.numel] 0
    rw [hst]
    exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_map.mpr ⟨0, by simp, rfl⟩⟩
  · refine congrArg (fun t => alpha * t) (tree_congrD lg fun v hv => ?_)
    -- the layout of `A`: the integers below `3 ra + 1` are those of `A`
    have hA : Axes.posZ (gemvInts amap xmap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length)
        = Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length) :=
      funext fun E => posZ_congr _ (fun j hj => by unfold gemvInts; rw [ite_eq_left hj]) E
    -- the layout of `x`: the integers from `3 ra + 1` on are those of `x`
    have hX : Axes.posZ (gemvInts amap xmap) (Layout.dims1 xmap).length (3 * (Layout.dims1 amap).length + 1)
          (3 * (Layout.dims1 amap).length + 1 + 2 * (Layout.dims1 xmap).length)
        = Axes.posZ (Layout.ints1 xmap) (Layout.dims1 xmap).length 0 (2 * (Layout.dims1 xmap).length) := by
      funext E
      have e1 := posZ_shift (gemvInts amap xmap) (Layout.dims1 xmap).length (3 * (Layout.dims1 amap).length + 1) 0
        (2 * (Layout.dims1 xmap).length) E
      rw [Nat.add_zero] at e1
      rw [e1]
      congr 1
      funext j
      unfold gemvInts
      rw [ite_eq_right (by omega), Nat.add_sub_cancel_left]
    rw [hA, hX]
    have hL : ((2 : Int) ^ lg) = (((2 ^ lg : Nat)) : Int) := by push_cast; rfl
    rw [hL]
    refine Reduce.Lemmas.rowLaneX_eq _ _ _ _ _ cols.numel (2 ^ lg) _ v hv fun k hk => ?_
    rw [Axes.Lemmas.posZ_ints1 xmap k hk]
    refine (AnyBuf.Lemmas.read_ofTensor x ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt xmap _
      (IndexType.fromFin (I := FinHTuple cols) ⟨k, hk⟩).isLt⟩).trans ?_
    refine Eq.trans ?_ (AnyBuf.Lemmas.read_ofTensor (Layout.gather x xmap) ⟨k, hk⟩).symm
    rw [Layout.Lemmas.getElem_gather]
    rfl

/-- **`gemvByLanes` is `gemvRef`**, in every model, for any tensor of zeros. -/
theorem gemvByLanes_eq {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn]) (ymap : Layout rows h(yn)) (hy : ymap.Injective)
    (tune : DeviceTune) (zero : R^[rows.numel]) :
    gemvByLanes alpha beta A amap x xmap y ymap hy tune
      = gemvRef (gemvLanesD rows.numel tune) alpha beta A amap x xmap y ymap hy zero := by
  unfold gemvByLanes gemvRef
  rw [gemvNewByLanes_eq alpha A amap x xmap tune zero]

end LanesD

/-! ### By chunks -/

section Chunks

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The rows of `gemvRowsByChunks`, in every model**: the halving tree over the `16` lanes of the row; the lane `v`
adds the products of the columns `v, v + 16, …`, each by one fused multiply-add, from `0`. -/
theorem getElem_gemvRowsByChunks {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) (i : Fin rows.numel) :
    (gemvRowsByChunks A amap x xmap zero)[i]
      = Reduce.tree 4 (fun v => Reduce.rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
          (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
          (cols.numel : Int) (2 ^ 4) (i.val : Int) (v : Int)) 4 0 := by
  refine Kernel.Lemmas.getElem_run_of_store (gemvChunkN 4 (Layout.dims1 amap).length) _ _ _ _ _ i.val _ i.isLt ?_
  show _ ∈ (gemvChunkN 4 (Layout.dims1 amap).length).outStores _
    ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor (Layout.gather x xmap)).view, ())) [rows.numel] 0
  rw [Reduce.Lemmas.outStores_gemvChunkN]
  exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_map.mpr ⟨0, by simp, rfl⟩⟩

end

/-- **Over `ℝ` the row of `gemvRowsByChunks` is the row of the product.** -/
theorem gemvRowsByChunks_real {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ]
    {an xn : Nat} (A : ℝ^[an]) (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn))
    (zero : ℝ^[rows.numel]) (ti : FinHTuple rows) :
    (gemvRowsByChunks A amap x xmap zero)[IndexType.toFin ti]
      = ∑ tk : FinHTuple cols,
          A[amap (ti.prod tk).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt amap _ (ti.prod tk).isLt) *
            x[xmap tk.val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ tk.isLt) := by
  rw [getElem_gemvRowsByChunks, Reduce.Lemmas.tree_eq_sum]
  have h := Reduce.Lemmas.sum_rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
    (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
    cols.numel (2 ^ 4) (by norm_num) ((IndexType.toFin ti).val : Int)
  have hL : (((2 ^ 4 : Nat)) : Int) = (2 : Int) ^ 4 := by norm_num
  rw [hL] at h
  rw [h, Finset.sum_range (fun k =>
    (AnyBuf.ofTensor A).view.read (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0
      (2 * (Layout.dims1 amap).length) (((IndexType.toFin ti).val : Int) * (cols.numel : Int) + (k : Int))) *
    (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (k : Int)),
    ← FinHTuple.Lemmas.sum_fromFin cols]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hk : (IndexType.toFin (IndexType.fromFin (I := FinHTuple cols) k)).val = k.val := by
    rw [IndexType.toFin_fromFin]
  have pa : ((IndexType.toFin ti).val : Int) * (cols.numel : Int) + (k.val : Int)
      = (((IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).val : Nat) : Int) := by
    rw [Axes.Lemmas.toFin_prod, hk]; push_cast; ring
  have hlt := (IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).isLt
  rw [pa, Axes.Lemmas.posZ_ints1 amap _ hlt]
  have hft : IndexType.fromFin (I := FinHTuple (rows.prod cols))
      ⟨(IndexType.toFin (ti.prod (IndexType.fromFin (I := FinHTuple cols) k))).val, hlt⟩
      = ti.prod (IndexType.fromFin (I := FinHTuple cols) k) := IndexType.fromFin_toFin _
  rw [hft]
  have hx : (AnyBuf.ofTensor (Layout.gather x xmap)).view.read ((k.val : Nat) : Int)
      = x[xmap (IndexType.fromFin (I := FinHTuple cols) k).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _
          (IndexType.fromFin (I := FinHTuple cols) k).isLt) := by
    have h0 := Layout.Lemmas.read_gather x xmap (IndexType.fromFin (I := FinHTuple cols) k)
    simp only [IndexType.toFin_fromFin] at h0
    exact h0
  refine congrArg₂ (· * ·) ?_ hx
  exact AnyBuf.Lemmas.read_ofTensor A ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt amap _
    (ti.prod (IndexType.fromFin (I := FinHTuple cols) k)).isLt⟩

/-- **Over `ℝ` the row of `gemvRowsHost` is the row of the product.** -/
theorem gemvRowsHost_real {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ]
    {an xn : Nat} (A : ℝ^[an]) (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn))
    (zero : ℝ^[rows.numel]) (ti : FinHTuple rows) :
    (gemvRowsHost A amap x xmap zero)[IndexType.toFin ti]
      = ∑ tk : FinHTuple cols,
          A[amap (ti.prod tk).val]'(FinHTupleMap.Lemmas.eval_toScalar_lt amap _ (ti.prod tk).isLt) *
            x[xmap tk.val]'(FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ tk.isLt) := by
  unfold gemvRowsHost
  split
  · exact gemvRowsRef_real 0 A amap x xmap zero ti
  · exact gemvRowsByChunks_real A amap x xmap zero ti

open Classical in
/-- **Over `ℝ`, `gemvByChunksRef` is NumLean's `tensorGemv`**, for layouts of any rank, `beta` given or not. -/
theorem gemvByChunksRef_eq_tensorGemv {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ] [TensorRingOps Rs ℝ]
    [LawfulTensorRingOps Rs ℝ]
    {an xn yn : Nat} (alpha : ℝ) (beta : Option ℝ) (A : ℝ^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (y : ℝ^[yn]) (ymap : Layout rows h(yn)) (hy : ymap.Injective)
    (zero : ℝ^[rows.numel]) :
    gemvByChunksRef alpha beta A amap x xmap y ymap hy zero
      = TensorRingOps.tensorGemv (Ks := Rs) false alpha beta A amap x xmap y ymap hy := by
  refine Tensor.Lemmas.ext fun j => ?_
  unfold gemvByChunksRef gemvNewByChunksRef
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat, Tensor.Lemmas.getElem_fin_eq_getElem_nat,
    getElem_scatterOpt, TensorRingOps.getElem_tensorGemv]
  split
  · rename_i hi
    rw [getElem_scalAll, gemvRowsHost_real]
    cases beta with
    | none => simp [scatterOptValue, starIf]
    | some β =>
      show β * y[j.val] + _ = _ + β * y[j.val]
      rw [add_comm]
      simp [starIf]
  · rfl

/-- **Over `ℝ`, `gemvNewByChunksRef` is NumLean's `tensorGemvNew`**, for layouts of any rank and every value of the
conjugation flag. -/
theorem gemvNewByChunksRef_eq_tensorGemvNew {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt]
    [HasDefaultFlatRepr ℝ Rs] [ArrayType Rs ℝ] [KernelOps ℝ] [TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ]
    {an xn : Nat} (conjA : Bool) (alpha : ℝ) (A : ℝ^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : ℝ^[xn]) (xmap : Layout cols h(xn)) (zero : ℝ^[rows.numel]) :
    gemvNewByChunksRef alpha A amap x xmap zero = TensorRingOps.tensorGemvNew (Ks := Rs) conjA alpha A amap x xmap := by
  refine Tensor.Lemmas.ext fun g => ?_
  obtain ⟨t, rfl⟩ : ∃ t : FinHTuple rows, g = IndexType.toFin t :=
    ⟨IndexType.fromFin g, (IndexType.toFin_fromFin g).symm⟩
  unfold gemvNewByChunksRef
  rw [TensorRingOps.getElem_tensorGemvNew, getElem_scalAll, gemvRowsHost_real]
  simp [starIf]

end Chunks

end NumLean.KernelLang.Ops.Internal

/-! ### A matrix -/

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The rows of `gemvRowsMat`, in every model**: the halving tree over the `16` lanes of the row
(`Reduce.matLane`); the lane `v` adds the products of the columns `v, v + 16, …`, each by one fused multiply-add,
from `0`. -/
theorem Internal.getElem_gemvRowsMat {I K an xn : Nat} (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (i : Fin I) :
    (gemvRowsMat A amap x xmap zero)[i]
      = Reduce.tree 4 (fun v => Reduce.matLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int) (2 ^ 4)
          (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap) (Layout.leafStride xmap)
          (i.val : Int) (v : Int)) 4 0 := by
  refine Kernel.Lemmas.getElem_run_of_store (gemvMatChunk 4) _ _ _ _ _ i.val _ i.isLt ?_
  show _ ∈ (gemvMatChunk 4).outStores _ ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor x).view, ())) [I] 0
  rw [Reduce.Lemmas.outStores_gemvMatChunk]
  exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_map.mpr ⟨0, by simp, rfl⟩⟩

/-- **The lane of a row of a matrix through a layout is the lane of the row-major reading**, for every number of lanes `L`. -/
theorem Internal.matLane_eq_layout {I K an xn : Nat} (L : Nat) (hL : 0 < L) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (i : Fin I) (v : Nat) :
    Reduce.matLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int) (L : Int)
        (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap) (Layout.leafStride xmap)
        (i.val : Int) (v : Int)
      = Reduce.rowLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor (Layout.gather x xmap)).view
          (Axes.posZ (Layout.ints1 amap) (Layout.dims1 amap).length 0 (2 * (Layout.dims1 amap).length))
          (K : Int) (L : Int) (i.val : Int) (v : Int) := by
  refine Reduce.Lemmas.matLane_eq_rowLane _ _ _ _ _ K L hL _ _ _ _ _ _ v (fun e he => ?_) (fun e he => ?_)
  · -- the entry of `A`
    let ti : FinHTuple (HTuple.leaf I) := ⟨.leaf i.val, i.isLt⟩
    let tk : FinHTuple (HTuple.leaf K) := ⟨.leaf e, he⟩
    have hlt := (IndexType.toFin (ti.prod tk)).isLt
    have pa : (i.val : Int) * (K : Int) + (e : Int) = (((IndexType.toFin (ti.prod tk)).val : Nat) : Int) := by
      rw [Axes.Lemmas.toFin_prod]
      show _ = ((e + K * i.val : Nat) : Int)
      push_cast; ring
    rw [pa, Axes.Lemmas.posZ_ints1 amap _ hlt]
    have hft : IndexType.fromFin (I := FinHTuple (HTuple.prod (HTuple.leaf I) (HTuple.leaf K)))
        ⟨(IndexType.toFin (ti.prod tk)).val, hlt⟩ = ti.prod tk := IndexType.fromFin_toFin _
    rw [hft]
    exact congrArg _ (Layout.Lemmas.pos_mat amap i.val e).symm
  · -- the entry of `x`
    let tk : FinHTuple (HTuple.leaf K) := ⟨.leaf e, he⟩
    have h0 := Layout.Lemmas.read_gather x xmap tk
    have hk : ((IndexType.toFin tk).val : Nat) = e := rfl
    rw [hk] at h0
    rw [h0, ← Layout.Lemmas.pos_vec xmap e]
    exact AnyBuf.Lemmas.read_ofTensor x ⟨_, FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ tk.isLt⟩

/-- **For a matrix, `gemvRowsMat` is `gemvRowsByChunks`**: the same tensor, in every model. A lane reads the entries
that the lane of `gemvChunkN4` reads: the entry of `A` at the position of the layout, and the entry of `x` that
the gather puts at the row-major position. -/
theorem Internal.gemvRowsMat_eq {I K an xn : Nat} (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvRowsMat A amap x xmap zero
      = gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero := by
  refine Tensor.Lemmas.ext fun i => ?_
  rw [Internal.getElem_gemvRowsMat]
  refine (Internal.getElem_gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero i).symm ▸ ?_
  refine congrArg (fun lane => Reduce.tree 4 lane 4 0) (funext fun v => ?_)
  have hL : (((2 ^ 4 : Nat)) : Int) = (2 : Int) ^ 4 := by norm_num
  rw [← hL]
  exact Internal.matLane_eq_layout (2 ^ 4) (by norm_num) A amap x xmap i v

/-- **The rows of `gemvNewMat`, in every model**: `alpha` times the halving tree over the `16` lanes of the row
(`Reduce.matLane`). -/
theorem Internal.getElem_gemvNewMat {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (i : Fin I) :
    (gemvNewMat alpha A amap x xmap zero)[i]
      = alpha * Reduce.tree 4 (fun v => Reduce.matLane (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int)
          (2 ^ 4) (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap) (Layout.leafStride xmap)
          (i.val : Int) (v : Int)) 4 0 := by
  refine Kernel.Lemmas.getElem_run_of_store (gemvMatSet 4) _ _ _ _ _ i.val _ i.isLt ?_
  show _ ∈ (gemvMatSet 4).outStores _ ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor x).view, ())) [I] 0
  rw [Reduce.Lemmas.outStores_gemvMatSet]
  exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt,
    List.mem_map.mpr ⟨0, by simp, Prod.ext (by simp) rfl⟩⟩

/-- **For a matrix, `gemvNewMat` is the rows of `gemvRowsByChunks`, scaled by `alpha`**: the same tensor, in every model. -/
theorem Internal.gemvNewMat_eq {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvNewMat alpha A amap x xmap zero
      = scalAll alpha (gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero) := by
  refine Tensor.Lemmas.ext fun i => ?_
  rw [Internal.getElem_gemvNewMat]
  have h1 := Lemmas.getElem_scalAll alpha (gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero) i
  have h2 := Internal.getElem_gemvRowsMat A amap x xmap zero i
  rw [Internal.gemvRowsMat_eq] at h2
  exact (h1.trans (congrArg (alpha * ·) h2)).symm

/-- **An entry that no store of a launch names keeps its initial contents.** -/
theorem Internal.getElem_run_untouched (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m))
    (h : k.Independent params (Ins.views k.sig.bufs ins) gdims m) (j : Fin m)
    (hno : ∀ w ∈ k.outStores params (Ins.views k.sig.bufs ins) gdims 0, w.1 ≠ (j.val : Int)) :
    (k.run params ins gdims init h)[j] = init[j] := by
  rw [Kernel.Lemmas.run_eq, Kernel.Lemmas.getElem_evalTensor,
    Stores.Lemmas.run_of_not_dest _ _ _ _ hno]
  exact KernelLang.Lemmas.initFn_fin init j

/-- **For a matrix, `gemvSetMat` is the fresh product stored through the layout of `y`**: `Ops.scatterOpt none`
of the rows of `gemvRowsByChunks` scaled by `alpha`, whatever tensor of zeros that one stores its rows into. The same tensor, in every model. -/
theorem Internal.gemvSetMat_eq {I K an xn yn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) (zero : R^[I]) :
    gemvSetMat alpha A amap x xmap y ymap hy
      = scatterOpt (shape := .leaf I) none
          (scalAll alpha (gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero)) y ymap hy := by
  refine Tensor.Lemmas.ext fun j => ?_
  -- the index of the row `i` of a vector, and its position in the layout of `y`
  have hfrom : ∀ i : Fin I, (IndexType.fromFin (I := FinHTuple (HTuple.leaf I)) i).val = HTuple.leaf i.val := by
    intro i
    have h1 : IndexType.fromFin (I := FinHTuple (HTuple.leaf I))
        (IndexType.toFin (⟨.leaf i.val, i.isLt⟩ : FinHTuple (HTuple.leaf I))) = ⟨.leaf i.val, i.isLt⟩ :=
      IndexType.fromFin_toFin _
    exact congrArg FinHTuple.val h1
  have hpos : ∀ i : Fin I,
      (((ymap.eval (IndexType.fromFin (I := FinHTuple (HTuple.leaf I)) i).val).toScalar : Nat) : Int)
        = Layout.offZ ymap + (i.val : Int) * Layout.leafStride ymap := by
    intro i
    rw [hfrom i]
    exact Layout.Lemmas.pos_vec ymap i.val
  by_cases hj : ∃ i : Fin I, Layout.offZ ymap + (i.val : Int) * Layout.leafStride ymap = (j.val : Int)
  · obtain ⟨i, hi⟩ := hj
    have hd : (ymap.eval (IndexType.fromFin (I := FinHTuple (HTuple.leaf I)) i).val).toScalar = j.val := by
      have := (hpos i).trans hi
      exact_mod_cast this
    rw [Lemmas.getElem_scatterOpt_dest (shape := .leaf I) none _ y ymap hy i j hd]
    show _ = (scalAll alpha (gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero))[i]
    have hP := Internal.getElem_gemvNewMat alpha A amap x xmap zero i
    rw [Internal.gemvNewMat_eq] at hP
    refine Eq.trans ?_ hP.symm
    refine Kernel.Lemmas.getElem_run_of_store (gemvMatSet 4) _ _ _ _ _ j.val _ j.isLt ?_
    show _ ∈ (gemvMatSet 4).outStores _ ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor x).view, ())) [I] 0
    rw [Reduce.Lemmas.outStores_gemvMatSet]
    exact List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt,
      List.mem_map.mpr ⟨0, by simp, Prod.ext hi rfl⟩⟩
  · rw [Lemmas.getElem_scatterOpt_other (shape := .leaf I) none _ y ymap hy j fun i he => hj ⟨i, by
      rw [← hpos i]; exact congrArg Nat.cast he⟩]
    refine Internal.getElem_run_untouched (gemvMatSet 4) _ _ _ y _ j fun w hw => ?_
    have hw' : w ∈ (gemvMatSet 4).outStores _ ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor x).view, ())) [I] 0 :=
      hw
    rw [Reduce.Lemmas.outStores_gemvMatSet] at hw'
    obtain ⟨g, hg, hw'⟩ := List.mem_flatMap.mp hw'
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hw'
    exact fun he => hj ⟨⟨g, List.mem_range.mp hg⟩, he⟩

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-! ### The choices of the host: `x` gathered, a matrix by columns -/

/-- **The rows of `gemvNewCols`, in every model**: `alpha` times the fused sum of the row, column after column. -/
theorem Internal.getElem_gemvNewCols {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (hc : colOK amap = true) (i : Fin I) :
    (gemvNewCols alpha A amap x xmap zero)[i]
      = alpha * Gemv.colRow (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int) (Layout.offZ amap) (Layout.colStride amap)
          (Layout.offZ xmap) (Layout.leafStride xmap) (i.val : Int) := by
  simp only [colOK, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, decide_eq_true_eq] at hc
  refine Kernel.Lemmas.getElem_run_of_store (gemvCol 32) _ (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) _ _ _ i.val _ i.isLt ?_
  have h := Gemv.Lemmas.mem_colStores (tr := 32) (by decide) hc.2 0
    (fun i => alpha * Gemv.colRow (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int) (Layout.offZ amap) (Layout.colStride amap)
      (Layout.offZ xmap) (Layout.leafStride xmap) i) i.val i.isLt
  rw [Int.zero_add] at h
  exact (Gemv.Lemmas.outStores_col 32 I K _ _ _ _ alpha _ _ _).symm ▸ h

/-- The sum of a row column after column is the one lane of `gemvRowsRef 0`. -/
theorem Internal.colRow_eq {I K an xn : Nat} (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn])
    (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) (hc : colOK amap = true) (i : Fin I) :
    Gemv.colRow (AnyBuf.ofTensor A).view (AnyBuf.ofTensor x).view (K : Int) (Layout.offZ amap) (Layout.colStride amap)
        (Layout.offZ xmap) (Layout.leafStride xmap) (i.val : Int)
      = (gemvRowsRef 0 (rows := .leaf I) (cols := .leaf K) A amap x xmap zero)[i] := by
  simp only [colOK, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, decide_eq_true_eq] at hc
  have h := Internal.matLane_eq_layout 1 (by decide) A amap x xmap i 0
  rw [hc.1.1] at h
  exact h.trans (Internal.getElem_gemvRowsRef 0 (rows := .leaf I) (cols := .leaf K) A amap x xmap zero i).symm

/-- **For a matrix stored by columns, `gemvNewCols` is the scaled rows of the host.** -/
theorem Internal.gemvNewCols_eq {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (hc : colOK amap = true) :
    gemvNewCols alpha A amap x xmap zero = scalAll alpha (gemvRowsHost (rows := .leaf I) (cols := .leaf K) A amap x xmap zero) := by
  refine Tensor.Lemmas.ext fun i => ?_
  rw [Internal.getElem_gemvNewCols alpha A amap x xmap zero hc i, Internal.colRow_eq A amap x xmap zero hc i]
  have hr : gemvRowsHost (rows := .leaf I) (cols := .leaf K) A amap x xmap zero
      = gemvRowsRef 0 (rows := .leaf I) (cols := .leaf K) A amap x xmap zero := ite_eq_left hc
  rw [hr]
  exact (Lemmas.getElem_scalAll alpha (gemvRowsRef 0 (rows := .leaf I) (cols := .leaf K) A amap x xmap zero) i).symm

/-- **An entry that no store of an update in place names keeps its contents.** -/
theorem Internal.getElem_runInPlace_untouched (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real) (h : k.Independent params (Ins.views k.sig.bufs ins) gdims (ins.get j).size)
    (hs : k.InPlace params (Ins.views k.sig.bufs ins) gdims j.idx (ins.get j).size) (i : Fin (ins.get j).size)
    (hno : ∀ w ∈ k.outStores params (Ins.views k.sig.bufs ins) gdims 0, w.1 ≠ (i.val : Int)) :
    (k.runInPlace params ins gdims j h hs)[i] = (ins.get j).tensor[i] := by
  rw [Kernel.Lemmas.getElem_runInPlace, Stores.Lemmas.run_of_not_dest _ _ _ _ hno]
  exact KernelLang.Lemmas.initFn_fin _ i

/-- **For a matrix stored by columns and consecutive entries of `y`, `gemvAddCols` is the fresh product put into `y`**, in every model. -/
theorem Internal.gemvAddCols_eq {I K an xn yn : Nat} (alpha beta : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) (zero : R^[I]) (hc : colOK amap = true) (hs : Layout.leafStride ymap = 1) :
    gemvAddCols alpha beta A amap x xmap y ymap
      = scatterOpt (shape := .leaf I) (some beta) (gemvNewCols alpha A amap x xmap zero) y ymap hy := by
  have hI : 32 ≤ I := by simp only [colOK, Bool.and_eq_true, decide_eq_true_eq] at hc; exact hc.2
  refine Tensor.Lemmas.ext fun j => ?_
  have hpos : ∀ i : Fin I,
      (((ymap.eval (IndexType.fromFin (I := FinHTuple (HTuple.leaf I)) i).val).toScalar : Nat) : Int)
        = Layout.offZ ymap + (i.val : Int) := by
    intro i
    have h1 : IndexType.fromFin (I := FinHTuple (HTuple.leaf I))
        (IndexType.toFin (⟨.leaf i.val, i.isLt⟩ : FinHTuple (HTuple.leaf I))) = ⟨.leaf i.val, i.isLt⟩ :=
      IndexType.fromFin_toFin _
    have hfrom : (IndexType.fromFin (I := FinHTuple (HTuple.leaf I)) i).val = HTuple.leaf i.val := congrArg FinHTuple.val h1
    rw [hfrom]
    have h2 := Layout.Lemmas.pos_vec ymap i.val
    rw [hs, Int.mul_one] at h2
    exact h2
  by_cases hj : ∃ i : Fin I, Layout.offZ ymap + (i.val : Int) = (j.val : Int)
  · obtain ⟨i, hi⟩ := hj
    have hd : (ymap.eval (IndexType.fromFin (I := FinHTuple (HTuple.leaf I)) i).val).toScalar = j.val := by
      have := (hpos i).trans hi
      exact_mod_cast this
    rw [Lemmas.getElem_scatterOpt_dest (shape := .leaf I) (some beta) _ y ymap hy i j hd]
    show _ = ROps.fma beta y[j] (gemvNewCols alpha A amap x xmap zero)[i]
    rw [Internal.getElem_gemvNewCols alpha A amap x xmap zero hc i]
    refine Kernel.Lemmas.getElem_runInPlace_of_store (gemvColAdd 32) _ (AnyBuf.ofTensor y, (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())))
      _ .here _ _ j.val _ j.isLt ?_
    have h := Gemv.Lemmas.mem_colStores (tr := 32) (by decide) hI (Layout.offZ ymap)
      (fun i => ROps.fma beta ((AnyBuf.ofTensor y).view.read (Layout.offZ ymap + i)) (alpha * Gemv.colRow (AnyBuf.ofTensor A).view
        (AnyBuf.ofTensor x).view (K : Int) (Layout.offZ amap) (Layout.colStride amap) (Layout.offZ xmap) (Layout.leafStride xmap) i))
      i.val i.isLt
    rw [hi, AnyBuf.Lemmas.read_ofTensor y j] at h
    exact (Gemv.Lemmas.outStores_colAdd 32 I K _ _ _ _ _ alpha beta _ _ _ _).symm ▸ h
  · rw [Lemmas.getElem_scatterOpt_other (shape := .leaf I) (some beta) _ y ymap hy j fun i he => hj ⟨i, by
      rw [← hpos i]; exact congrArg Nat.cast he⟩]
    refine Internal.getElem_runInPlace_untouched (gemvColAdd 32) _ (AnyBuf.ofTensor y, (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ()))) _ .here _ _ j
      fun w hw => ?_
    have hw' : w ∈ (gemvColAdd 32).outStores _ ((AnyBuf.ofTensor y).view, ((AnyBuf.ofTensor A).view, ((AnyBuf.ofTensor x).view, ()))) _ 0 := hw
    rw [Gemv.Lemmas.outStores_colAdd] at hw'
    obtain ⟨g, -, hw'⟩ := List.mem_flatMap.mp hw'
    obtain ⟨r, -, hw'⟩ := List.mem_flatMap.mp hw'
    split at hw'
    · rename_i hown
      rw [List.mem_singleton.mp hw']
      intro he
      obtain ⟨h1, h2⟩ := Gemm.Internal.start_le I 32 g
      have h0 : 0 ≤ Gemm.tileStart I 32 g + (r.val : Int) := le_trans (by positivity) hown
      have hr := r.isLt
      refine hj ⟨⟨(Gemm.tileStart I 32 g + (r.val : Int)).toNat, by omega⟩, ?_⟩
      dsimp only at he ⊢
      rw [Int.toNat_of_nonneg h0]
      exact he
    · cases hw'

/-- **The launch of `gemvChunkN4` on a buffer that is read as the gathered vector is `gemvRowsByChunks`**: the
lanes of a row read the entries below the number of columns only. -/
theorem Internal.gemvRowsByChunksBuf_eq {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (gx : AnyBuf R .real) (zero : R^[rows.numel])
    (hgx : ∀ e : Nat, e < cols.numel →
      gx.view.read (e : Int) = (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (e : Int)) :
    gemvRowsByChunksBuf A amap gx zero = gemvRowsByChunks A amap x xmap zero := by
  have hl : (fun j => (Layout.ints1List ((Layout.axes1 amap).map (·.1)) (Layout.offZ amap)
      (Axes.strides (Layout.axes1 amap) 0)).getD j 0) = Layout.ints1 amap := Layout.Lemmas.ints1List_ints1 amap
  have he : gemvRowsByChunksBuf A amap gx zero
      = (gemvChunkN4 (Layout.dims1 amap).length).run ((cols.numel : Int), Env.ints (Layout.ints1 amap) _)
        (AnyBuf.ofTensor A, (gx, ())) [rows.numel] zero
        (Reduce.Lemmas.gemvChunkN_independent 4 _ _ _ _ _ rows.numel rows.numel) := by
    unfold gemvRowsByChunksBuf
    simp only [KernelLang.Lemmas.ofList_eq, hl]
    rfl
  rw [he]
  refine Tensor.Lemmas.ext fun i => ?_
  rw [Internal.getElem_gemvRowsByChunks]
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
theorem Internal.gemvRowsByChunks_congr_x {an xn xn' : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (x' : R^[xn']) (xmap' : Layout cols h(xn')) (zero : R^[rows.numel])
    (h : ∀ e : Nat, e < cols.numel → (AnyBuf.ofTensor (Layout.gather x xmap)).view.read (e : Int)
      = (AnyBuf.ofTensor (Layout.gather x' xmap')).view.read (e : Int)) :
    gemvRowsByChunks A amap x xmap zero = gemvRowsByChunks A amap x' xmap' zero := by
  refine Tensor.Lemmas.ext fun i => ?_
  rw [Internal.getElem_gemvRowsByChunks, Internal.getElem_gemvRowsByChunks]
  have hL : (((2 ^ 4 : Nat)) : Int) = (2 : Int) ^ 4 := by norm_num
  congr 1
  funext v
  rw [← hL]
  exact Reduce.Lemmas.rowLane_congr _ _ _ _ cols.numel (2 ^ 4) (by norm_num) _ v h

/-- The rows of `gemvRowsByChunks` on the gathered vector are those on the vector. -/
theorem Internal.gemvRowsByChunks_gather {I K an xn : Nat} (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap (Layout.gather x xmap) (Layout.rowMajor (.leaf K)) zero
      = gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero :=
  Internal.gemvRowsByChunks_congr_x A amap _ _ x xmap zero fun e _ => by rw [Layout.Lemmas.gather_gather_leaf]

/-- **`gemvRowsByChunksMat` is `gemvRowsByChunks`**: the same rows of `A x`, in every model, for shapes of any
rank. -/
theorem Internal.gemvRowsByChunksMat_eq {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) :
    gemvRowsByChunksMat A amap x xmap zero = gemvRowsByChunks A amap x xmap zero := by
  unfold gemvRowsByChunksMat
  split
  · split
    · exact (Internal.gemvRowsMat_eq A _ _ _ _).trans (Internal.gemvRowsByChunks_gather A _ x _ _)
    · exact Internal.gemvRowsMat_eq A _ x _ _
  · exact Internal.gemvRowsByChunksBuf_eq A _ x _ _ _ fun e he => Internal.read_operandD x _ e he

/-- The rows of the host for a matrix that is not stored by columns. -/
theorem Internal.gemvRowsHost_of_not_colOK {I K an xn : Nat} (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) (hc : colOK amap = false) :
    gemvRowsHost (rows := .leaf I) (cols := .leaf K) A amap x xmap zero
      = gemvRowsByChunks (rows := .leaf I) (cols := .leaf K) A amap x xmap zero :=
  ite_eq_right (by show ¬ colOK amap = true; rw [hc]; exact Bool.false_ne_true)

/-- The rows of the host for a matrix that is not stored by columns, or a product over other shapes. -/
theorem Internal.gemvRowsHost_of_not_byCols {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) (hc : byCols amap = false) :
    gemvRowsHost A amap x xmap zero = gemvRowsByChunks A amap x xmap zero :=
  ite_eq_right (by rw [hc]; exact Bool.false_ne_true)

/-- A matrix for which `x` is gathered first is not stored by columns. -/
theorem Internal.colOK_of_xGather {I K an xn : Nat} {amap : Layout (.prod (.leaf I) (.leaf K)) h(an)} {xmap : Layout (.leaf K) h(xn)}
    (h : xGather amap xmap = true) : colOK amap = false := by
  simp only [xGather, Bool.and_eq_true, beq_iff_eq] at h
  simp [colOK, h.1]

/-- The fresh product of a matrix, by rows or by columns, is `gemvNewByChunksRef`. -/
theorem Internal.gemvNewMatOrCols_ref {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    gemvNewMatOrCols alpha A amap x xmap zero
      = gemvNewByChunksRef (rows := .leaf I) (cols := .leaf K) alpha A amap x xmap zero := by
  unfold gemvNewMatOrCols gemvNewByChunksRef
  split
  · rename_i hc
    exact Internal.gemvNewCols_eq alpha A amap x xmap zero hc
  · rename_i hc
    rw [Internal.gemvRowsHost_of_not_colOK A amap x xmap zero (by simpa using hc)]
    exact Internal.gemvNewMat_eq alpha A amap x xmap zero

/-- `gemvNewByChunksRef` on the gathered vector is `gemvNewByChunksRef` on the vector, for a matrix that is not stored by columns. -/
theorem Internal.gemvNewByChunksRef_gather {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I])
    (hc : colOK amap = false) :
    gemvNewByChunksRef (rows := .leaf I) (cols := .leaf K) alpha A amap (Layout.gather x xmap) (Layout.rowMajor (.leaf K)) zero
      = gemvNewByChunksRef (rows := .leaf I) (cols := .leaf K) alpha A amap x xmap zero := by
  unfold gemvNewByChunksRef
  rw [Internal.gemvRowsHost_of_not_colOK _ _ _ _ _ hc, Internal.gemvRowsHost_of_not_colOK _ _ _ _ _ hc, Internal.gemvRowsByChunks_gather]

/-- For a matrix that is not stored by columns the launch into `y` is `gemvByChunksRef` without `beta`. -/
theorem Internal.gemvSetMat_ref {I K an xn yn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) (zero : R^[I]) (hc : colOK amap = false) :
    gemvSetMat alpha A amap x xmap y ymap hy
      = gemvByChunksRef (rows := .leaf I) (cols := .leaf K) alpha none A amap x xmap y ymap hy zero := by
  unfold gemvByChunksRef gemvNewByChunksRef
  rw [Internal.gemvRowsHost_of_not_colOK _ _ _ _ _ hc]
  exact Internal.gemvSetMat_eq alpha A amap x xmap y ymap hy zero

/-- **`gemvNewByChunks` is `gemvNewByChunksRef`** with the tensor of zeros it makes: the same fresh product
`alpha * A x`, in every model. -/
theorem Internal.gemvNewByChunks_eq {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) :
    gemvNewByChunks alpha A amap x xmap = gemvNewByChunksRef alpha A amap x xmap (Tensor.replicate 0) := by
  unfold gemvNewByChunks
  split
  · split
    · rename_i hx
      exact (Internal.gemvNewMatOrCols_ref alpha A _ _ _ _).trans
        (Internal.gemvNewByChunksRef_gather alpha A _ x _ _ (Internal.colOK_of_xGather hx))
    · exact Internal.gemvNewMatOrCols_ref alpha A _ x _ _
  · rename_i hne
    unfold gemvNewByChunksRef
    rw [Internal.gemvRowsHost_of_not_byCols A _ x _ _ (by
      unfold byCols; split
      · exact (hne _ _ _ _ rfl rfl HEq.rfl HEq.rfl HEq.rfl HEq.rfl).elim
      · rfl)]
    exact congrArg (scalAll alpha) (Internal.gemvRowsByChunksBuf_eq A _ x _ _ _ fun e he => Internal.read_operandD x _ e he)

/-- **`gemvByChunks` is `gemvByChunksRef`** with the tensor of zeros it makes: the same `y := alpha A x + beta y`,
in every model. -/
theorem Internal.gemvByChunks_eq {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) :
    gemvByChunks alpha beta A amap x xmap y ymap hy
      = gemvByChunksRef alpha beta A amap x xmap y ymap hy (Tensor.replicate 0) := by
  unfold gemvByChunks
  split
  · split
    · rename_i hx
      have hc := Internal.colOK_of_xGather hx
      cases beta with
      | none =>
        exact (Internal.gemvSetMat_ref alpha A _ _ _ y _ _ _ hc).trans
          (congrArg (fun P => scatterOpt (shape := .leaf _) none P y _ _) (Internal.gemvNewByChunksRef_gather alpha A _ x _ _ hc))
      | some β =>
        exact congrArg (fun P => scatterOpt (shape := .leaf _) (some β) P y _ _)
          ((Internal.gemvNewMatOrCols_ref alpha A _ _ _ _).trans (Internal.gemvNewByChunksRef_gather alpha A _ x _ _ hc))
    · cases beta with
      | none =>
        dsimp only
        split
        · rename_i hc
          exact congrArg (fun P => scatterOpt (shape := .leaf _) none P y _ _) (Internal.gemvNewCols_eq alpha A _ x _ _ hc)
        · rename_i hc
          exact Internal.gemvSetMat_ref alpha A _ x _ y _ _ _ (by simpa using hc)
      | some β =>
        dsimp only
        split
        · rename_i hc
          simp only [Bool.and_eq_true, beq_iff_eq] at hc
          exact (Internal.gemvAddCols_eq alpha β A _ x _ y _ _ (Tensor.replicate 0) hc.1 hc.2).trans
            (congrArg (fun P => scatterOpt (shape := .leaf _) (some β) P y _ _) (Internal.gemvNewCols_eq alpha A _ x _ _ hc.1))
        · exact congrArg (fun P => scatterOpt (shape := .leaf _) (some β) P y _ _) (Internal.gemvNewMatOrCols_ref alpha A _ x _ _)
  · rename_i hne
    unfold gemvByChunksRef gemvNewByChunksRef
    rw [Internal.gemvRowsHost_of_not_byCols A _ x _ _ (by
      unfold byCols; split
      · exact (hne _ _ _ _ _ _ rfl rfl HEq.rfl HEq.rfl HEq.rfl HEq.rfl HEq.rfl HEq.rfl).elim
      · rfl)]
    exact congrArg (fun P => scatterOpt beta P y _ _) (congrArg (scalAll alpha)
      (Internal.gemvRowsByChunksBuf_eq A _ x _ _ _ fun e he => Internal.read_operandD x _ e he))

end Ops

end NumLean.KernelLang
