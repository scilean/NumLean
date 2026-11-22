module

public import NumLean.Kernel.Host.GemmFast
public import NumLean.Kernel.Run.LayoutLemmas
public import NumLean.Kernel.Host.Internal.GemmFast
public import NumLean.Kernel.Host.OpsLemmas
public import NumLean.Kernel.Lib.Gemm.EntryLemmas
public import NumLean.Kernel.Lib.Gemm.PackedLemmas
public import NumLean.Kernel.Ops.GemmLemmas
public import NumLean.Kernel.Ops.ScatterLemmas

/-!
# The fast matrix product on the host: it is `Ops.gemmNew`

The theorems about `Host/GemmFast.lean`. The one to use:

* **`Host.Lemmas.gemmNewTile_eq`**: for any codes `L` and through any instance of `KernelOps R`,
  `Host.gemmNewTile L alpha A amap B bmap = Ops.gemmNew alpha A amap B bmap`: the same tensor, for every shape,
  layout and batch, whatever tiles ran. So the theorems about `Ops.gemmNew` hold for it: its entries in every
  model (`Ops.Lemmas.getElem_gemmNew`: `alpha` times the fused fold `Update.fmaSum` over `k`), over `ℝ` it is
  NumLean's `tensorGemmNew` (`Ops.Lemmas.gemmNew_eq_tensorGemmNew`), and the rounding bounds of `Ring/`, which
  are stated for that fold.

* **`Host.Lemmas.gemmTile_eq`**: `Host.gemmTile L alpha beta A amap B bmap C cmap hc
  = Ops.gemm alpha beta A amap B bmap C cmap hc` (with `Host.Lemmas.scatter_plain`: into a
  plain destination of the size of the product, without `beta`, the result is the product). Over `ℝ` this is
  NumLean's `tensorGemm` (`Ops.Lemmas.gemm_eq_tensorGemm`), and the rounding bound of `Ring/` holds for it.

What it stands on:

* `Layout.Lemmas.pos_plain` (`Run/LayoutLemmas.lean`): a plain layout sends the index at the row-major position
  `e` to the entry `e`;
* `Host.Ops.Lemmas.tiledC_eq`, `tiledCP_eq`, `entries_eq`: the compiled launches are `Gemm.tiledC`,
  `Gemm.tiledCP`, `Gemm.entries`; `Host.Ops.Lemmas.getElem_tiledAuto`: packed or not, the tiles give the entries
  of `Gemm.tiledC` (`Gemm.Lemmas.getElem_tiledCP`);
* `Host.Ops.Lemmas.read_rowMajorBuf`: inside the shape, the row-major buffer of an operand is read as its
  gathered tensor;
* `Host.Lemmas.gemmBatch_runHost_eq`: the launch of `gemmBatch` (a product with a batch) is `Ops.gemmNew`;
* `Host.Lemmas.flat_eq_gemmNew`, `Host.Lemmas.reindex_eq_gemmNew`: a matrix whose entries are `alpha` times
  the fused folds of the gathered operands (given flat, or over pairs of indices) is `Ops.gemmNew` without a
  batch;
* `Host.TileCodes.Lemmas.pick_fits`: the tiles that are picked fit the matrix.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

namespace Host

/-! ### The compiled launches are the launches of `Lib/Gemm/Entry.lean` -/

namespace Ops.Lemmas

variable [KernelOps R] {q : Rank} {shape : Shape q}

/-- The compiled `tiledC` is `Gemm.tiledC`. -/
theorem tiledC_eq (T : Tile R) (I J K : Nat) (alpha : R) (A B : AnyBuf R .real) :
    tiledC T I J K alpha A B = Gemm.tiledC T.tm T.tn I J K alpha A B :=
  Code.Lemmas.run_eq_run _ _ _ _ _ _

/-- The compiled `packB` is `Gemm.packB`. -/
theorem packB_eq (T : Tile R) (J K : Nat) (B : AnyBuf R .real) : packB T J K B = Gemm.packB T.tn J K B :=
  Code.Lemmas.run_eq_run _ _ _ _ _ _

/-- The compiled `tiledCP` is `Gemm.tiledCP`. -/
theorem tiledCP_eq (T : Tile R) (mb I J K : Nat) (alpha : R) (A B : AnyBuf R .real) :
    tiledCP T mb I J K alpha A B = Gemm.tiledCP T.tm T.tn mb I J K alpha A B := by
  -- the launch on equal panels is the same launch (the proof of independence follows the panels)
  have key : ∀ (x y : Tensor R (Fin ((J + T.tn - 1) / T.tn * K * T.tn))) (_ : x = y) (Z : Tensor R (Fin (I * J)))
      (h1 : (gemmTileCP T.tm T.tn).Independent ((I : Int), ((J : Int), ((K : Int), (alpha, ()))))
        (A.view, ((AnyBuf.ofTensor x).view, ())) [(Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).1, (J + T.tn - 1) / T.tn, (Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).2] (I * J))
      (h2 : (gemmTileCP T.tm T.tn).Independent ((I : Int), ((J : Int), ((K : Int), (alpha, ()))))
        (A.view, ((AnyBuf.ofTensor y).view, ())) [(Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).1, (J + T.tn - 1) / T.tn, (Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).2] (I * J)),
      (gemmTileCP T.tm T.tn).run ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (AnyBuf.ofTensor x, ()))
          [(Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).1, (J + T.tn - 1) / T.tn, (Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).2] Z h1
        = (gemmTileCP T.tm T.tn).run ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (AnyBuf.ofTensor y, ()))
          [(Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).1, (J + T.tn - 1) / T.tn, (Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).2] Z h2 := by
    intro x y hxy Z h1 h2
    subst hxy
    rfl
  exact (Code.Lemmas.run_eq_run T.pcode _ _ _ _ _).trans (key _ _ (packB_eq T J K B) _ _ _)

/-- **The tiles of `tiledAuto` give the entries of `Gemm.tiledC`**, packed or not: for tiles that fit the matrix,
the entry `(i, j)` is `alpha` times the fused fold over `k`. -/
theorem getElem_tiledAuto (L : TileCodes R) (T : Tile R) (I J K : Nat) (hI : T.tm ≤ I) (hJ : T.tn ≤ J)
    (alpha : R) (A B : AnyBuf R .real) (i : Fin I) (j : Fin J) :
    (tiledAuto L T I J K alpha A B)[(⟨i.val * J + j.val,
        Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt j.isLt⟩ : Fin (I * J))]
      = alpha * Update.fmaSum (fun k => A.view.read (((i.val * K + k : Nat) : Int)))
          (fun k => B.view.read (((k * J + j.val : Nat) : Int))) K := by
  unfold tiledAuto
  split
  · rw [tiledCP_eq]
    exact Gemm.Lemmas.getElem_tiledCP T.tm T.tn _ _ _ _ T.tm_pos T.tn_pos hI hJ alpha _ _ i j
  · rw [tiledC_eq]
    exact Gemm.Lemmas.getElem_tiledC T.tm T.tn _ _ _ T.tm_pos T.tn_pos hI hJ alpha _ _ i j

/-- The compiled `entries` is `Gemm.entries`. -/
theorem entries_eq (c : Code gemmEntryA.toKernel R) (I J K : Nat) (alpha : R) (A B : AnyBuf R .real) :
    entries c I J K alpha A B = Gemm.entries I J K alpha A B :=
  ElemKernel.Lemmas.runHost_eq _ _ _ _ _

/-- **Inside the shape, the row-major buffer of an operand is read as its gathered tensor**: a plain layout
selects the entry `e` at the position `e`. -/
theorem read_rowMajorBuf (L : LibCodes R) {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (e : Nat)
    (he : e < shape.numel) :
    (rowMajorBuf L xs xmap).view.read (e : Int) = (AnyBuf.ofTensor (Layout.gather xs xmap)).view.read (e : Int) := by
  unfold rowMajorBuf
  split
  · rename_i h
    have hlt : e < n := by
      have := FinHTupleMap.Lemmas.eval_toScalar_lt xmap _ (IndexType.fromFin (I := FinHTuple shape) ⟨e, he⟩).isLt
      rw [Layout.Lemmas.pos_plain xmap h ⟨e, he⟩] at this
      exact this
    rw [AnyBuf.Lemmas.read_ofTensor _ ⟨e, he⟩, AnyBuf.Lemmas.read_ofTensor _ ⟨e, hlt⟩,
      Layout.Lemmas.getElem_gather, Tensor.Lemmas.getElem_fin_eq_getElem_nat]
    symm
    apply Tensor.Lemmas.getElem_nat_congr
    exact Layout.Lemmas.pos_plain xmap h ⟨e, he⟩
  · rw [Ops.Lemmas.gather_eq]

end Ops.Lemmas

/-! ### The product -/

variable [KernelOps R] {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}

omit [ROps R] [KernelOps R] in
/-- The tiles that are picked fit the matrix. -/
theorem TileCodes.Lemmas.pick_fits (L : TileCodes R) (I J : Nat) (T : Tile R) (h : L.pick I J = some T) :
    T.tm ≤ I ∧ T.tn ≤ J := by
  have fits : ∀ T : Tile R, T.fits I J = true → T.tm ≤ I ∧ T.tn ≤ J := fun T hT => by
    simpa [Tile.fits] using hT
  unfold TileCodes.pick at h
  split at h
  · rename_i h1
    cases h
    exact fits _ (Bool.and_eq_true_iff.mp h1).2
  · split at h
    · rename_i h1
      cases h
      exact fits _ (Bool.and_eq_true_iff.mp h1).2
    · split at h
      · rename_i h1
        cases h
        exact fits _ h1
      · cases h

/-- **A matrix whose entries are `alpha` times the fused folds of the row-major buffers of the operands is, as
the flat row-major tensor, the batched product without a batch**, in every model. -/
theorem Lemmas.reindex_eq_gemmNew (L : LibCodes R) (hb : bs.numel = 1) {an bn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (P : Tensor R (Fin is.numel × Fin js.numel))
    (hP : ∀ (i : Fin is.numel) (j : Fin js.numel), P[(i, j)]
      = alpha * Update.fmaSum
          (fun k => (Ops.rowMajorBuf L A amap).view.read (((i.val * ks.numel + k : Nat) : Int)))
          (fun k => (Ops.rowMajorBuf L B bmap).view.read (((k * js.numel + j.val : Nat) : Int)))
          ks.numel) :
    P.reindex (J := Fin (bs.prod (is.prod js)).numel) (numel_of_batch_one hb)
      = KernelLang.Ops.gemmNew alpha A amap B bmap := by
  rw [KernelLang.Ops.Internal.gemmNew_eq]
  refine Tensor.Lemmas.ext fun g => ?_
  rw [Tensor.Lemmas.getElem_reindex, KernelLang.Ops.Internal.getElem_gemmNewRef]
  generalize hp : (IndexType.fromFin (Fin.cast (numel_of_batch_one hb).symm (IndexType.toFin g)) :
    Fin is.numel × Fin js.numel) = p
  obtain ⟨i, j⟩ := p
  have hv : i.val * js.numel + j.val = g.val := Internal.val_pair_of_fromFin _ i j hp
  rw [hP]
  obtain ⟨d1, d2, d3⟩ := Internal.div_mod_of_pair hv i.isLt j.isLt
  rw [d1, d2, d3, Nat.mod_eq_of_lt i.isLt]
  congr 1
  refine KernelLang.Ops.Lemmas.fmaSum_congr _ fun k hk => ⟨?_, ?_⟩
  · have e : i.val * ks.numel + k = 0 * (is.numel * ks.numel) + i.val * ks.numel + k := by omega
    rw [← e]
    refine Ops.Lemmas.read_rowMajorBuf L A amap _ ?_
    show _ < bs.numel * (is.numel * ks.numel)
    rw [hb, Nat.one_mul]
    exact Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt hk
  · have e : k * js.numel + j.val = 0 * (ks.numel * js.numel) + k * js.numel + j.val := by omega
    rw [← e]
    refine Ops.Lemmas.read_rowMajorBuf L B bmap _ ?_
    show _ < bs.numel * (ks.numel * js.numel)
    rw [hb, Nat.one_mul]
    exact Nat.mul_add_lt_mul_of_lt_of_lt_right hk j.isLt

/-- **A matrix given flat whose entries are `alpha` times the fused folds of the row-major buffers of the operands
is the batched product without a batch**, in every model. -/
theorem Lemmas.flat_eq_gemmNew (L : LibCodes R) (hb : bs.numel = 1) {an bn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (P : Tensor R (Fin (is.numel * js.numel)))
    (hP : ∀ (i : Fin is.numel) (j : Fin js.numel),
      P[(⟨i.val * js.numel + j.val, Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt j.isLt⟩ : Fin (is.numel * js.numel))]
        = alpha * Update.fmaSum
            (fun k => (Ops.rowMajorBuf L A amap).view.read (((i.val * ks.numel + k : Nat) : Int)))
            (fun k => (Ops.rowMajorBuf L B bmap).view.read (((k * js.numel + j.val : Nat) : Int)))
            ks.numel) :
    P.reindex (J := Fin (bs.prod (is.prod js)).numel) (numel_of_batch_one hb)
      = KernelLang.Ops.gemmNew alpha A amap B bmap := by
  -- the same tensor over pairs of indices
  let Q : Tensor R (Fin is.numel × Fin js.numel) := Tensor.ofFn fun p =>
    P[(⟨p.1.val * js.numel + p.2.val, Nat.mul_add_lt_mul_of_lt_of_lt_right p.1.isLt p.2.isLt⟩ :
      Fin (is.numel * js.numel))]
  have hQ : P.reindex (J := Fin (bs.prod (is.prod js)).numel) (numel_of_batch_one hb)
      = Q.reindex (J := Fin (bs.prod (is.prod js)).numel) (numel_of_batch_one hb) := by
    refine Tensor.Lemmas.ext fun g => ?_
    rw [Tensor.Lemmas.getElem_reindex, Tensor.Lemmas.getElem_reindex, Tensor.Lemmas.getElem_ofFn]
    congr 1
    refine Fin.ext ?_
    have h1 := IndexType.val_toFin_pair
      (IndexType.fromFin (Fin.cast (numel_of_batch_one hb).symm (IndexType.toFin g)) : Fin is.numel × Fin js.numel).1
      (IndexType.fromFin (Fin.cast (numel_of_batch_one hb).symm (IndexType.toFin g)) : Fin is.numel × Fin js.numel).2
    simp only [Prod.mk.eta, IndexType.toFin_fromFin] at h1
    exact h1
  rw [hQ]
  refine Lemmas.reindex_eq_gemmNew L hb alpha A amap B bmap Q fun i j => ?_
  rw [Tensor.Lemmas.getElem_ofFn]
  exact hP i j

/-- **The entry-by-entry product with a batch on the host is `Ops.gemmNew`**: the launch of `gemmBatch` on the
row-major buffers of the operands, in every model. -/
theorem Lemmas.gemmBatch_runHost_eq (L : TileCodes R) {an bn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    gemmBatch.runHost L.lib.gemmBatch (↑is.numel, ↑js.numel, ↑ks.numel, alpha, ())
        (Ops.rowMajorBuf L.lib A amap, Ops.rowMajorBuf L.lib B bmap, ())
        (Fin (bs.prod (is.prod js)).numel)
      = KernelLang.Ops.gemmNew alpha A amap B bmap := by
  rw [KernelLang.Ops.Internal.gemmNew_eq]
  refine Tensor.Lemmas.ext fun g => ?_
  rw [KernelLang.Ops.Internal.getElem_gemmNewRef]
  refine (congrArg (fun t : R^[(bs.prod (is.prod js)).numel] => t[g])
    (ElemKernel.Lemmas.runHost_eq gemmBatch L.lib.gemmBatch _ _ (Fin (bs.prod (is.prod js)).numel))).trans ?_
  refine (ElemKernel.Lemmas.getElem_run gemmBatch _ _ (Fin (bs.prod (is.prod js)).numel) g).trans ?_
  refine (gemmBatch.Lemmas.evalAt_eq is.numel js.numel ks.numel alpha _ _ g.val _).trans ?_
  congr 1
  have hg : g.val < bs.numel * (is.numel * js.numel) := g.isLt
  have hIJ : 0 < is.numel * js.numel := Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.mul_zero] at hg; omega
  have hJ : 0 < js.numel := Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.mul_zero] at hIJ; omega
  have hI : 0 < is.numel := Nat.pos_of_ne_zero fun h0 => by rw [h0, Nat.zero_mul] at hIJ; omega
  have hbq : g.val / (is.numel * js.numel) < bs.numel := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hg)
  have hi : g.val / js.numel % is.numel < is.numel := Nat.mod_lt _ hI
  have hj : g.val % js.numel < js.numel := Nat.mod_lt _ hJ
  refine KernelLang.Ops.Lemmas.fmaSum_congr _ fun k hk => ⟨?_, ?_⟩
  · refine Ops.Lemmas.read_rowMajorBuf L.lib A amap _ ?_
    show _ < bs.numel * (is.numel * ks.numel)
    rw [Nat.add_assoc]
    exact Nat.mul_add_lt_mul_of_lt_of_lt_right hbq (Nat.mul_add_lt_mul_of_lt_of_lt_right hi hk)
  · refine Ops.Lemmas.read_rowMajorBuf L.lib B bmap _ ?_
    show _ < bs.numel * (ks.numel * js.numel)
    rw [Nat.add_assoc]
    exact Nat.mul_add_lt_mul_of_lt_of_lt_right hbq (Nat.mul_add_lt_mul_of_lt_of_lt_right hk hj)

/-- **The product by tiles on the host is `Ops.gemmNew`**: the same tensor for every shape, layout and batch,
whatever the codes and the tiles, through any instance of `KernelOps R`. -/
theorem Lemmas.gemmNewTile_eq (L : TileCodes R) {an bn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    gemmNewTile L alpha A amap B bmap = KernelLang.Ops.gemmNew alpha A amap B bmap := by
  unfold gemmNewTile
  split
  · rename_i hb
    split
    · rename_i T hT
      obtain ⟨hI, hJ⟩ := TileCodes.Lemmas.pick_fits L _ _ T hT
      exact Lemmas.flat_eq_gemmNew L.lib hb alpha A amap B bmap _ fun i j =>
        Ops.Lemmas.getElem_tiledAuto L T _ _ _ hI hJ alpha _ _ i j
    · refine Lemmas.reindex_eq_gemmNew L.lib hb alpha A amap B bmap _ fun i j => ?_
      rw [Ops.Lemmas.entries_eq]
      exact Gemm.Lemmas.getElem_entries _ _ _ alpha _ _ i j
  · exact Lemmas.gemmBatch_runHost_eq L alpha A amap B bmap

/-- **Into a plain destination of the size of the product, without `beta`, the result is the product itself**, in
every model: nothing needs to be put anywhere. -/
theorem Lemmas.scatter_plain {q : Rank} {shape : Shape q} {cn : Nat} (P : R^[shape.numel]) (C : R^[cn])
    (cmap : Layout shape h(cn)) (hc : cmap.Injective) (h : Layout.plain cmap = true) (hn : shape.numel = cn) :
    KernelLang.Ops.scatterOpt none P C cmap hc = P.reindex (J := Fin cn) hn := by
  refine Tensor.Lemmas.ext fun j => ?_
  rw [KernelLang.Ops.Lemmas.getElem_scatterOpt_dest none P C cmap hc ⟨j.val, hn ▸ j.isLt⟩ j
    (Layout.Lemmas.pos_plain cmap h _), Tensor.Lemmas.getElem_reindex]
  rfl

/-- **The product into a destination layout by tiles on the host is `Ops.gemm`**: the same tensor for every
shape, layout, batch and `beta`, through any instance of `KernelOps R`. Over `ℝ` it is NumLean's `tensorGemm`
(`Ops.Lemmas.gemm_eq_tensorGemm`). -/
theorem Lemmas.gemmTile_eq (L : TileCodes R) {an bn cn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : R^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hc : cmap.Injective) :
    gemmTile L alpha beta A amap B bmap C cmap hc = KernelLang.Ops.gemm alpha beta A amap B bmap C cmap hc := by
  unfold gemmTile KernelLang.Ops.gemm
  rw [← Lemmas.gemmNewTile_eq L]
  cases beta with
  | some β => exact Ops.Lemmas.scatterOpt_eq L.lib (some β) _ C cmap hc
  | none =>
    simp only
    split
    · rename_i h
      exact (Lemmas.scatter_plain _ C cmap hc h.1 h.2).symm
    · exact Ops.Lemmas.scatterOpt_eq L.lib none _ C cmap hc

end Host

end NumLean.KernelLang
