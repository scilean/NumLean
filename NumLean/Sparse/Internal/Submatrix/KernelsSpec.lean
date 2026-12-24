/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Sparse.Internal.Submatrix.Kernels
public import NumLean.Tensor.Internal.Offsets.Select.KernelsSpec
public import NumLean.Sparse.Internal.Submatrix.Segments
public import NumLean.Mathlib.Data.Fintype.BigOperators
public import NumLean.Mathlib.Data.List.Filter
public import NumLean.Tensor.Internal.CountOffsetsSpec
public import NumLean.Sparse.SparseVectorLemmas

/-!
# What the submatrix kernel computes

The kernel of `Kernels.lean` on the stores of the pointers and of the indices of a compressed layout `L` (linked by
`hlp` and `hlx`), under the fit facts (`nnz` and the sizes below `USize.size`). The loops are the segmented selection
of `Tensor/Internal/Offsets/Select/`, whose laws (`toNat_get_selectCounts`, `toList_selectSources`,
`selectKeep_read`) are stated on offsets, a lookup map of inner indices, the selected segments and a rank table; here
they are the pointers of the pattern (`p.pointers`), its inner indices (`p.indices`), the positions of `outerSel`
(`outerSel.indices`) and the rank table of `innerSel` (`rankOffsets`, `Rank.lean`):

* `toNat_get_selectionTable`: the words of a selection are its positions;
* `toNat_get_rankTable`: the words of the rank table are the entries of
  `SparseVector.Pattern.Internal.rank` (`Rank.lean`), through `countOffsetsKernel_eq`, since
  `countOffsetsKernel` returns the table under the size facts (`countOffsetsKernel_selectionTable`);
* `toNat_uget_selectPointers`: the output pointer `o'` is the pointer `o'` of
  `CompressedLayout.Internal.submatrixFormula` (`getElem_pointers_submatrixFormula`), where the output entry
  type holds the values up to `nnz` (`hμ`);
* `selectSources_eq_formula`: the fill holds, segment by segment in stored order, the sources `keptSources`, each
  below `nnz`;
* `selectInner_eq_formula`: the gather through the sources has the new inner indices of `submatrixFormula`
  (`getElem_indices_submatrixFormula`).
-/

@[expose] public section

namespace NumLean

namespace CompressedPattern.Internal

open IndexInteger IndexArray.Internal Tensor.Internal Tensor.Offsets.Internal SparseVector.Pattern.Internal
open NumLean.Tensor.Lemmas

variable {ι κ μ : Type} [IndexInteger ι] [IndexInteger κ] [IndexInteger μ]

/-! ### The tables -/

/-- The words of a selection are its positions, where the length fits a `USize`. -/
theorem toNat_get_selectionTable {n : Nat} (p : SparseVector.Pattern n) (hn : n < USize.size) (k : Nat)
    (hk : k < (selectionTable p).size) :
    ((selectionTable p).get k hk).toNat = p.indices.table[k]'(by simpa [selectionTable] using hk) :=
  IndexArray.Lemmas.toNat_get_toBuffer64Wrapping p.indices.table ⟨k, _⟩
    (Nat.lt_of_lt_of_le (p.indices.bounded _) (Nat.le_trans (Nat.le_of_lt hn) USize.size_le))

/-- Under the size facts, `countOffsetsKernel` on the words of `p` at `UInt64` returns the rank table: the
same two passes. -/
theorem countOffsetsKernel_selectionTable {n : Nat} (p : SparseVector.Pattern n) (hfit : CountFit n p.nnz) :
    countOffsetsKernel (ι := UInt64) UInt64 (selectionTable p) (IndexArray.Lemmas.size_toBuffer64Wrapping p.indices.table) n =
      some (wrap (ι := UInt64) (rankTable p _ rfl hfit).1 (rankTable p _ rfl hfit).2) := by
  unfold countOffsetsKernel
  rw [dite_eq_left_of_eq_true (eq_true hfit)]
  exact dite_eq_left_of_eq_true (eq_true (rankTable p _ rfl hfit).2)

/-- The words of the rank table of `p` are the entries of `rank p`. -/
theorem toNat_get_rankTable {n : Nat} (p : SparseVector.Pattern n) (words : Buffer UInt64)
    (hwords : words = selectionTable p) (hfit : CountFit n p.nnz) (j : Nat) (hj : j < n + 1) :
    ((rankTable p words hwords hfit).1.get j (by rw [(rankTable p words hwords hfit).2]; exact hj)).toNat =
      (rank p)[j] := by
  subst hwords
  have hn64 : n < 2 ^ 64 := Nat.lt_of_lt_of_le hfit.1 USize.size_le
  have hlk : Quot.mk _ (wrap (ι := UInt64) (selectionTable p) (IndexArray.Lemmas.size_toBuffer64Wrapping p.indices.table)) =
      p.indices.table :=
    IndexArray.Lemmas.ofBuffer_toBuffer64Wrapping p.indices.table fun i => Nat.lt_trans (p.indices.bounded i) hn64
  have hμ : ∀ v, v < p.nnz + 1 → toNat (ofNatUSize v v.toUSize : UInt64) = v :=
    fun v hv => toNat_ofNatUSize_uint64_of_le (bound := p.nnz + 1) (by have := hfit.2; omega) v hv
  have e := countOffsetsKernel_eq UInt64 p.indices.table _ _ hlk n p.indices.bounded hμ
    (countOffsetsKernel_selectionTable p hfit)
  have ej := congrArg (fun x : IndexArray (n + 1) => x[(⟨j, hj⟩ : Fin (n + 1))]) e
  rw [IndexArray.Lemmas.getElem_ofFn] at ej
  refine ej.trans ?_
  change _ = (Tensor.countOffsets n p.indices.table p.indices.bounded)[(⟨j, hj⟩ : Fin (n + 1))]
  rw [Tensor.Lemmas.getElem_countOffsets]

end CompressedPattern.Internal

namespace CompressedLayout.Internal

open IndexInteger IndexArray.Internal CompressedPattern.Internal Tensor.Internal Tensor.Offsets.Internal
open SparseVector.Pattern.Internal
open NumLean.Tensor.Lemmas

universe u

variable {X : Type u} {Ks : Type} {K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K]
  [HasFlatRepr X Ks nX] {nOuter nInner : Nat} {μ : Type} [IndexInteger μ]

/-- **The pointers of the submatrix.** From counters `o'` equal to the numbers of the kept positions of the
segments `outerSel[o']` (`hcounts`, which `toNat_get_selectCounts` gives), the output pointer `o'` of
`selectPointers` is the pointer `o'` of `submatrixFormula L outerSel innerSel`, where `μ` holds the values up
to `nnz` (`hμ`). -/
theorem toNat_uget_selectPointers [Zero X] (L : CompressedLayout X nOuter nInner)
    (outerSel : SparseVector.Pattern nOuter) (innerSel : SparseVector.Pattern nInner)
    (counts : Buffer UInt64) (m : USize) (hm' : m.toNat = outerSel.nnz) (hm : m.toNat ≤ counts.size)
    (hcounts : ∀ o' : Fin outerSel.nnz,
      (counts.get o'.1 (by omega)).toNat = (keptInSegment L.pattern.pointers L.pattern.indices (rankOffsets innerSel) outerSel[o']).length)
    (hnnz : L.pattern.nnz < USize.size)
    (hμ : ∀ v, v < L.pattern.nnz + 1 → toNat (ofNatUSize v v.toUSize : μ) = v) (cap : Nat)
    (o' : Fin (outerSel.nnz + 1)) (ho' : o'.1.toUSize.toNat < size (selectPointers μ counts m hm cap)) :
    toNat (uget (selectPointers μ counts m hm cap) o'.1.toUSize ho') =
      (submatrixFormula L outerSel innerSel).pattern.pointers.table[o'] := by
  rw [getElem_pointers_submatrixFormula, Fin.sum_filter_castSucc_lt]
  let C : Nat → Nat := fun i =>
    if h : i < outerSel.nnz then (keptInSegment L.pattern.pointers L.pattern.indices (rankOffsets innerSel) outerSel[(⟨i, h⟩ : Fin _)]).length else 0
  have hC : ∀ (i : Nat), i < m.toNat → (toList (ι := UInt64) counts).getD i 0 = C i := by
    intro i hi
    rw [getD_toList_uint64 counts i (by omega) (by have := m.toNat_lt_size; omega)]
    simp only [C, show i < outerSel.nnz by omega, ↓reduceDIte]
    exact hcounts ⟨i, by omega⟩
  have hiu : o'.1.toUSize.toNat = o'.1 := USize.toNat_toUSize_of_lt _ (by have := m.toNat_lt_size; omega)
  have htot : ∑ i ∈ Finset.range m.toNat, C i ≤ L.pattern.nnz := by
    rw [hm']
    refine le_of_eq_of_le ?_ (sum_length_keptInSegment_le L.pattern.pointers L.pattern.indices
      outerSel.indices (rankOffsets innerSel) (SparseVector.Lemmas.Pattern.getElem_injective outerSel))
    rw [← Fin.sum_univ_eq_sum_range C outerSel.nnz]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [C, i.2, ↓reduceDIte]
    rfl
  have h0 : toNat (ofNatUSize 0 0 : μ) = 0 := hμ 0 (Nat.succ_pos _)
  -- the pointers are the running totals of the counters
  have hL : toList (selectPointers μ counts m hm cap) = _ :=
    toList_prefixLoop_of_le (κ := UInt64) counts m hm C hC L.pattern.nnz hnnz hμ htot
      (push (emptyWithCapacity (ι := μ) cap) (ofNatUSize 0 0)) (by rw [size_push, size_emptyWithCapacity]; rfl)
      (by rw [toList_push, toList_emptyWithCapacity, h0, List.nil_append])
  rw [← getElem_toList, List.getElem_of_eq hL, List.getElem_map, List.getElem_range, hiu]

/-- **The sources against the formula.** Under the hypotheses of `toList_selectSources`, on the layout `L`:
the buffer of the sources has one entry per source, entry `t` the source `t` (`keptSources`), so below
`L.pattern.nnz`. -/
theorem selectSources_eq_formula (L : CompressedLayout X nOuter nInner)
    (outerSel : SparseVector.Pattern nOuter) (innerSel : SparseVector.Pattern nInner)
    {ι κ : Type} [IndexInteger ι] [IndexInteger κ]
    {sp : Store ι} {hp : size sp = nOuter + 1} {sx : Store κ} {hx : size sx = L.pattern.nnz}
    (hlp : Quot.mk _ (wrap sp hp) = L.pattern.pointers.table) (hlx : Quot.mk _ (wrap sx hx) = L.pattern.indices.table)
    (hnnz : L.pattern.nnz < USize.size) (hnInner : nInner < USize.size)
    (rows : Buffer UInt64) (hrs : rows.size = outerSel.nnz)
    (hrow : ∀ (o' : Nat) (h : o' < outerSel.nnz),
      (rows.get o' (by rw [hrs]; exact h)).toNat = outerSel.indices.table[o'])
    (ranks : Buffer UInt64) (hks : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1),
      (ranks.get j (by rw [hks]; exact hj)).toNat = (SparseVector.Pattern.Internal.rank innerSel)[j])
    (nseg ni nx no : USize) (hnseg' : nseg.toNat = nOuter) (hnx' : nx.toNat = L.pattern.nnz)
    (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rows.size), (rows.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rows.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (hm : no.toNat = outerSel.nnz) (cap : Nat) :
    let b := selectSources sp sx rows ranks nseg ni nx no hnseg hrows hno hni hj hnx cap
    b.size = (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).length ∧
      (∀ (t : Nat) (ht : t < (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).length)
        (hu : t.toUSize.toNat < b.size),
        (b.uget t.toUSize hu).toNat = ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t]).1 ∧
          (b.uget t.toUSize hu).toNat < L.pattern.nnz) := by
  intro b
  have hL : toList (ι := UInt64) b = (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).map Fin.val :=
    toList_selectSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)
      (SparseVector.Lemmas.Pattern.getElem_injective outerSel) hlp hlx hnnz hnInner rows hrs hrow ranks hks hranks nseg ni nx no
      hnseg' hnx' hnseg hrows hno hni hj hnx hm cap
  have hs2 : b.size = (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).length := by
    have := length_toList (ι := UInt64) b
    rw [hL, List.length_map] at this
    exact this.symm
  refine ⟨hs2, fun t ht hu => ?_⟩
  have htu : t.toUSize.toNat = t :=
    USize.toNat_toUSize_of_lt _ (Nat.lt_of_lt_of_le ht ((length_keptSources_le L.pattern.pointers
      L.pattern.indices outerSel.indices (rankOffsets innerSel)
      (SparseVector.Lemmas.Pattern.getElem_injective outerSel)).trans_lt hnnz).le)
  have hv : (b.uget t.toUSize hu).toNat = ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t]).1 := by
    have hget := getElem_toList (ι := UInt64) b t.toUSize hu
    have h1 : t.toUSize.toNat < (toList (ι := UInt64) b).length := by rw [length_toList]; exact hu
    have e2 : (toList (ι := UInt64) b)[t.toUSize.toNat]'h1 =
        ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t]).1 := by
      rw [List.getElem_of_eq hL h1, List.getElem_map]
      simp only [htu]
    exact hget.symm.trans e2
  exact ⟨hv, by rw [hv]; exact ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t]).2⟩

/-- **The new inner indices against the formula.** From a buffer `b` of the sources of the submatrix (`hbs`,
`hbe`, which `selectSources_eq_formula` gives) and the table `ranks` of the words of `rank innerSel`, the gather
`selectInner` has `nnz` entries of the formula, entry `t` its inner index `t`
(`getElem_indices_submatrixFormula`). `μ` holds the ranks (`hμ`). -/
theorem selectInner_eq_formula [Zero X] (L : CompressedLayout X nOuter nInner)
    (outerSel : SparseVector.Pattern nOuter) (innerSel : SparseVector.Pattern nInner)
    {κ : Type} [IndexInteger κ] {sx : Store κ} {hx : size sx = L.pattern.nnz}
    (hlx : Quot.mk _ (wrap sx hx) = L.pattern.indices.table) (hnnz : L.pattern.nnz < USize.size)
    (hnInner : nInner < USize.size) (ranks : Buffer UInt64) (hks : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1),
      (ranks.get j (by rw [hks]; exact hj)).toNat = (SparseVector.Pattern.Internal.rank innerSel)[j])
    (ni : USize) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (nx : USize)
    (hnx : nx.toNat ≤ size sx) (b : Buffer UInt64)
    (hbs : b.size = (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).length)
    (hbe : ∀ (t : Nat) (ht : t < (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).length)
      (hu : t.toUSize.toNat < b.size),
      (b.uget t.toUSize hu).toNat = ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t]).1)
    (hs : ∀ (t : USize) (ht : t.toNat < b.size), (b.uget t ht).toUSize < nx)
    (hμ : ∀ v, v < innerSel.nnz + 1 → toNat (ofNatUSize v v.toUSize : μ) = v) :
    size (selectInner μ sx ranks ni hni hj nx hnx b hs) =
        (submatrixFormula L outerSel innerSel).pattern.nnz ∧
      ∀ (t : Fin (submatrixFormula L outerSel innerSel).pattern.nnz)
        (ht : t.1.toUSize.toNat < size (selectInner μ sx ranks ni hni hj nx hnx b hs)),
        toNat (uget (selectInner μ sx ranks ni hni hj nx hnx b hs) t.1.toUSize ht) =
          (submatrixFormula L outerSel innerSel).pattern.indices.table[t] := by
  have hsize : size (selectInner μ sx ranks ni hni hj nx hnx b hs) = b.size := size_ofUFn _ _
  refine ⟨hsize.trans (hbs.trans (nnz_submatrixFormula L outerSel innerSel).symm), fun t ht => ?_⟩
  have htl : t.1 < (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel)).length :=
    nnz_submatrixFormula L outerSel innerSel ▸ t.2
  have hu : t.1.toUSize.toNat < b.size := hsize ▸ ht
  rw [getElem_indices_submatrixFormula]
  unfold selectInner
  rw [uget_ofUFn _ _ _ hu]
  dsimp only
  -- the source `K` of the entry `t` and the rank of its inner index
  have hK : (b.uget t.1.toUSize hu).toUSize.toNat = ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t.1]).1 := by
    rw [UInt64.toNat_toUSize, hbe t.1 htl hu]
    exact Nat.mod_eq_of_lt (Nat.lt_trans ((keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t.1]).2 hnnz)
  have hk : (b.uget t.1.toUSize hu).toUSize.toNat < size sx :=
    Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp (hs _ hu)) hnx
  have hjn := hj _ hk
  have h0 : (toUSize (uget sx _ hk)).toNat < ranks.size := Nat.lt_trans (USize.lt_iff_toNat_lt.mp hjn) hni
  have h1 : (toUSize (uget sx _ hk) + 1).toNat < ranks.size := by
    have := USize.lt_iff_toNat_lt.mp hjn
    rw [USize.toNat_add_one_of_lt hjn]; omega
  obtain ⟨-, h2⟩ := selectKeep_read L.pattern.indices (rankOffsets innerSel) hlx hnInner ranks hks hranks ni hj _ hk
    (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t.1]
    hK h0 h1
  have hsel : innerSel.nnz < USize.size := Nat.lt_of_le_of_lt (SparseVector.Lemmas.Pattern.nnz_le innerSel) hnInner
  have hle := SparseVector.Pattern.Internal.rank_le_nnz innerSel _
    (CompressedPattern.Internal.indices_lt_succ L.pattern (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t.1])
  generalize hr : ranks.uget (toUSize (uget sx _ hk)) h0 = r at h2 ⊢
  have h2' : r.toNat = (SparseVector.Pattern.Internal.rank innerSel)[L.pattern.indices.table[
      (keptSources L.pattern.pointers L.pattern.indices outerSel.indices (rankOffsets innerSel))[t.1]]]'(CompressedPattern.Internal.indices_lt_succ _ _) := h2
  have hv : r.toUSize.toNat = r.toNat := by
    rw [UInt64.toNat_toUSize]
    exact Nat.mod_eq_of_lt (show r.toNat < USize.size by rw [h2']; omega)
  have e : r.toUSize.toNat.toUSize = r.toUSize :=
    USize.toNat_inj.mp (USize.toNat_toUSize_of_lt _ r.toUSize.toNat_lt_size)
  have := hμ r.toUSize.toNat (by rw [hv, h2']; omega)
  rw [e] at this
  rw [this, hv, h2']

end CompressedLayout.Internal

end NumLean
