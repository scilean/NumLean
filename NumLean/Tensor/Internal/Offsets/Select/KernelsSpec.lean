/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Internal.Offsets.Select.Kernels
public import NumLean.Tensor.Internal.Offsets.Select.Formula
public import NumLean.Storage.IndexIntegerLemmas
public import NumLean.Storage.Internal.IndexArray.WithStorage
public import NumLean.Tensor.Internal.CountOffsetsSpec
public import NumLean.Mathlib.Data.Fin.Foldl
public import NumLean.Mathlib.Data.List.Filter
public import NumLean.Mathlib.Data.UInt

/-!
# What the loops of the segmented selection compute

The loops of `Kernels.lean` on the stores of the table of the offsets `o` (`sp`, linked by `hlp`) and of the inner
indices `inner` (`sx`, linked by `hlx`), with a buffer `rowWords` of the selected segments `rows` (`hrow`) and a
buffer `ranks` of the rank table `keep` of the selected inner indices (`hranks`). What they compute is stated with
the lists of `Formula.lean`, `keptInSegment` and `keptSources`:

* `selectSegmentFillStep`: one step of `selectSegmentFill`, for the fold description of the loop;
* `selectKeep_read`: the test `ranks[j] < ranks[j + 1]` of a position with the inner index `j` is the kept test
  `keep.start j < keep.finish j`, and `ranks[j]` is `keep.start j`;
* `toNat_selectSegmentCount`: the count of one segment is the number of its kept positions;
* `selectSegment_bounds`: the start and the clamped end that the loops read for the selected segment `t` are
  `o.start (rows.get t)` and `o.finish (rows.get t)`;
* `toNat_selectSegmentCount_selected`, `toNat_get_selectCounts`: counter `t` is the number of the kept positions of
  the segment `rows.get t`;
* `toList_selectSegmentFill`: the fill of one segment appends its kept positions;
* `toList_selectSources`: the fill of the selected segments holds `keptSources`, where `rows` is injective;
* `size_selectPointers`: the pointer pass appends one entry per counter to the first pointer.

The loops are folds by `rangeLoop_eq_foldl`; the counters, one slot per selected segment, by
`Fin.obs_foldl_eq_foldl`; the pushes of one segment by `toList_foldl_ite_push_of_eq` over the offsets of the segment
(`keptInSegment_eq_map`), and the segments one after the other by `Fin.foldl_append_of_step`. What the selection is
for a compressed layout is `Sparse/Internal/Submatrix/KernelsSpec.lean`.
-/

@[expose] public section

namespace NumLean

namespace Tensor.Offsets.Internal

open IndexInteger IndexArray.Internal Tensor.Internal

variable {ι κ μ : Type} [IndexInteger ι] [IndexInteger κ] [IndexInteger μ]

/-- One step of `selectSegmentFill` at the position `k < stop`. -/
def selectSegmentFillStep (sx : Store κ) (ranks : Buffer UInt64) (ni : USize) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (stop : USize)
    (hstop : stop.toNat ≤ size sx) (k : USize) (hk : k < stop) (s : Buffer UInt64) : Buffer UInt64 :=
  have hks : k.toNat < size sx := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hk) hstop
  have hjn := hj k hks
  have h0 : (toUSize (uget sx k hks)).toNat < ranks.size :=
    Nat.lt_trans (USize.lt_iff_toNat_lt.mp hjn) hni
  have h1 : (toUSize (uget sx k hks) + 1).toNat < ranks.size := by
    have := USize.lt_iff_toNat_lt.mp hjn
    rw [USize.toNat_add_one_of_lt hjn]; omega
  if ranks.uget (toUSize (uget sx k hks)) h0 < ranks.uget (toUSize (uget sx k hks) + 1) h1 then
    s.push k.toUInt64
  else s

/-- The pointer pass appends one entry per counter to the first pointer. -/
theorem size_selectPointers (counts : Buffer UInt64) (m : USize) (hm : m.toNat ≤ counts.size) (cap : Nat) :
    size (selectPointers μ counts m hm cap) = m.toNat + 1 := by
  have := congrArg List.length (toList_prefixLoop (μ := μ) (κ := UInt64) counts m hm 0
    (push (emptyWithCapacity (ι := μ) cap) (ofNatUSize 0 0)) (by rw [size_push, size_emptyWithCapacity]; rfl))
  simp only [length_toList, List.length_append, List.length_map, List.length_range, size_push,
    size_emptyWithCapacity] at this
  rw [selectPointers, this]
  omega

/-! ### The reads of the loops -/

variable {nSegments nValues nInner m m' : Nat}

open NumLean.Tensor.Lemmas

/-- **The read of a position.** Through the link `hlx` of `sx` to the inner indices `inner`, and the words `ranks` of
the rank table `keep` (`hranks`), the test `ranks[j] < ranks[j + 1]` at the inner index `j` of the position `K`
(which is `k`, `hk`) is the kept test of `inner.get k`, and `ranks[j]` is `keep.start (inner.get k)`. -/
theorem selectKeep_read (inner : LookupMap nValues nInner) (keep : Offsets nInner m') {sx : Store κ}
    {hx : size sx = nValues} (hlx : Quot.mk _ (wrap sx hx) = inner.table) (hnInner : nInner < USize.size)
    (ranks : Buffer UInt64) (hrs : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1), (ranks.get j (by rw [hrs]; exact hj)).toNat = keep.table[j])
    (ni : USize) (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (K : USize) (hKs : K.toNat < size sx) (k : Fin nValues) (hk : K.toNat = k.1)
    (h0 : (toUSize (uget sx K hKs)).toNat < ranks.size) (h1 : (toUSize (uget sx K hKs) + 1).toNat < ranks.size) :
    (ranks.uget (toUSize (uget sx K hKs)) h0 < ranks.uget (toUSize (uget sx K hKs) + 1) h1 ↔
        keep.start (inner.get k) < keep.finish (inner.get k)) ∧
      (ranks.uget (toUSize (uget sx K hKs)) h0).toNat = keep.start (inner.get k) := by
  have he : toNat (uget sx K hKs) = (inner.get k).1 := by
    rw [toNat_uget_eq_entry hlx _ hKs]
    exact congrArg (entry inner.table) (Fin.ext hk)
  have hjb := (inner.get k).2
  have hjt : (toUSize (uget sx K hKs)).toNat = (inner.get k).1 := by
    rw [toNat_toUSize _ (by rw [he]; omega), he]
  have hread : ∀ (u : USize) (h : u.toNat < ranks.size),
      (ranks.uget u h).toNat = keep.table[u.toNat]'(by rw [← hrs]; exact h) := by
    intro u h
    rw [Buffer.Lemmas.uget_eq_get]
    exact hranks u.toNat _
  have hjn := hj K hKs
  have hj1 : (toUSize (uget sx K hKs) + 1).toNat = (inner.get k).1 + 1 := by
    rw [USize.toNat_add_one_of_lt hjn, hjt]
  refine ⟨?_, ?_⟩
  · rw [UInt64.lt_iff_toNat_lt, hread, hread]
    simp only [hjt, hj1]
    rfl
  · rw [hread]
    simp only [hjt]
    rfl

/-- **The count of one segment.** From the start `o.start s` to the end `o.finish s` of the segment `s`, on the store
`sx` of the inner indices (linked by `hlx`) and the words `ranks` of the rank table `keep` (`hranks`),
`selectSegmentCount` from `0` is the number of the kept positions of the segment. -/
theorem toNat_selectSegmentCount (o : Offsets nSegments nValues) (inner : LookupMap nValues nInner)
    (keep : Offsets nInner m') {sx : Store κ} {hx : size sx = nValues}
    (hlx : Quot.mk _ (wrap sx hx) = inner.table) (hnValues : nValues < USize.size) (hnInner : nInner < USize.size)
    (ranks : Buffer UInt64) (hrs : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1), (ranks.get j (by rw [hrs]; exact hj)).toNat = keep.table[j])
    (ni : USize) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (s : Fin nSegments) (start stop : USize) (hstart : start.toNat = o.start s)
    (hstop' : stop.toNat = o.finish s) (hstop : stop.toNat ≤ size sx) :
    (selectSegmentCount sx ranks ni hni hj stop hstop start 0).toNat = (keptInSegment o inner keep s).length := by
  rw [rangeLoop_eq_foldl stop (fun k c => selectSegmentCount sx ranks ni hni hj stop hstop k c) _
    (fun k c => by rw [selectSegmentCount]) start (n := o.finish s - o.start s) (by rw [hstart, hstop']) 0]
  have hs := Offsets.finish_le o s
  have hU : USize.size ≤ 2 ^ 64 := USize.size_le
  rw [UInt64.toNat_foldl_ite_add_one _ 0 (by simp only [UInt64.toNat_zero]; omega), UInt64.toNat_zero, Nat.zero_add,
    length_keptInSegment]
  congr 1
  refine Finset.filter_congr fun t _ => ?_
  have hK : (start.toNat + t.1).toUSize.toNat = o.start s + t.1 := by
    rw [hstart, USize.toNat_toUSize_of_lt _ (by omega)]
  have hKs : (start.toNat + t.1).toUSize.toNat < size sx := by rw [hK, hx]; omega
  exact (selectKeep_read inner keep hlx hnInner ranks hrs hranks ni hj _ hKs ⟨o.start s + t.1, by omega⟩ hK _ _).1

/-- The selected segment `t`, read at the position `u = t` of the words `rowWords` of `rows` (`hrow`): the start
`sp[r]` and the clamped end `min sp[r + 1] nx` of the segment `r := rowWords[u]` are those of `rows.get t`. -/
theorem selectSegment_bounds (o : Offsets nSegments nValues) (rows : LookupMap m nSegments) {sp : Store ι}
    {hp : size sp = nSegments + 1} (hlp : Quot.mk _ (wrap sp hp) = o.table) (hnValues : nValues < USize.size)
    (rowWords : Buffer UInt64) (hrs : rowWords.size = m)
    (hrow : ∀ (t : Nat) (h : t < m), (rowWords.get t (by rw [hrs]; exact h)).toNat = rows.table[t])
    (nseg nx : USize) (hnseg' : nseg.toNat = nSegments) (hnx' : nx.toNat = nValues)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rowWords.size), (rowWords.uget o' h).toUSize < nseg)
    (u : USize) (hu : u.toNat < rowWords.size) (t : Fin m) (ht : u.toNat = t.1)
    (h0 : (rowWords.uget u hu).toUSize.toNat < size sp)
    (h1 : ((rowWords.uget u hu).toUSize + 1).toNat < size sp) :
    (toUSize (uget sp (rowWords.uget u hu).toUSize h0)).toNat = o.start (rows.get t) ∧
      (if toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) ≤ nx then
        toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) else nx).toNat = o.finish (rows.get t) := by
  have hos := hrows u hu
  have hb := (rows.get t).2
  have hseg : (rowWords.uget u hu).toUSize.toNat = (rows.get t).1 := by
    rw [UInt64.toNat_toUSize, Buffer.Lemmas.uget_eq_get]
    have := hrow t.1 t.2
    simp only [ht] at this ⊢
    rw [this]
    have hrt : rows.table[t.1] < nSegments := rows.bounded t
    have hlt : rows.table[t.1] < USize.size := by have := nseg.toNat_lt_size; omega
    exact Nat.mod_eq_of_lt hlt
  -- an offset read through the link
  have hread : ∀ (i : USize) (hi : i.toNat < size sp), (toUSize (uget sp i hi)).toNat = o.table[i.toNat]'(hp ▸ hi) := by
    intro i hi
    have he : toNat (uget sp i hi) = o.table[i.toNat]'(hp ▸ hi) := toNat_uget_eq_entry hlp i hi
    have hle := o.valid.getElem_le ⟨i.toNat, hp ▸ hi⟩
    rw [toNat_toUSize _ (by rw [he]; exact Nat.lt_of_le_of_lt hle hnValues), he]
  have hseg1 : ((rowWords.uget u hu).toUSize + 1).toNat = (rows.get t).1 + 1 := by
    rw [USize.toNat_add_one_of_lt hos, hseg]
  have hnext : (toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1)).toNat = o.finish (rows.get t) := by
    rw [hread, Offsets.finish_eq]
    exact congrArg (fun i : Fin (nSegments + 1) => o.table[i]) (Fin.ext (by simp only [Fin.val_succ]; exact hseg1))
  have hle : toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) ≤ nx :=
    USize.le_iff_toNat_le.mpr (by rw [hnext, hnx']; exact Offsets.finish_le o _)
  refine ⟨?_, ?_⟩
  · rw [hread, Offsets.start_eq]
    exact congrArg (fun i : Fin (nSegments + 1) => o.table[i]) (Fin.ext (by simp only [Fin.val_castSucc]; exact hseg))
  · simp only [hle, ↓reduceIte, hnext]

/-- The count of the selected segment `t`, read at the position `u = t` of the words `rowWords` of `rows`: the number
of the kept positions of the segment `rows.get t`. -/
theorem toNat_selectSegmentCount_selected (o : Offsets nSegments nValues) (inner : LookupMap nValues nInner)
    (rows : LookupMap m nSegments) (keep : Offsets nInner m')
    {sp : Store ι} {hp : size sp = nSegments + 1} {sx : Store κ} {hx : size sx = nValues}
    (hlp : Quot.mk _ (wrap sp hp) = o.table) (hlx : Quot.mk _ (wrap sx hx) = inner.table)
    (hnValues : nValues < USize.size) (hnInner : nInner < USize.size)
    (rowWords : Buffer UInt64) (hrs : rowWords.size = m)
    (hrow : ∀ (t : Nat) (h : t < m), (rowWords.get t (by rw [hrs]; exact h)).toNat = rows.table[t])
    (ranks : Buffer UInt64) (hks : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1), (ranks.get j (by rw [hks]; exact hj)).toNat = keep.table[j])
    (nseg ni nx : USize) (hnseg' : nseg.toNat = nSegments) (hnx' : nx.toNat = nValues)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rowWords.size), (rowWords.uget o' h).toUSize < nseg)
    (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (u : USize) (hu : u.toNat < rowWords.size) (t : Fin m) (ht : u.toNat = t.1)
    (h0 : (rowWords.uget u hu).toUSize.toNat < size sp)
    (h1 : ((rowWords.uget u hu).toUSize + 1).toNat < size sp)
    (hstop : (if toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) ≤ nx then
      toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) else nx).toNat ≤ size sx) :
    (selectSegmentCount sx ranks ni hni hj
        (if toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) ≤ nx then
          toUSize (uget sp ((rowWords.uget u hu).toUSize + 1) h1) else nx) hstop
        (toUSize (uget sp (rowWords.uget u hu).toUSize h0)) 0).toNat =
      (keptInSegment o inner keep (rows.get t)).length := by
  obtain ⟨hstart, hstop'⟩ := selectSegment_bounds o rows hlp hnValues rowWords hrs hrow nseg nx hnseg' hnx'
    hrows u hu t ht h0 h1
  exact toNat_selectSegmentCount o inner keep hlx hnValues hnInner ranks hks hranks ni hni hj (rows.get t) _ _
    hstart hstop' hstop

/-- **The counts of the selected segments.** On the stores of the offsets and of the inner indices (linked by `hlp`
and `hlx`), with the words `rowWords` of `rows` (`hrow`) and the words `ranks` of the rank table `keep`
(`hranks`), counter `t` of `selectCounts` is the number of the kept positions of the segment `rows.get t`. The proofs
of the bounds are any proofs. -/
theorem toNat_get_selectCounts (o : Offsets nSegments nValues) (inner : LookupMap nValues nInner)
    (rows : LookupMap m nSegments) (keep : Offsets nInner m')
    {sp : Store ι} {hp : size sp = nSegments + 1} {sx : Store κ} {hx : size sx = nValues}
    (hlp : Quot.mk _ (wrap sp hp) = o.table) (hlx : Quot.mk _ (wrap sx hx) = inner.table)
    (hnValues : nValues < USize.size) (hnInner : nInner < USize.size)
    (rowWords : Buffer UInt64) (hrs : rowWords.size = m)
    (hrow : ∀ (t : Nat) (h : t < m), (rowWords.get t (by rw [hrs]; exact h)).toNat = rows.table[t])
    (ranks : Buffer UInt64) (hks : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1), (ranks.get j (by rw [hks]; exact hj)).toNat = keep.table[j])
    (nseg ni nx no : USize) (hnseg' : nseg.toNat = nSegments) (hnx' : nx.toNat = nValues)
    (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rowWords.size), (rowWords.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rowWords.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (hm : no.toNat = m) (c : { c : Buffer UInt64 // c.size = m })
    (hc : selectCounts sp sx rowWords ranks nseg ni nx no hnseg hrows hno hni hj hnx m hm = c) (t : Fin m) :
    (c.1.get t.1 (by rw [c.2]; exact t.2)).toNat = (keptInSegment o inner keep (rows.get t)).length := by
  subst hc
  have hloop := rangeLoop_eq_foldl no
    (fun o'' s => selectCountLoop sp sx rowWords ranks nseg ni nx no hnseg hrows hno hni hj hnx m hm o'' s) _
    (fun o'' s => by rw [selectCountLoop]) 0 (n := m) (by rw [hm]; rfl)
    ⟨Buffer.replicate m 0, Buffer.Lemmas.size_replicate _ _⟩
  refine (congrArg (fun s : { c : Buffer UInt64 // c.size = m } =>
    (s.1.get t.1 (by rw [s.2]; exact t.2)).toNat) hloop).trans ?_
  refine (Fin.obs_foldl_eq_foldl _ (fun s : { c : Buffer UInt64 // c.size = m } =>
    (s.1.get t.1 (by rw [s.2]; exact t.2)).toNat) (fun t' => t'.1)
    (fun t' _ => (keptInSegment o inner keep (rows.get t')).length) t.1 (fun t' s => ?_) _).trans
    (Fin.foldl_ite_eq _ t.1 t.2 _)
  have hU : ((0 : USize).toNat + t'.1).toUSize.toNat = t'.1 := by
    rw [USize.toNat_zero, Nat.zero_add, USize.toNat_toUSize_of_lt _ (by have := no.toNat_lt_size; omega)]
  dsimp only
  rw [Buffer.Lemmas.get_uset_eq_ite, hU]
  by_cases e : t'.1 = t.1
  · simp only [eq_true e, ↓reduceIte]
    exact toNat_selectSegmentCount_selected o inner rows keep hlp hlx hnValues hnInner rowWords hrs hrow ranks hks
      hranks nseg ni nx hnseg' hnx' hrows hni hj _ _ t' hU _ _ _
  · simp only [eq_false e, ↓reduceIte]

/-- **The fill of one segment.** From the start `o.start s` to the end `o.finish s` of the segment `s`, on the store
`sx` of the inner indices (linked by `hlx`) and the words `ranks` of the rank table `keep`, `selectSegmentFill`
appends the kept positions of the segment. -/
theorem toList_selectSegmentFill (o : Offsets nSegments nValues) (inner : LookupMap nValues nInner)
    (keep : Offsets nInner m') {sx : Store κ} {hx : size sx = nValues}
    (hlx : Quot.mk _ (wrap sx hx) = inner.table) (hnInner : nInner < USize.size)
    (ranks : Buffer UInt64) (hks : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1), (ranks.get j (by rw [hks]; exact hj)).toNat = keep.table[j])
    (ni : USize) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (s : Fin nSegments) (start stop : USize) (hstart : start.toNat = o.start s)
    (hstop' : stop.toNat = o.finish s) (hstop : stop.toNat ≤ size sx)
    (b : Buffer UInt64) (lb : List Nat) (hb : toList (ι := UInt64) b = lb) :
    toList (ι := UInt64) (selectSegmentFill sx ranks ni hni hj stop hstop start b) =
      lb ++ (keptInSegment o inner keep s).map Fin.val := by
  rw [rangeLoop_eq_foldl stop (fun k s => selectSegmentFill sx ranks ni hni hj stop hstop k s)
    (selectSegmentFillStep sx ranks ni hni hj stop hstop) (fun k s => by rw [selectSegmentFill]; rfl)
    start (n := o.finish s - o.start s) (by rw [hstart, hstop']) b]
  have hs := Offsets.finish_le o s
  simp only [selectSegmentFillStep]
  -- the position `start + t` read at the step `t`
  have hK : ∀ t : Nat, t < o.finish s - o.start s → (start.toNat + t).toUSize.toNat = o.start s + t :=
    fun t ht => by rw [hstart, USize.toNat_toUSize_of_lt _ (by have := stop.toNat_lt_size; omega)]
  subst hb
  refine toList_foldl_ite_push_of_eq (ι := UInt64) _ _ b _ ?_
  rw [keptInSegment_eq_map, List.map_map]
  refine List.map_filter_congr (fun t _ => ?_) (fun t _ _ => ?_)
  · exact decide_eq_decide.mpr
      (selectKeep_read inner keep hlx hnInner ranks hks hranks ni hj _ _ ⟨o.start s + t.1, by omega⟩
        (hK t t.2) _ _).1
  · simp only [Function.comp_apply]
    exact hK t t.2

/-- **The fill of the selected segments.** On the stores of the offsets and of the inner indices (linked by `hlp`
and `hlx`), with the words `rowWords` of `rows` (`hrow`) and the words `ranks` of the rank table `keep`
(`hranks`), `selectSources` holds the kept positions of the segments `rows.get 0`, `rows.get 1`, …,
`keptSources`, where the selected segments are distinct (`hinj`). The proofs of the bounds are any proofs. -/
theorem toList_selectSources (o : Offsets nSegments nValues) (inner : LookupMap nValues nInner)
    (rows : LookupMap m nSegments) (keep : Offsets nInner m') (hinj : Function.Injective rows.get)
    {sp : Store ι} {hp : size sp = nSegments + 1} {sx : Store κ} {hx : size sx = nValues}
    (hlp : Quot.mk _ (wrap sp hp) = o.table) (hlx : Quot.mk _ (wrap sx hx) = inner.table)
    (hnValues : nValues < USize.size) (hnInner : nInner < USize.size)
    (rowWords : Buffer UInt64) (hrs : rowWords.size = m)
    (hrow : ∀ (t : Nat) (h : t < m), (rowWords.get t (by rw [hrs]; exact h)).toNat = rows.table[t])
    (ranks : Buffer UInt64) (hks : ranks.size = nInner + 1)
    (hranks : ∀ (j : Nat) (hj : j < nInner + 1), (ranks.get j (by rw [hks]; exact hj)).toNat = keep.table[j])
    (nseg ni nx no : USize) (hnseg' : nseg.toNat = nSegments) (hnx' : nx.toNat = nValues)
    (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rowWords.size), (rowWords.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rowWords.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (hm : no.toNat = m) (cap : Nat) :
    toList (ι := UInt64) (selectSources sp sx rowWords ranks nseg ni nx no hnseg hrows hno hni hj hnx cap) =
      (keptSources o inner rows keep).map Fin.val := by
  have hloop := rangeLoop_eq_foldl no
    (fun o' s => selectFillLoop sp sx rowWords ranks nseg ni nx no hnseg hrows hno hni hj hnx o' s) _
    (fun o' s => by rw [selectFillLoop]) 0 (n := m) (by rw [hm]; rfl)
    (Buffer.emptyWithCapacity cap)
  have e : selectSources sp sx rowWords ranks nseg ni nx no hnseg hrows hno hni hj hnx cap = _ := hloop
  rw [e]
  refine Fin.foldl_append_of_step (P := fun (s : Buffer UInt64) (l : List (Fin nValues)) =>
      toList (ι := UInt64) s = l.map Fin.val)
    (L := fun t => keptInSegment o inner keep (rows.get t)) (B := nValues) _ ?_ _ []
    (toList_emptyWithCapacity (ι := UInt64) cap) (length_keptSources_le o inner rows keep hinj)
  intro t s l _ h
  have hU : ((0 : USize).toNat + t.1).toUSize.toNat = t.1 := by
    rw [USize.toNat_zero, Nat.zero_add, USize.toNat_toUSize_of_lt _ (by have := no.toNat_lt_size; omega)]
  simp only [List.map_append]
  obtain ⟨hstart, hstop'⟩ := selectSegment_bounds o rows hlp hnValues rowWords hrs hrow nseg nx hnseg' hnx'
    hrows _ _ t hU _ _
  exact toList_selectSegmentFill o inner keep hlx hnInner ranks hks hranks ni hni hj (rows.get t) _ _
    hstart hstop' _ s _ h

end Tensor.Offsets.Internal

end NumLean
