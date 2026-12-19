/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Internal.CountOffsetsSpec
public import NumLean.Storage.Internal.IndexArray.Raw

/-!
# The segmented selection: the counts, the pointers and the fill

Given the offsets of segments of positions `k`, over values `sx[k]` (the inner indices of a compressed layout), a list `rows`
of selected segments and a rank table `ranks` of the selected values (`ranks[j] < ranks[j + 1]` exactly when `j` is
selected, and then `ranks[j]` is its new number), the loops here keep, in each selected segment `rows[s']`, the
positions `k` whose value `j = sx[k]` is selected. They are the loops of the submatrix of a compressed layout
(`Sparse/Internal/Submatrix/`), which does not appear here: nothing mentions a layout, a pattern or a selection type.
They run on the raw stores `sp` of the offsets and `sx` of the values, and on `USize` counters.

* `selectSegmentCount`, `selectCountLoop`, `selectCounts`: the number of kept positions of each selected segment,
  one counter per selected segment (a `Buffer UInt64`);
* `selectPointers`: the exclusive prefix sum of the counters, the offsets of the new segments (`prefixLoop` of
  `countOffsets`), into a store of the output entry type `μ` that starts with `0`;
* `selectSegmentFill`, `selectFillLoop`, `selectSources`: the kept positions, segment after segment, in order, the
  source positions of the selection (a `Buffer UInt64`);
* `selectInner`: the new values, a gather through the sources, `ranks[sx[sources[t]]]`, each entry written once;
* `SelectFit`: the sizes that the loops form as `USize`s fit, the one size test of a call.

The segment `o := rows[o']` is read from the table and its offsets `sp[o]`, `sp[o + 1]`, the end clamped to the number of
positions `nx`; a value `j := sx[k]` is below `ni` by a hypothesis on the store, so `ranks[j]` and `ranks[j + 1]` are read
without a check. Nothing panics, and there is no `Nat` arithmetic in a loop. Their meaning is
`Formula.lean` (`keptInSegment`, `keptSources`) and their laws are `KernelsSpec.lean`; for the layout,
`Sparse/Internal/Submatrix/KernelsSpec.lean`.
-/

@[expose] public section

namespace NumLean

namespace Tensor.Offsets.Internal

open IndexInteger IndexArray.Internal Tensor.Internal

variable {ι κ μ : Type} [IndexInteger ι] [IndexInteger κ] [IndexInteger μ]

/-- The sizes that the loops of the selection form as `USize`s fit: the `nOuter + 1` offsets, the
`nInner + 1` entries of the rank table and the `nnz` positions. The selected segments and the selected inner
indices, at most `nOuter` and `nInner`, fit with them. The one size test of a call; the gather of the values
tests its own sizes (`Tensor.Internal.gatherBlocks`). -/
def SelectFit (nOuter nInner nnz : Nat) : Prop :=
  nOuter + 1 < USize.size ∧ nInner + 1 < USize.size ∧ nnz < USize.size

instance (nOuter nInner nnz : Nat) : Decidable (SelectFit nOuter nInner nnz) := by
  unfold SelectFit; infer_instance

/-! ### The count per selected segment -/

/-- The number of the stored positions `k ≤ k' < stop` whose inner index `j := sx[k']` is selected,
`ranks[j] < ranks[j + 1]`, added to `c`. `hj`: every inner index of `sx` is below `ni`, and `ranks` has an entry
at `ni`, so both reads are in range. -/
@[specialize] def selectSegmentCount (sx : Store κ) (ranks : Buffer UInt64) (ni : USize)
    (hni : ni.toNat < ranks.size) (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (stop : USize) (hstop : stop.toNat ≤ size sx) (k : USize) (c : UInt64) : UInt64 :=
  if hk : k < stop then
    have hks : k.toNat < size sx := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hk) hstop
    have hjn := hj k hks
    have h0 : (toUSize (uget sx k hks)).toNat < ranks.size :=
      Nat.lt_trans (USize.lt_iff_toNat_lt.mp hjn) hni
    have h1 : (toUSize (uget sx k hks) + 1).toNat < ranks.size := by
      have := USize.lt_iff_toNat_lt.mp hjn
      rw [USize.toNat_add_one_of_lt hjn]; omega
    selectSegmentCount sx ranks ni hni hj stop hstop (k + 1)
      (if ranks.uget (toUSize (uget sx k hks)) h0 < ranks.uget (toUSize (uget sx k hks) + 1) h1 then c + 1
        else c)
  else
    c
termination_by stop.toNat - k.toNat
decreasing_by
  have := USize.toNat_add_one_of_lt hk
  have := USize.lt_iff_toNat_lt.mp hk
  omega

/-- The counts of the selected segments `o' ≤ o'' < no`: counter `o''` is the number of kept entries of the
segment `o := rows[o'']` (`selectSegmentCount` from `sp[o]` to `min sp[o + 1] nx`). `sp` holds the
pointers and `sx` the `nx` inner indices; `hrows`: every selected segment is below `nseg`, and `sp` has an
entry at `nseg`. -/
@[specialize] def selectCountLoop (sp : Store ι) (sx : Store κ) (rows ranks : Buffer UInt64)
    (nseg ni nx no : USize) (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rows.size), (rows.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rows.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (m : Nat) (hm : no.toNat = m) (o' : USize) (counts : { c : Buffer UInt64 // c.size = m }) :
    { c : Buffer UInt64 // c.size = m } :=
  if ho : o' < no then
    have ho' : o'.toNat < rows.size := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp ho) hno
    have hos := hrows o' ho'
    have h0 : (rows.uget o' ho').toUSize.toNat < size sp :=
      Nat.lt_trans (USize.lt_iff_toNat_lt.mp hos) hnseg
    have h1 : ((rows.uget o' ho').toUSize + 1).toNat < size sp := by
      have := USize.lt_iff_toNat_lt.mp hos
      rw [USize.toNat_add_one_of_lt hos]; omega
    let next := toUSize (uget sp ((rows.uget o' ho').toUSize + 1) h1)
    let stop := if next ≤ nx then next else nx
    have hstop : stop.toNat ≤ size sx := by
      dsimp only [stop]
      split
      · exact Nat.le_trans (USize.le_iff_toNat_le.mp (by assumption)) hnx
      · exact hnx
    have hc : o'.toNat < counts.1.size := by
      rw [counts.2, ← hm]; exact USize.lt_iff_toNat_lt.mp ho
    selectCountLoop sp sx rows ranks nseg ni nx no hnseg hrows hno hni hj hnx m hm (o' + 1)
      ⟨counts.1.uset o'
        (selectSegmentCount sx ranks ni hni hj stop hstop (toUSize (uget sp (rows.uget o' ho').toUSize h0)) 0)
        hc, by rw [Buffer.Lemmas.size_uset]; exact counts.2⟩
  else
    counts
termination_by no.toNat - o'.toNat
decreasing_by
  have := USize.toNat_add_one_of_lt ho
  have := USize.lt_iff_toNat_lt.mp ho
  omega

/-- The counters of the `m` selected segments: `selectCountLoop` from `0` on `m` counters at `0`. -/
@[inline] def selectCounts (sp : Store ι) (sx : Store κ) (rows ranks : Buffer UInt64)
    (nseg ni nx no : USize) (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rows.size), (rows.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rows.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (m : Nat) (hm : no.toNat = m) : { c : Buffer UInt64 // c.size = m } :=
  selectCountLoop sp sx rows ranks nseg ni nx no hnseg hrows hno hni hj hnx m hm 0
    ⟨Buffer.replicate m 0, Buffer.Lemmas.size_replicate _ _⟩

/-! ### The pointers -/

/-- The pointers of the submatrix from the counters `s < m` of the selected segments: `0`, then the running
totals (`prefixLoop`), into a store of the entry type `μ` with room for `cap` entries. -/
@[inline] def selectPointers (μ : Type) [IndexInteger μ] (counts : Buffer UInt64) (m : USize)
    (hm : m.toNat ≤ counts.size) (cap : Nat) : Store μ :=
  prefixLoop (κ := UInt64) counts m hm 0 0 (push (emptyWithCapacity (ι := μ) cap) (ofNatUSize 0 0))
    (by rw [size_push, size_emptyWithCapacity]; rfl)

/-! ### The source positions and the new inner indices -/

/-- The kept stored positions `k ≤ k' < stop` (those whose inner index `j := sx[k']` has
`ranks[j] < ranks[j + 1]`), in stored order: push the source position `k'` to `sources`. The reads are those
of `selectSegmentCount`. -/
@[specialize] def selectSegmentFill (sx : Store κ) (ranks : Buffer UInt64) (ni : USize)
    (hni : ni.toNat < ranks.size) (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (stop : USize) (hstop : stop.toNat ≤ size sx) (k : USize) (sources : Buffer UInt64) : Buffer UInt64 :=
  if hk : k < stop then
    have hks : k.toNat < size sx := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hk) hstop
    have hjn := hj k hks
    have h0 : (toUSize (uget sx k hks)).toNat < ranks.size :=
      Nat.lt_trans (USize.lt_iff_toNat_lt.mp hjn) hni
    have h1 : (toUSize (uget sx k hks) + 1).toNat < ranks.size := by
      have := USize.lt_iff_toNat_lt.mp hjn
      rw [USize.toNat_add_one_of_lt hjn]; omega
    selectSegmentFill sx ranks ni hni hj stop hstop (k + 1)
      (if ranks.uget (toUSize (uget sx k hks)) h0 < ranks.uget (toUSize (uget sx k hks) + 1) h1 then
        sources.push k.toUInt64
      else sources)
  else
    sources
termination_by stop.toNat - k.toNat
decreasing_by
  have := USize.toNat_add_one_of_lt hk
  have := USize.lt_iff_toNat_lt.mp hk
  omega

/-- The source positions of the selected segments `o' ≤ o'' < no`: `selectSegmentFill` over the segment
`o := rows[o'']`, from `sp[o]` to `min sp[o + 1] nx`, segment after segment. The reads are those of
`selectCountLoop`. -/
@[specialize] def selectFillLoop (sp : Store ι) (sx : Store κ) (rows ranks : Buffer UInt64)
    (nseg ni nx no : USize) (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rows.size), (rows.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rows.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (o' : USize) (sources : Buffer UInt64) : Buffer UInt64 :=
  if ho : o' < no then
    have ho' : o'.toNat < rows.size := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp ho) hno
    have hos := hrows o' ho'
    have h0 : (rows.uget o' ho').toUSize.toNat < size sp :=
      Nat.lt_trans (USize.lt_iff_toNat_lt.mp hos) hnseg
    have h1 : ((rows.uget o' ho').toUSize + 1).toNat < size sp := by
      have := USize.lt_iff_toNat_lt.mp hos
      rw [USize.toNat_add_one_of_lt hos]; omega
    let next := toUSize (uget sp ((rows.uget o' ho').toUSize + 1) h1)
    let stop := if next ≤ nx then next else nx
    have hstop : stop.toNat ≤ size sx := by
      dsimp only [stop]
      split
      · exact Nat.le_trans (USize.le_iff_toNat_le.mp (by assumption)) hnx
      · exact hnx
    selectFillLoop sp sx rows ranks nseg ni nx no hnseg hrows hno hni hj hnx (o' + 1)
      (selectSegmentFill sx ranks ni hni hj stop hstop (toUSize (uget sp (rows.uget o' ho').toUSize h0))
        sources)
  else
    sources
termination_by no.toNat - o'.toNat
decreasing_by
  have := USize.toNat_add_one_of_lt ho
  have := USize.lt_iff_toNat_lt.mp ho
  omega

/-- The source positions of the submatrix (64-bit words): `selectFillLoop` from `0` into an empty buffer with
room for `cap` entries, the total count. -/
@[inline] def selectSources (sp : Store ι) (sx : Store κ) (rows ranks : Buffer UInt64) (nseg ni nx no : USize)
    (hnseg : nseg.toNat < size sp)
    (hrows : ∀ (o' : USize) (h : o'.toNat < rows.size), (rows.uget o' h).toUSize < nseg)
    (hno : no.toNat ≤ rows.size) (hni : ni.toNat < ranks.size)
    (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni) (hnx : nx.toNat ≤ size sx)
    (cap : Nat) : Buffer UInt64 :=
  selectFillLoop sp sx rows ranks nseg ni nx no hnseg hrows hno hni hj hnx 0 (Buffer.emptyWithCapacity cap)

/-- The new inner indices (entry type `μ`): a gather through the source positions, entry `t` the rank
`ranks[sx[sources[t]]]` of the inner index of the source `t`, each entry written once (`ofUFn`). `hs`: every
source is below `nx ≤ size sx`. -/
@[inline] def selectInner (μ : Type) [IndexInteger μ] (sx : Store κ) (ranks : Buffer UInt64) (ni : USize)
    (hni : ni.toNat < ranks.size) (hj : ∀ (k : USize) (hk : k.toNat < size sx), toUSize (uget sx k hk) < ni)
    (nx : USize) (hnx : nx.toNat ≤ size sx) (sources : Buffer UInt64)
    (hs : ∀ (t : USize) (ht : t.toNat < sources.size), (sources.uget t ht).toUSize < nx) : Store μ :=
  ofUFn sources.size fun t ht =>
    have hk : (sources.uget t ht).toUSize.toNat < size sx :=
      Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp (hs t ht)) hnx
    have h0 : (toUSize (uget sx (sources.uget t ht).toUSize hk)).toNat < ranks.size :=
      Nat.lt_trans (USize.lt_iff_toNat_lt.mp (hj _ hk)) hni
    ofNatUSize (ranks.uget (toUSize (uget sx (sources.uget t ht).toUSize hk)) h0).toUSize.toNat
      (ranks.uget (toUSize (uget sx (sources.uget t ht).toUSize hk)) h0).toUSize

end Tensor.Offsets.Internal

end NumLean
