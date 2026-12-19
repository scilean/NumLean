/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Counts
public import NumLean.Tensor.IndirectLemmas

/-!
# Offsets from counts, and the compaction by a mask: the laws

The theorems about `Tensor/Counts.lean`, in the namespace `Tensor.Lemmas`, proved here and in
`Tensor/Internal/Counts.lean`:

* `countsTotal_eq_sum`: the total is the sum of the counts;
* `start_ofCounts`: the segment `i` of `Offsets.ofCounts counts` starts at the sum of the counts before `i`;
  `segmentLength_ofCounts`: it has `counts[i]` positions;
* `countsTotal_maskCounts`: a mask keeps as many positions as it has `true` entries; `segmentLength_ofMask`: the
  segment of a position of the rank table is one position if the mask keeps it, none otherwise; `start_ofMask`: its
  start is the number of kept positions before it;
* `mask_keptPositions`, `start_keptPositions`, `keptPositions_start`, `keptPositions_lt`: the kept position number
  `r` is kept and has the rank `r`, every kept position `j` is the one numbered by its rank, and they increase
  (`keptVector` writes every kept `j` at its rank: `getElem_keptVector`, by `Fin.foldl_write_of_eq`);
  `getElem_compact`: the entry `r` of the compaction is the entry of `x` at the kept position `r`.
-/

@[expose] public section

namespace NumLean.Tensor.Lemmas

open Counts.Internal

variable {n : Nat}

theorem countsTotal_eq_sum (counts : IndexArray n) : countsTotal counts = ∑ i : Fin n, counts[i] := by
  rw [countsTotal, total_eq, pre]
  exact Finset.sum_congr (by ext j; simp) fun _ _ => rfl

/-- **The segment `i` of the offsets of counts starts at the sum of the counts before `i`.** -/
theorem start_ofCounts (counts : IndexArray n) (i : Fin n) :
    (Offsets.ofCounts counts).start i = ∑ j : Fin n with j < i, counts[j] := by
  show (prefixTable counts)[i.castSucc] = _
  rw [getElem_prefixTable, pre]
  exact Finset.sum_congr (by ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def, Fin.val_castSucc]) fun _ _ => rfl

/-- **The segment `i` of the offsets of counts has `counts[i]` positions.** -/
theorem segmentLength_ofCounts (counts : IndexArray n) (i : Fin n) :
    (Offsets.ofCounts counts).segmentLength i = counts[i] := by
  show (prefixTable counts)[i.succ] - (prefixTable counts)[i.castSucc] = _
  rw [getElem_prefixTable, getElem_prefixTable, Fin.val_succ, Fin.val_castSucc, pre_succ _ _ i.isLt]
  simp

theorem getElem_maskCounts (mask : Fin n → Bool) (i : Fin n) : (maskCounts mask)[i] = if mask i then 1 else 0 := by
  simp [maskCounts]

/-- **A mask keeps as many positions as it has `true` entries.** -/
theorem countsTotal_maskCounts (mask : Fin n → Bool) :
    countsTotal (maskCounts mask) = (Finset.univ.filter fun i => mask i = true).card := by
  rw [countsTotal_eq_sum, Finset.card_filter]
  exact Finset.sum_congr rfl fun i _ => by rw [getElem_maskCounts]

/-- **The rank table of a mask**: the segment of a kept position is one position, of another none. -/
theorem segmentLength_ofMask (mask : Fin n → Bool) (i : Fin n) :
    (Offsets.ofMask mask).segmentLength i = if mask i then 1 else 0 := by
  rw [Offsets.ofMask, segmentLength_ofCounts, getElem_maskCounts]

/-- **The rank of a position**: the start of its segment in the rank table is the number of kept positions before it. -/
theorem start_ofMask (mask : Fin n → Bool) (i : Fin n) :
    (Offsets.ofMask mask).start i = (Finset.univ.filter fun j => j < i ∧ mask j = true).card := by
  rw [Offsets.ofMask, start_ofCounts, Finset.card_filter, Finset.sum_filter]
  exact Finset.sum_congr rfl fun j _ => by rw [getElem_maskCounts]; by_cases h : j < i <;> simp [h]

/-- **The ranks of the kept positions increase**: a kept position before `j` has a smaller rank. -/
theorem start_lt_start_ofMask (mask : Fin n → Bool) {i j : Fin n} (hij : i < j) (hi : mask i = true) :
    (Offsets.ofMask mask).start i < (Offsets.ofMask mask).start j := by
  rw [start_ofMask, start_ofMask]
  apply Finset.card_lt_card
  refine (Finset.ssubset_iff_of_subset fun k hk => ?_).mpr ⟨i, ?_, ?_⟩
  · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢
    exact ⟨lt_trans hk.1 hij, hk.2⟩
  · simp [hij, hi]
  · simp

/-- The slot `keptVector` writes position `j` at: its rank if it is kept, past the end (`T + j`) otherwise. -/
def keptSlot (mask : Fin n → Bool) (j : Fin n) : Nat :=
  if mask j = true then (Offsets.ofMask mask).start j else countsTotal (maskCounts mask) + j.val

/-- Distinct positions have distinct slots. -/
theorem keptSlot_injective (mask : Fin n → Bool) : Function.Injective (keptSlot mask) := by
  intro a b hab
  have hlt : ∀ j, mask j = true → (Offsets.ofMask mask).start j < countsTotal (maskCounts mask) :=
    fun j h => Counts.Lemmas.start_lt mask j h
  unfold keptSlot at hab
  by_cases ha : mask a = true <;> by_cases hb : mask b = true <;>
    simp only [ha, hb, Bool.false_eq_true, ↓reduceIte] at hab
  · rcases lt_trichotomy a b with h | h | h
    · exact absurd hab (Nat.ne_of_lt (start_lt_start_ofMask mask h ha))
    · exact h
    · exact absurd hab (Nat.ne_of_gt (start_lt_start_ofMask mask h hb))
  · have := hlt a ha; omega
  · have := hlt b hb; omega
  · exact Fin.ext (by omega)

/-- **The entry `r` of `keptVector`** is the last position written at the slot `r`, from the initial entry. -/
theorem getElem_keptVector (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (keptVector mask)[r.val] = Fin.foldl n (fun acc j => if keptSlot mask j = r.val then j else acc)
      (Vector.ofFn (fun r : Fin (countsTotal (maskCounts mask)) => (⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _)
        (Nat.lt_of_lt_of_le r.isLt (Counts.Lemmas.total_le mask))⟩ : Fin n)))[r.val] := by
  unfold keptVector
  refine Fin.obs_foldl_eq_foldl (fun j (v : Vector (Fin n) (countsTotal (maskCounts mask))) => if h : mask j = true then
      v.set ((Offsets.ofMask mask).start j) j (Counts.Lemmas.start_lt mask j h) else v)
    (fun v => v[r.val]) (keptSlot mask) (fun j _ => j) r.val (fun k v => ?_) _
  by_cases h : mask k = true
  · simp only [h, dite_true, keptSlot, ite_true]
    exact Vector.getElem_set _ _
  · simp only [h, keptSlot]
    have : ¬ countsTotal (maskCounts mask) + k.val = r.val := by have := r.isLt; omega
    simp [this]

/-- **Every rank is that of a kept position**: the ranks of the kept positions are `0, …, countsTotal - 1`. -/
theorem exists_start_eq (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    ∃ j, mask j = true ∧ (Offsets.ofMask mask).start j = r.val := by
  let K := Finset.univ.filter fun j : Fin n => mask j = true
  have hsub : K.image (Offsets.ofMask mask).start ⊆ Finset.range (countsTotal (maskCounts mask)) :=
    fun x hx => by
      obtain ⟨j, hj, rfl⟩ := Finset.mem_image.mp hx
      exact Finset.mem_range.mpr (Counts.Lemmas.start_lt mask j (Finset.mem_filter.mp hj).2)
  have hinj : Set.InjOn (Offsets.ofMask mask).start K := fun a ha b hb hab => by
    have h := keptSlot_injective mask (a₁ := a) (a₂ := b)
    simp only [keptSlot, (Finset.mem_filter.mp ha).2, (Finset.mem_filter.mp hb).2, ite_true] at h
    exact h hab
  have hcard : (Finset.range (countsTotal (maskCounts mask))).card ≤ (K.image (Offsets.ofMask mask).start).card := by
    rw [Finset.card_range, Finset.card_image_of_injOn hinj, countsTotal_maskCounts]
  have heq := Finset.eq_of_subset_of_card_le hsub hcard
  have hr : r.val ∈ K.image (Offsets.ofMask mask).start := heq ▸ Finset.mem_range.mpr r.isLt
  obtain ⟨j, hj, hjr⟩ := Finset.mem_image.mp hr
  exact ⟨j, (Finset.mem_filter.mp hj).2, hjr⟩

/-- The entry `r` of the lookup map of the compaction is the entry `r` of `keptVector`. -/
theorem get_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (keptPositions mask).get r = (keptVector mask)[r.val] := by
  ext
  simp [keptPositions, LookupMap.get, LookupMap.ofFn]

/-- **The kept position number `r`** is kept, and has the rank `r`. -/
theorem keptPositions_spec (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    mask ((keptPositions mask).get r) = true ∧ (Offsets.ofMask mask).start ((keptPositions mask).get r) = r.val := by
  obtain ⟨j, hj, hjr⟩ := exists_start_eq mask r
  have hslot : keptSlot mask j = r.val := by simp only [keptSlot, hj, ite_true]; exact hjr
  rw [get_keptPositions, getElem_keptVector, Fin.foldl_write_of_eq (keptSlot mask) (fun j => j) r.val _ j
    (keptSlot_injective mask) hslot]
  exact ⟨hj, hjr⟩

/-- **The mask keeps every position of the compaction.** -/
theorem mask_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    mask ((keptPositions mask).get r) = true :=
  (keptPositions_spec mask r).1

/-- **The kept position number `r` has the rank `r`** in the rank table. -/
theorem start_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (Offsets.ofMask mask).start ((keptPositions mask).get r) = r.val :=
  (keptPositions_spec mask r).2

/-- **Every kept position is in the compaction**, at its rank. -/
theorem keptPositions_start (mask : Fin n → Bool) (j : Fin n) (h : mask j = true) :
    (keptPositions mask).get ⟨(Offsets.ofMask mask).start j, Counts.Lemmas.start_lt mask j h⟩ = j := by
  have hs := keptPositions_spec mask ⟨(Offsets.ofMask mask).start j, Counts.Lemmas.start_lt mask j h⟩
  apply keptSlot_injective mask
  simp only [keptSlot, hs.1, h, ite_true]
  exact hs.2

/-- **The kept positions increase.** -/
theorem keptPositions_lt (mask : Fin n → Bool) {r s : Fin (countsTotal (maskCounts mask))} (h : r < s) :
    (keptPositions mask).get r < (keptPositions mask).get s := by
  have hr := keptPositions_spec mask r
  have hs := keptPositions_spec mask s
  rcases lt_trichotomy ((keptPositions mask).get r) ((keptPositions mask).get s) with h' | h' | h'
  · exact h'
  · rw [h'] at hr; have := hr.2.symm.trans hs.2; exact absurd (Fin.ext this) (ne_of_lt h)
  · have := start_lt_start_ofMask mask h' hs.1
    rw [hr.2, hs.2] at this; exact absurd h (not_lt.mpr (le_of_lt this))

section Compact

variable {X Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
  [HasDefaultFlatRepr K Ks] [TensorType Ks]

/-- **The entry `r` of the compaction is the entry of `x` at the kept position `r`.** -/
theorem getElem_compact (x : X^[n]) (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (compact x mask)[r] = x[(keptPositions mask).get r] :=
  getElem_gather x (keptPositions mask) r

end Compact

end NumLean.Tensor.Lemmas
