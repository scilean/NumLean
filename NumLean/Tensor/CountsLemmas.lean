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
* `toList_keptArray`, `mask_keptPositions`: the kept positions are those of the mask, in increasing order;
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

/-- **The kept positions are those of the mask, in increasing order.** -/
theorem toList_keptArray (mask : Fin n → Bool) :
    (keptArray mask).toList = (List.finRange n).filter (mask ·) := by
  rw [keptArray, Array.toList_filter]
  congr 1
  exact List.ext_getElem (by simp) fun i _ _ => by simp

/-- The entry `r` of the lookup map of the compaction is the kept position number `r`. -/
theorem get_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (keptPositions mask).get r = (keptArray mask)[r.val]'(by rw [Counts.Lemmas.size_keptArray]; exact r.isLt) := by
  ext
  simp [keptPositions, LookupMap.get, LookupMap.ofFn]

/-- **The mask keeps every position of the compaction.** -/
theorem mask_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    mask ((keptPositions mask).get r) = true := by
  rw [get_keptPositions]
  have h := Array.getElem_mem (xs := keptArray mask) (i := r.val)
    (by rw [Counts.Lemmas.size_keptArray]; exact r.isLt)
  exact (Array.mem_filter.mp h).2

section Compact

variable {X Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
  [HasDefaultFlatRepr K Ks] [TensorType Ks]

/-- **The entry `r` of the compaction is the entry of `x` at the kept position `r`.** -/
theorem getElem_compact (x : X^[n]) (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (compact x mask)[r] = x[(keptPositions mask).get r] :=
  getElem_gather x (keptPositions mask) r

end Compact

end NumLean.Tensor.Lemmas
