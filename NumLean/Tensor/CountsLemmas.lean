/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Counts
public import NumLean.Tensor.IndirectLemmas
public import NumLean.Tensor.Internal.CountsKept

/-!
# Offsets from counts, and the compaction by a mask: the laws

The theorems about `Tensor/Counts.lean`, in the namespace `Tensor.Lemmas`, proved in `Tensor/Internal/Counts.lean`
and `Tensor/Internal/CountsKept.lean`:

* `countsTotal_eq_sum`: the total is the sum of the counts;
* `start_ofCounts`: the segment `i` of `Offsets.ofCounts counts` starts at the sum of the counts before `i`;
  `segmentLength_ofCounts`: it has `counts[i]` positions;
* `countsTotal_maskCounts`: a mask keeps as many positions as it has `true` entries; `segmentLength_ofMask`: the
  segment of a position of the rank table is one position if the mask keeps it, none otherwise; `start_ofMask`: its
  start is the number of kept positions before it;
* `mask_keptPositions`, `start_keptPositions`, `keptPositions_start`, `keptPositions_lt`: the kept position number
  `r` is kept and has the rank `r`, every kept position `j` is the one numbered by its rank, and they increase
  (`keptVector` writes every kept `j` at its rank);
  `getElem_compact`: the entry `r` of the compaction is the entry of `x` at the kept position `r`.
-/

@[expose] public section

namespace NumLean.Tensor.Lemmas

variable {n : Nat}

/-- The total is the sum of the counts. -/
theorem countsTotal_eq_sum (counts : IndexArray n) : countsTotal counts = ∑ i : Fin n, counts[i] :=
  Counts.Internal.countsTotal_eq_sum counts

/-- **The segment `i` of the offsets of counts starts at the sum of the counts before `i`.** -/
theorem start_ofCounts (counts : IndexArray n) (i : Fin n) :
    (Offsets.ofCounts counts).start i = ∑ j : Fin n with j < i, counts[j] :=
  Counts.Internal.start_ofCounts counts i

/-- **The segment `i` of the offsets of counts has `counts[i]` positions.** -/
theorem segmentLength_ofCounts (counts : IndexArray n) (i : Fin n) :
    (Offsets.ofCounts counts).segmentLength i = counts[i] :=
  Counts.Internal.segmentLength_ofCounts counts i

theorem getElem_maskCounts (mask : Fin n → Bool) (i : Fin n) : (maskCounts mask)[i] = if mask i then 1 else 0 :=
  Counts.Internal.getElem_maskCounts mask i

/-- **A mask keeps as many positions as it has `true` entries.** -/
theorem countsTotal_maskCounts (mask : Fin n → Bool) :
    countsTotal (maskCounts mask) = (Finset.univ.filter fun i => mask i = true).card :=
  Counts.Internal.countsTotal_maskCounts mask

/-- **The rank table of a mask**: the segment of a kept position is one position, of another none. -/
theorem segmentLength_ofMask (mask : Fin n → Bool) (i : Fin n) :
    (Offsets.ofMask mask).segmentLength i = if mask i then 1 else 0 :=
  Counts.Internal.segmentLength_ofMask mask i

/-- **The rank of a position**: the start of its segment in the rank table is the number of kept positions before it. -/
theorem start_ofMask (mask : Fin n → Bool) (i : Fin n) :
    (Offsets.ofMask mask).start i = (Finset.univ.filter fun j => j < i ∧ mask j = true).card :=
  Counts.Internal.start_ofMask mask i

/-- **The ranks of the kept positions increase**: a kept position before `j` has a smaller rank. -/
theorem start_lt_start_ofMask (mask : Fin n → Bool) {i j : Fin n} (hij : i < j) (hi : mask i = true) :
    (Offsets.ofMask mask).start i < (Offsets.ofMask mask).start j :=
  Counts.Internal.start_lt_start_ofMask mask hij hi

/-- **The mask keeps every position of the compaction.** -/
theorem mask_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    mask ((keptPositions mask).get r) = true :=
  (Counts.Internal.keptPositions_spec mask r).1

/-- **The kept position number `r` has the rank `r`** in the rank table. -/
theorem start_keptPositions (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (Offsets.ofMask mask).start ((keptPositions mask).get r) = r.val :=
  (Counts.Internal.keptPositions_spec mask r).2

/-- **Every kept position is in the compaction**, at its rank. -/
theorem keptPositions_start (mask : Fin n → Bool) (j : Fin n) (h : mask j = true) :
    (keptPositions mask).get ⟨(Offsets.ofMask mask).start j, Counts.Lemmas.start_lt mask j h⟩ = j :=
  Counts.Internal.keptPositions_start mask j h

/-- **The kept positions increase.** -/
theorem keptPositions_lt (mask : Fin n → Bool) {r s : Fin (countsTotal (maskCounts mask))} (h : r < s) :
    (keptPositions mask).get r < (keptPositions mask).get s :=
  Counts.Internal.keptPositions_lt mask h

section Compact

variable {X Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
  [HasDefaultFlatRepr K Ks] [TensorType Ks]

/-- **The entry `r` of the compaction is the entry of `x` at the kept position `r`.** -/
theorem getElem_compact (x : X^[n]) (mask : Fin n → Bool) (r : Fin (countsTotal (maskCounts mask))) :
    (compact x mask)[r] = x[(keptPositions mask).get r] :=
  getElem_gather x (keptPositions mask) r

end Compact

end NumLean.Tensor.Lemmas
