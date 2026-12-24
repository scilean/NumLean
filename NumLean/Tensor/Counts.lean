/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Tensor.Lookup
public import NumLean.Tensor.Indirect
public import NumLean.Tensor.Internal.Counts

/-!
# Offsets from counts, and the compaction by a mask

The integer prefix sums, on the host:

* `Tensor.countsTotal counts`: the sum of an `IndexArray` of counts (one pass);
* `Tensor.Offsets.ofCounts counts : Offsets n (countsTotal counts)`: **the row starts of segments of the given
  lengths**, the exclusive prefix sum `0, c₀, c₀ + c₁, …, Σ c` (one pass for the total, which chooses the entry
  type of the table, then the prefix loop of `Tensor.countOffsets` on the store of the counts, writing the table); segment `i` has `counts[i]` positions;
* `Tensor.maskCounts mask`: the counts `0`, `1` of a mask; `Tensor.Offsets.ofMask mask`: their offsets, **the rank
  table of the mask**: position `j` is kept iff its segment is not empty, and its rank among the kept positions is the
  start of its segment (the form `Offsets/Select` reads a selection in);
* `Tensor.keptPositions mask : LookupMap (countsTotal (maskCounts mask)) n`: the kept positions in increasing order,
  **from the rank table**: every kept `j` written at its rank (`Tensor.keptVector`); `Tensor.compact x mask`: the
  entries of `x` at the kept positions (`Tensor.gather`).

The counting sort of keys into buckets is `Tensor.bucket?` (`Tensor/Indirect.lean`), whose offsets are
`Tensor.countOffsets`: the counts of keys, then the same exclusive prefix sum. The theorems are in
`Tensor/CountsLemmas.lean`, proved in `Tensor/Internal/Counts.lean` (the table) and
`Tensor/Internal/CountsKept.lean` (the rank table and the compaction). Proof obligations kept here:
`Counts.Lemmas.total_le`, `Counts.Lemmas.start_lt` (the writes of `keptVector` are in its range).
-/

@[expose] public section

namespace NumLean.Tensor

open Counts.Internal

variable {n : Nat}

/-- **The sum of the counts**, by one pass. -/
def countsTotal (counts : IndexArray n) : Nat := total counts

/-- **The offsets of segments of the given lengths**: entry `i` of the table is the sum of the counts before `i`, the
last entry their total. One pass for the total, which chooses the entry type of the table, then the unboxed prefix
loop of `Tensor.countOffsets` on the store of the counts (`prefixTableK`). -/
def Offsets.ofCounts (counts : IndexArray n) : Offsets n (countsTotal counts) where
  table := prefixTableK counts
  valid := prefixTableK_eq counts ▸ offsetsValid_prefixTable counts
  getElem_last := by rw [prefixTableK_eq]; exact prefixTable_last counts

/-- **The counts of a mask**: `1` at a kept position, `0` elsewhere. -/
def maskCounts (mask : Fin n → Bool) : IndexArray n :=
  IndexArray.ofFn 2 (fun i => if mask i then 1 else 0) (fun i => by split <;> decide)

/-- **The rank table of a mask**: the offsets of its counts. Position `j` is kept iff `start j < finish j`, and is then
the kept position number `start j`. -/
def Offsets.ofMask (mask : Fin n → Bool) : Offsets n (countsTotal (maskCounts mask)) :=
  Offsets.ofCounts (maskCounts mask)

/-- Proof obligation of `keptVector`: a mask keeps at most `n` positions. -/
theorem Counts.Lemmas.total_le (mask : Fin n → Bool) : countsTotal (maskCounts mask) ≤ n := by
  rw [countsTotal, total_eq, pre]
  calc ∑ j : Fin n with j.val < n, (maskCounts mask)[j] ≤ ∑ j : Fin n with j.val < n, 1 :=
        Finset.sum_le_sum fun j _ => by simp only [maskCounts, IndexArray.Lemmas.getElem_ofFn]; split <;> omega
    _ ≤ n := by simp only [Finset.sum_const, smul_eq_mul, mul_one]; exact (Finset.card_filter_le _ _).trans (by simp)

/-- Proof obligation of `keptVector`: the rank of a kept position is below the number of kept positions. -/
theorem Counts.Lemmas.start_lt (mask : Fin n → Bool) (j : Fin n) (h : mask j = true) :
    (Offsets.ofMask mask).start j < countsTotal (maskCounts mask) := by
  have h1 := Tensor.Lemmas.Offsets.start_add_segmentLength_le (Offsets.ofMask mask) j
  have h2 : (Offsets.ofMask mask).segmentLength j = 1 := by
    show (prefixTableK (maskCounts mask))[j.succ] - (prefixTableK (maskCounts mask))[j.castSucc] = 1
    rw [prefixTableK_eq, getElem_prefixTable, getElem_prefixTable, Fin.val_succ, Fin.val_castSucc, pre_succ _ _ j.isLt]
    simp [maskCounts, h]
  omega

/-- **The kept positions of a mask, from its rank table**: every kept position `j` is written at its rank
`(Offsets.ofMask mask).start j`, one pass over the positions (`Vector.set`, in place). The entries start as
position `0`; every one is written (the ranks of the kept positions are `0, …, countsTotal - 1`). -/
def keptVector (mask : Fin n → Bool) : Vector (Fin n) (countsTotal (maskCounts mask)) :=
  let o := Offsets.ofMask mask
  Fin.foldl n (fun v j => if h : mask j = true then v.set (o.start j) j (Counts.Lemmas.start_lt mask j h) else v)
    (Vector.ofFn fun r => ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) (Nat.lt_of_lt_of_le r.isLt (Counts.Lemmas.total_le mask))⟩)

/-- **The kept positions of a mask**, in increasing order: the lookup map of the compaction. -/
def keptPositions (mask : Fin n → Bool) : LookupMap (countsTotal (maskCounts mask)) n :=
  let v := keptVector mask
  LookupMap.ofFn fun r => v[r]

/-- **The compaction of a tensor by a mask**: its entries at the kept positions, in order. -/
def compact {X Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
    [HasDefaultFlatRepr K Ks] [TensorType Ks] (x : X^[n]) (mask : Fin n → Bool) : X^[countsTotal (maskCounts mask)] :=
  gather x (keptPositions mask)

end NumLean.Tensor
