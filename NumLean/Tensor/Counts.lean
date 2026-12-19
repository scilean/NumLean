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
  lengths**, the exclusive prefix sum `0, c₀, c₀ + c₁, …, Σ c` (one pass); segment `i` has `counts[i]` positions;
* `Tensor.maskCounts mask`: the counts `0`, `1` of a mask; `Tensor.Offsets.ofMask mask`: their offsets, **the rank
  table of the mask**: position `j` is kept iff its segment is not empty, and its rank among the kept positions is the
  start of its segment (the form `Offsets/Select` reads a selection in);
* `Tensor.keptPositions mask : LookupMap (countsTotal (maskCounts mask)) n`: the kept positions in increasing order;
  `Tensor.compact x mask`: the entries of `x` at the kept positions (`Tensor.gather`).

The counting sort of keys into buckets is `Tensor.bucket?` (`Tensor/Indirect.lean`), whose offsets are
`Tensor.countOffsets`: the counts of keys, then the same exclusive prefix sum. The theorems are in
`Tensor/CountsLemmas.lean`, proved in `Tensor/Internal/Counts.lean`. Proof obligations kept here:
`Counts.Lemmas.size_keptArray`, the size of the array of the kept positions.
-/

@[expose] public section

namespace NumLean.Tensor

open Counts.Internal

variable {n : Nat}

/-- **The sum of the counts**, by one pass. -/
def countsTotal (counts : IndexArray n) : Nat := total counts

/-- **The offsets of segments of the given lengths**: entry `i` of the table is the sum of the counts before `i`, the
last entry their total. One pass over the counts. -/
def Offsets.ofCounts (counts : IndexArray n) : Offsets n (countsTotal counts) where
  table := prefixTable counts
  valid := offsetsValid_prefixTable counts
  getElem_last := prefixTable_last counts

/-- **The counts of a mask**: `1` at a kept position, `0` elsewhere. -/
def maskCounts (mask : Fin n → Bool) : IndexArray n :=
  IndexArray.ofFn 2 (fun i => if mask i then 1 else 0) (fun i => by split <;> decide)

/-- **The rank table of a mask**: the offsets of its counts. Position `j` is kept iff `start j < finish j`, and is then
the kept position number `start j`. -/
def Offsets.ofMask (mask : Fin n → Bool) : Offsets n (countsTotal (maskCounts mask)) :=
  Offsets.ofCounts (maskCounts mask)

/-- The kept positions of a mask, in increasing order, as an array. -/
def keptArray (mask : Fin n → Bool) : Array (Fin n) := (Array.finRange n).filter (mask ·)

/-- Proof obligation of `keptPositions`: there are `countsTotal (maskCounts mask)` kept positions. -/
theorem Counts.Lemmas.size_keptArray (mask : Fin n → Bool) : (keptArray mask).size = countsTotal (maskCounts mask) := by
  rw [countsTotal, total_eq, keptArray, size_filter_finRange, pre]
  refine (Finset.sum_congr (by ext j; simp) fun j _ => ?_)
  simp [maskCounts]

/-- **The kept positions of a mask**, in increasing order: the lookup map of the compaction. -/
def keptPositions (mask : Fin n → Bool) : LookupMap (countsTotal (maskCounts mask)) n :=
  let a := keptArray mask
  have ha : a.size = countsTotal (maskCounts mask) := Counts.Lemmas.size_keptArray mask
  LookupMap.ofFn fun r => a[r.val]'(by rw [ha]; exact r.isLt)

/-- **The compaction of a tensor by a mask**: its entries at the kept positions, in order. -/
def compact {X Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
    [HasDefaultFlatRepr K Ks] [TensorType Ks] (x : X^[n]) (mask : Fin n → Bool) : X^[countsTotal (maskCounts mask)] :=
  gather x (keptPositions mask)

end NumLean.Tensor
