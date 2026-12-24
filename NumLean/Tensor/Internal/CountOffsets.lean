/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Order.Interval.Finset.Fin
public import NumLean.Mathlib.Data.UInt
public import NumLean.Storage.Buffer.OpsLemmas
public import NumLean.Storage.IndexArray
public import NumLean.Storage.Internal.IndexArray.WithStorage

/-!
# The counting kernel of `Tensor.countOffsets`

`Tensor.countOffsets nBuckets keys h` (`NumLean/Tensor/Indirect.lean`) is the array whose entry `s` is the
number of positions `k` with `keys[k] < s`: the offsets of the buckets of a counting sort, for keys in an
`IndexArray` of any storage. This file has its kernel and its cold formula; `CountOffsetsSpec.lean` says what
the kernel computes, and `CountOffsetsDispatch.lean` dispatches once on the storage of the keys and has the
laws that `Tensor/IndirectLemmas.lean` states.

One pass over the keys adds one to the counter of each key (`countLoop`), then one pass over the
counters pushes the running total (`prefixLoop`), the exclusive prefix sum: entry `s` of the output is
the number of keys below `s`. The keys are in a store of entry type `ι`, the output is a store of entry
type `μ`, chosen from `n + 1` outside the loops. The counters are a `Buffer UInt64` (written in place,
one read and one write per key), and the running total is a `USize`; the prefix loop knows the number of
entries it has written (`s + 1`) and appends with `pushAt`, so the output is built with no `Nat`.
The counting sort of `Tensor.bucket?` (`Tensor/Internal/Bucket/Kernels.lean`) counts with the same two loops.

A key that is not below the number of buckets is not counted: the reads and writes are guarded by a
test that is one `USize` comparison per key, so no `lcProof` is used and the kernel never panics. Where all
keys are below `nBuckets`, as `countOffsets` requires, the counters hold the counts, each at most `n`, so
the total does not wrap (`toNat_get_countLoop`, `countOffsetsKernel_eq` in
`CountOffsetsSpec.lean`). The dispatch (the choice of `μ` from `n + 1`, and one
`withStorage` on the keys per output type) is `CountOffsetsDispatch.lean`.

* `countOffsetsStore`: the two passes into a store of `μ`, shared with the counting sort `bucketKernel`
  (`Tensor/Internal/Bucket/Kernels.lean`); `countOffsetsKernel` wraps it;
* `countOffsetsFormula`: the meaning, `IndexArray.ofFn` of the counts, the cold branch of the size rule and
  the fallback of the kernel;
* `countOffsetsArray`: the kernel at one output type on the store of the keys, as an array, with the fall back
  to the formula where it gives `none`.
-/

@[expose] public section

namespace NumLean

namespace Tensor.Internal



open IndexInteger IndexArray.Internal

variable {ι μ : Type} [IndexInteger ι] [IndexInteger μ]

/-- Count the keys `sk[k]`, `k ≤ k' < n`, into `counts`, which has `m` counters (`mu = m`, `m < USize.size`):
one is added to the counter of a key `x` with `toUSize x < mu`. The test is on `USize`s, one comparison
per key; it also keeps a write in range if `toUSize` truncated a key of the `Nat` storage. -/
@[specialize] def countLoop (sk : Store ι) (n : USize) (hn : n.toNat ≤ size sk) (m : Nat)
    (mu : USize) (hmu : mu.toNat = m) (counts : Buffer UInt64) (hc : counts.size = m) (k : USize) :
    { c : Buffer UInt64 // c.size = m } :=
  if hk : k < n then
    have hk' : k.toNat < size sk := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hk) hn
    let u := toUSize (uget sk k hk')
    if hx : u < mu then
      have hu : u.toNat < counts.size := by
        rw [hc, ← hmu]; exact USize.lt_iff_toNat_lt.mp hx
      countLoop sk n hn m mu hmu (counts.uset u (counts.uget u hu + 1) hu)
        (by rw [Buffer.Lemmas.size_uset]; exact hc) (k + 1)
    else
      countLoop sk n hn m mu hmu counts hc (k + 1)
  else
    ⟨counts, hc⟩
termination_by n.toNat - k.toNat
decreasing_by
  all_goals
    have := USize.toNat_add_one_of_lt hk
    have := USize.lt_iff_toNat_lt.mp hk
    omega

/-- The exclusive prefix sum of the counters `s ≤ s' < m`: push the running total `total` plus the
counter, `total` being the sum of the counters before `s`. `out` holds the entries before `s` and the first
one (`hout`), so `s + 1` is its number of entries and the push is `pushAt` at `s + 1`. The counters are a
store of any entry type `κ`: the `Buffer UInt64` of `countOffsetsStore`, or the store of an `IndexArray` of
counts (`Offsets.ofCounts`, `Tensor/Internal/Counts.lean`). -/
@[specialize] def prefixLoop {κ : Type} [IndexInteger κ] (counts : Store κ) (m : USize)
    (hm : m.toNat ≤ size counts)
    (total s : USize) (out : Store μ) (hout : size out = s.toNat + 1) : Store μ :=
  if hs : s < m then
    have hs' : s.toNat < size counts := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hs) hm
    have hs1 : (s + 1).toNat = size out := by rw [USize.toNat_add_one_of_lt hs, hout]
    let total := total + toUSize (uget counts s hs')
    prefixLoop counts m hm total (s + 1) (pushAt out (s + 1) hs1 (ofNatUSize total.toNat total))
      (by rw [size_pushAt, hs1])
  else
    out
termination_by m.toNat - s.toNat
decreasing_by
  have := USize.toNat_add_one_of_lt hs
  have := USize.lt_iff_toNat_lt.mp hs
  omega

/-- The sizes that the loops form as `USize`s fit: the number of segments and the number of keys. -/
def CountFit (nBuckets n : Nat) : Prop := nBuckets < USize.size ∧ n < USize.size

instance (nBuckets n : Nat) : Decidable (CountFit nBuckets n) := by
  unfold CountFit; infer_instance

/-- The offsets of the keys `sk` in a store of entry type `μ`: the counting pass (`countLoop`) into
`nBuckets` counters, then the prefix pass (`prefixLoop`) into an empty store of capacity `nBuckets + 1`
that starts with `0`. The sizes fit a `USize` (`hfit`). The counting of `countOffsetsKernel` and of the
counting sort `bucketKernel` (`Tensor/Internal/Bucket/Kernels.lean`). -/
@[specialize] def countOffsetsStore (μ : Type) [IndexInteger μ] {n : Nat} (sk : Store ι)
    (hk : size sk = n) (nBuckets : Nat) (hfit : CountFit nBuckets n) : Store μ :=
  have hn : (n.toUSize).toNat ≤ size sk := by
    rw [USize.toNat_toUSize_of_lt _ hfit.2, hk]
  let counts := countLoop sk n.toUSize hn nBuckets nBuckets.toUSize (USize.toNat_toUSize_of_lt _ hfit.1)
    (Buffer.replicate nBuckets (0 : UInt64)) (Buffer.Lemmas.size_replicate _ _) 0
  have hm : (nBuckets.toUSize).toNat ≤ size (ι := UInt64) counts.1 := by
    rw [USize.toNat_toUSize_of_lt _ hfit.1]; exact counts.2.symm.le
  prefixLoop (κ := UInt64) counts.1 nBuckets.toUSize hm 0 0
    (push (emptyWithCapacity (ι := μ) (nBuckets + 1)) (ofNatUSize 0 0))
    (by rw [size_push, size_emptyWithCapacity]; rfl)

/-- `countOffsets` on the keys `sk`, at the output entry type `μ`: `countOffsetsStore`, wrapped; `none`
when a size does not fit a `USize` or the output does not have `nBuckets + 1` entries. -/
@[specialize] def countOffsetsKernel (μ : Type) [IndexInteger μ] {n : Nat} (sk : Store ι)
    (hk : size sk = n) (nBuckets : Nat) : Option (IndexArray.Storage (nBuckets + 1)) :=
  if hfit : CountFit nBuckets n then
    let out := countOffsetsStore μ sk hk nBuckets hfit
    if h : size out = nBuckets + 1 then some (wrap out h) else none
  else
    none

variable {n : Nat}

/-- The meaning of `countOffsets`: entry `s` is the number of positions `k` with `keys[k] < s`, the
storage chosen from `n + 1` as in `IndexArray.ofFn`. The cold branch of the size rule and the fallback of
the kernel. -/
@[noinline] def countOffsetsFormula (nBuckets : Nat) (keys : IndexArray n) : IndexArray (nBuckets + 1) :=
  IndexArray.ofFn (n + 1) (fun s => (Finset.univ.filter fun k : Fin n => keys[k] < s.1).card)
    (fun _ => Nat.lt_succ_of_le ((Finset.card_le_univ _).trans_eq (Fintype.card_fin n)))

/-- The counting kernel at the output entry type `μ` on the store `sk` of the keys, as an array; the formula
where the kernel gives `none`. -/
@[specialize] def countOffsetsArray (μ : Type) [IndexInteger μ] (nBuckets : Nat) (keys : IndexArray n)
    (sk : Store ι) (hk : size sk = n) : IndexArray (nBuckets + 1) :=
  match countOffsetsKernel μ sk hk nBuckets with
  | some r => Quot.mk _ r
  | none => countOffsetsFormula nBuckets keys

end Tensor.Internal

end NumLean
