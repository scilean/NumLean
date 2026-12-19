/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.IdxLemmas
public import NumLean.Index.TensorIndexTypeLemmas
public import NumLean.Index.UntypedIndex

/-!
# Index-type instances of `Idx`

`Idx lo hi` is an index type of length `(hi - lo).toNat` (`IndexType`, `TensorIndexType`, `RowMajor`),
so `R^[Idx lo hi]` and `R^[Idx (-1) (n + 1), Idx 0 m]` are tensors, and an untyped index
(`UntypedIndex`) with raw type `Int` and the domain `lo ≤ k ∧ k < hi` (`ofRaw k h = ⟨k, h.1, h.2⟩`), so `x[k]`
works for `k : Int`.
An `Idx lo hi` is a raw index into every index type that accepts raw `Int` indices, through its value
(`Idx.instUntypedIndexIdx`, below the reflexive instance), so `x[i]` works for `i : Idx 0 n` on
`R^[Idx (-1) (n + 1)]` and on `R^[n]`, and `x[i, j]` with components of other bounds; the bounds are found by
`idx_bounds` (`NumLean/Tactic/IdxBounds.lean`). Raw `Nat`, `Int64` and `Int32` indices are accepted too.

The length is the single generic `(hi - lo).toNat`; there is no dedicated instance for `Idx 0 ↑n` and
no simp lemma on the length. Instance search accepts `5` for `(5 - 0).toNat` and `n` for `(↑n - 0).toNat`,
and the simp set of Mathlib normalises `(↑n - 0).toNat` to `n`. A dedicated `IndexType (Idx 0 ↑n) n` would
not be reducibly equal to the generic instance (`((n : Int) - 0).toNat = n` is not `with_reducible rfl`),
so every `Idx` lemma would need a second copy. The type is in `NumLean/Index/Idx.lean` and the `Fintype`
instance in `NumLean/Index/IdxLemmas.lean`.

The theorems that the instances do not need are in `Index/Idx/InstancesLemmas.lean`.
-/

@[expose] public section

namespace NumLean

/-- `Idx lo hi` is in bijection with `Fin (hi - lo).toNat` by `i ↦ i - lo`, written out so that
compiled code does not go through an `Equiv`. The offset `(i.val - lo).toNat` and the length `(hi - lo).toNat` are
computed in `Int` at run time: a read of `Float64^[Idx 0 m, Idx 0 n]` at `Idx64` does 2 `Int64.toInt` and 3 `Int.toNat`
(pinned by section (c) of `Tests/IR/IdxIR.lean`). Removing this needs a run-time offset path for `Idx`. -/
@[inline]
instance Idx.instIndexType {lo hi : Int} : IndexType (Idx lo hi) (hi - lo).toNat where
  toFin i := ⟨(i.val - lo).toNat, by have := i.lo_le; have := i.lt_hi; omega⟩
  fromFin k := ⟨lo + k.val, by omega, by have := k.2; omega⟩
  left_inv i := by
    apply Idx.ext
    have := i.lo_le
    show lo + ((i.val - lo).toNat : Int) = i.val
    omega
  right_inv k := by
    apply Fin.ext
    show (lo + (k.val : Int) - lo).toNat = k.val
    omega

/-- `Idx lo hi` is a tensor index type of rank one. -/
instance Idx.instTensorIndexType {lo hi : Int} :
    TensorIndexType (Idx lo hi) (hi - lo).toNat .leaf (.leaf (hi - lo).toNat) where

instance Idx.instRowMajor {lo hi : Int} :
    TensorIndexType.RowMajor (Idx lo hi) (hi - lo).toNat .leaf (.leaf (hi - lo).toNat) where
  toFin_eq_rowMajorIndex i := by
    simp [TensorIndexTypeOfRank.tensorEquiv, FinHTuple.equivFin, IndexType.equivFin,
      HTuple.rowMajorIndex, HTuple.numel]

/-- A raw `Int` index `k` with `lo ≤ k < hi` names the `Idx lo hi` with that value. -/
instance Idx.instUntypedIndex {lo hi : Int} :
    UntypedIndex (Idx lo hi) Int (fun k => lo ≤ k ∧ k < hi) where
  ofRaw k h := ⟨k, h.1, h.2⟩
  ofRaw_injective _ _ h := congrArg Idx.val h

/-- A raw `Nat` index `k` with `lo ≤ k < hi` names the `Idx lo hi` with value `k`. -/
instance Idx.instUntypedIndexNat {lo hi : Int} :
    UntypedIndex (Idx lo hi) Nat (fun k => lo ≤ (k : Int) ∧ (k : Int) < hi) where
  ofRaw k h := ⟨k, h.1, h.2⟩
  ofRaw_injective _ _ h := by have := congrArg Idx.val h; simp only at this; omega

/-- A raw `Int64` index `i` with `lo ≤ i.toInt < hi` names the `Idx lo hi` with value `i.toInt`. -/
instance Idx.instUntypedIndexInt64 {lo hi : Int} :
    UntypedIndex (Idx lo hi) Int64 (fun i => lo ≤ i.toInt ∧ i.toInt < hi) where
  ofRaw i h := ⟨i.toInt, h.1, h.2⟩
  ofRaw_injective _ _ h := Int64.toInt_inj.mp (congrArg Idx.val h)

/-- A raw `Int32` index `i` with `lo ≤ i.toInt < hi` names the `Idx lo hi` with value `i.toInt`. -/
instance Idx.instUntypedIndexInt32 {lo hi : Int} :
    UntypedIndex (Idx lo hi) Int32 (fun i => lo ≤ i.toInt ∧ i.toInt < hi) where
  ofRaw i h := ⟨i.toInt, h.1, h.2⟩
  ofRaw_injective _ _ h := Int32.toInt_inj.mp (congrArg Idx.val h)

/-! ### Indexing by an `Idx` of other bounds

An `i : Idx lo hi` is a raw index into an index type `I` that accepts raw `Int` indices, through its
value: `UntypedIndex I (Idx lo hi) (fun i => dom i.val)` from `UntypedIndex I Int dom`, with
`ofRaw i h = ofRaw i.val h`. The `GetElem` and `SetElem` instances of `Tensor` at an untyped index then give
`x[i]` for `i : Idx 0 n` on `R^[Idx (-1) (n + 1)]` and on `R^[m]`, and `x[i, j]` with components of other
bounds, with the bound `-1 ≤ i.val ∧ i.val < n + 1` found by `idx_bounds`
(`NumLean/Tactic/IdxBounds.lean`). The simp lemmas `Idx.Lemmas.getElem_eq_getElem_val` and
`Idx.Lemmas.setElem_eq_setElem_val` that turn it into the raw `Int` read are in `Tensor/BasicLemmas.lean`.

Priority below the reflexive instance `UntypedIndex.instRefl` (`low`): a product component whose type is the
tensor's own `Idx lo hi` keeps the reflexive instance, with domain `True` and no bound to prove. -/

/-- An `i : Idx lo hi` is a raw index into `I` through its value `i.val`, when `I` accepts raw `Int` indices. -/
instance (priority := low - 1) Idx.instUntypedIndexIdx {I : Type u} {lo hi : Int} {dom : Int → Prop}
    [UntypedIndex I Int dom] : UntypedIndex I (Idx lo hi) (fun i => dom i.val) where
  ofRaw i h := UntypedIndex.ofRaw i.val h
  ofRaw_injective hi hj h := Idx.ext (UntypedIndex.ofRaw_injective hi hj h)

end NumLean
