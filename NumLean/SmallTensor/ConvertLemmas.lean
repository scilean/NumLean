/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.SmallTensor.Convert
public import NumLean.SmallTensor.OperationsLemmas
public import NumLean.SmallTensor.LinAlgLemmas
public import NumLean.Tensor.LinAlgLemmas

/-!
# Lemmas of the conversions between `R^[…]` and `SmallTensor R s`

The theorems about `SmallTensor/Convert.lean`, in the namespace `NumLean.SmallTensor.Lemmas`: the entries
of the conversions and their round trips, and the entries of the zero tensor of small tensors made from a flat fill
(`Tensor.Lemmas.getElem_ofFlat_replicate_zero`); `Tensor.Lemmas.getElem_toTensors_ofFn`: the rows of a tensor of small vectors made
by `ofFn`, read as a tensor of tensors; `Tensor.Lemmas.getElem_row`, `getElem_sumRows` and `sumRows_eq` (the sum of the
rows is the `Finset` sum of `Tensor.row u i`, in a commutative ring).
-/

@[expose] public section

namespace NumLean

open Tensor

open NumLean.Tensor.Lemmas

open Tensor FinHTuple

namespace SmallTensor.Lemmas

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs] {r : Rank} {s : Shape r}
  {Ks : Type} [ArrayType Ks R] [HasDefaultFlatRepr R Ks]
  {J : Type} {nJ : Nat} [IndexType J nJ] [TensorIndexType J nJ r s]
variable {m n : Nat}

/-! ### The flat index and the index type -/

/-- `flatIndex` is the flat position `IndexType.toFin` of the index type `FinHTuple s`. -/
theorem flatIndex_eq_toFin (i : FinHTuple s) : flatIndex i = IndexType.toFin i :=
  Fin.ext (flatIndex_val i)

/-- `unflatten` is `IndexType.fromFin` of the index type `FinHTuple s`. -/
theorem unflatten_eq_fromFin (k : Fin s.numel) :
    unflatten k = IndexType.fromFin (I := FinHTuple s) k := by
  have h := IndexType.fromFin_toFin (I := FinHTuple s) (unflatten k)
  rw [← flatIndex_eq_toFin, flatIndex_unflatten] at h
  exact h.symm

/-! ### Element-wise -/

@[simp] theorem getElem_toTensor (x : SmallTensor R s) (j : J) :
    (SmallTensor.toTensor (J := J) x)[j] = x[TensorIndexType.toFinHTuple j] :=
  Tensor.Lemmas.getElem_ofFn _ _

@[simp] theorem _root_.NumLean.Tensor.Lemmas.getElem_toSmallTensor (t : Tensor R J) (i : FinHTuple s) :
    (Tensor.toSmallTensor t : SmallTensor R s)[i] = t[TensorIndexType.fromFinHTuple (I := J) i] :=
  SmallTensorOps.get_ofFn _ _

omit [TensorIndexType J nJ r s] in
@[simp] theorem _root_.NumLean.Tensor.Lemmas.getElem_toSmallTensor_nat [TensorIndexType J nJ .leaf h(n)] (t : Tensor R J)
    (i : ℕ) (hi : i < n) :
    (Tensor.toSmallTensor t : R^⟦n⟧)[i] = t[TensorIndexType.fromFinHTuple (I := J) (ix1 ⟨i, hi⟩)] :=
  SmallTensorOps.get_ofFn _ _

omit [TensorIndexType J nJ r s] in
@[simp] theorem _root_.NumLean.Tensor.Lemmas.getElem_toSmallTensor_nat₂ [TensorIndexType J nJ (.prod .leaf .leaf) h(m, n)]
    (t : Tensor R J) (i j : ℕ) (hi : i < m) (hj : j < n) :
    (Tensor.toSmallTensor t : R^⟦m, n⟧)[i, j] =
      t[TensorIndexType.fromFinHTuple (I := J) (ix2 ⟨i, hi⟩ ⟨j, hj⟩)] :=
  SmallTensorOps.get_ofFn _ _

@[simp] theorem toSmallTensor_toTensor (x : SmallTensor R s) :
    Tensor.toSmallTensor (SmallTensor.toTensor (J := J) x) = x := by
  apply ext
  intro i
  simp

@[simp] theorem _root_.NumLean.Tensor.Lemmas.toTensor_toSmallTensor (t : Tensor R J) :
    SmallTensor.toTensor (Tensor.toSmallTensor t : SmallTensor R s) = t := by
  apply Tensor.Lemmas.ext
  intro j
  simp

/-! ### Zero-copy -/

section ZeroCopy

variable {I : Type} {nI : Nat} [IndexType I nI]

@[simp] theorem _root_.NumLean.Tensor.Lemmas.data_toSmallTensors (t : Tensor (Tensor R J) I) :
    (Tensor.toSmallTensors t : Tensor (SmallTensor R s) I).data = t.data := rfl

@[simp] theorem _root_.NumLean.Tensor.Lemmas.data_toTensors (t : Tensor (SmallTensor R s) I) :
    (Tensor.toTensors (J := J) t).data = t.data := rfl

@[simp] theorem _root_.NumLean.Tensor.Lemmas.toTensors_toSmallTensors (t : Tensor (Tensor R J) I) :
    Tensor.toTensors (Tensor.toSmallTensors t : Tensor (SmallTensor R s) I) = t := rfl

@[simp] theorem _root_.NumLean.Tensor.Lemmas.toSmallTensors_toTensors (t : Tensor (SmallTensor R s) I) :
    Tensor.toSmallTensors (Tensor.toTensors (J := J) t) = t := rfl

/-! ### The element law -/

/-- Component `k` of the small tensor stored at `i` is the stored scalar at `toFin i * numel s + k`:
the small tensors are stored row-major. -/
theorem get_getElem_eq_array_get (t : Tensor (SmallTensor R s) I) (i : I) (k : Fin s.numel) :
    t[i][unflatten k] = ArrayType.get t.data ((toFin i).1 * s.numel + k.1)
      (lt_size_data t (Nat.mul_add_lt_mul_of_lt_of_lt_right (toFin i).2 k.2)) := by
  have := HasFlatRepr.getComp_get_eq_array_get (X := SmallTensor R s) (Ks := Ks)
    t.data (Tensor.offset (nX := s.numel) i) k.1 (offset_add_width_le_size t i) k.2
  rw [getComp_eq_getElem] at this
  exact this

/-- The scalar count of a tensor of small matrices: `nI * (m * n)`, in the type of `flat`. -/
theorem size_flat_blocks (t : Tensor (SmallTensor R h(m, n)) I) :
    ArrayType.size t.flat.data = nI * (m * n) := by
  rw [size_data t.flat]; simp

/-- The position of entry `(a, b)` of block `k` is below the scalar count (the NumLean bound
`Nat.mul_add_lt_mul_of_lt_of_lt_right`, twice, with the sum associated as in the
statements below). -/
theorem blockIndex_lt {nI m n k a b : Nat} (hk : k < nI) (ha : a < m) (hb : b < n) :
    k * (m * n) + a * n + b < nI * (m * n) := by
  rw [Nat.add_assoc]
  exact Nat.mul_add_lt_mul_of_lt_of_lt_right hk (Nat.mul_add_lt_mul_of_lt_of_lt_right ha hb)

/-- Entry `(a, b)` of the block stored at `i` is the flat scalar at `toFin i * (m * n) + a * n + b`. -/
theorem getElem_getElem_eq_getElem_flat (t : Tensor (SmallTensor R h(m, n)) I) (i : I) (a b : Nat)
    (ha : a < m) (hb : b < n) :
    t[i][a, b] = t.flat[(toFin i).1 * (m * n) + a * n + b]'(blockIndex_lt (toFin i).2 ha hb) := by
  have h := get_getElem_eq_array_get (Ks := Ks) t i (flatIndex (ix2 ⟨a, ha⟩ ⟨b, hb⟩))
  rw [unflatten_flatIndex] at h
  have e : (flatIndex (ix2 ⟨a, ha⟩ ⟨b, hb⟩)).1 = a * n + b := by
    rfl
  refine h.trans ((ArrayType.get_congr t.data ?_ _ _).trans (get_data_eq_getElem_flat t _
    (by rw [size_data t]; exact blockIndex_lt (toFin i).2 ha hb)))
  rw [e, Nat.add_assoc]
  rfl

/-- Component `j` of the tensor stored at `i` is the stored scalar at `toFin i * nJ + toFin j`. -/
theorem getElem_getElem_eq_array_get (t : Tensor (Tensor R J) I) (i : I) (j : J) :
    t[i][j] = ArrayType.get t.data ((toFin i).1 * nJ + (toFin j).1)
      (lt_size_data t (Nat.mul_add_lt_mul_of_lt_of_lt_right (toFin i).2 (toFin j).2)) := by
  refine Eq.trans ?_ (Tensor.Lemmas.getComp_getElem_eq_get t i (toFin j).1 (toFin j).2)
  change ArrayType.get t[i].data ((toFin j).1 * 1) _ = ArrayType.get t[i].data (toFin j).1 _
  exact ArrayType.get_congr _ (Nat.mul_one _) _ _

variable [TensorIndexType.RowMajor J nJ r s]

/-- The flat position of the `J`-index of a multi-index is its row-major offset. -/
theorem toFin_fromFinHTuple_eq_flatIndex (j : FinHTuple s) :
    (toFin (TensorIndexType.fromFinHTuple (I := J) j)).1 = (flatIndex j).1 := by
  rw [TensorIndexType.RowMajor.toFin_eq_rowMajorIndex (I := J), flatIndex_eq_toFin]
  exact congrArg (fun k : FinHTuple s => (IndexType.toFin k).1)
    (TensorIndexType.toFinHTuple_fromFinHTuple (I := J) j)

/-- The element `i` of a tensor of tensors, converted, is the element `i` of its zero-copy
conversion. -/
theorem _root_.NumLean.Tensor.Lemmas.getElem_toSmallTensors (t : Tensor (Tensor R J) I) (i : I) :
    (Tensor.toSmallTensors t)[i] = Tensor.toSmallTensor t[i] := by
  have hJ : nJ = s.numel := TensorIndexTypeOfRank.card_eq_numel (I := J) (rank := r)
  apply ext
  intro j
  have h := get_getElem_eq_array_get (Ks := Ks) (Tensor.toSmallTensors t) i (flatIndex j)
  rw [unflatten_flatIndex] at h
  rw [Tensor.Lemmas.getElem_toSmallTensor, getElem_getElem_eq_array_get, h]
  exact ArrayType.get_congr _ (by rw [toFin_fromFinHTuple_eq_flatIndex, hJ]) _ _

/-- The element `i` of a tensor of small tensors, converted, is the element `i` of its zero-copy
conversion. -/
theorem _root_.NumLean.Tensor.Lemmas.getElem_toTensors (t : Tensor (SmallTensor R s) I) (i : I) :
    (Tensor.toTensors t : Tensor (Tensor R J) I)[i] = toTensor t[i] := by
  have hJ : nJ = s.numel := TensorIndexTypeOfRank.card_eq_numel (I := J) (rank := r)
  apply Tensor.Lemmas.ext
  intro j
  have h := get_getElem_eq_array_get (Ks := Ks) t i (flatIndex (TensorIndexType.toFinHTuple j))
  rw [unflatten_flatIndex] at h
  rw [getElem_toTensor, h, getElem_getElem_eq_array_get]
  have h1 : (toFin j).1 = (flatIndex (TensorIndexType.toFinHTuple j)).1 := by
    rw [← toFin_fromFinHTuple_eq_flatIndex (J := J), TensorIndexType.fromFinHTuple_toFinHTuple]
  exact ArrayType.get_congr _ (by rw [h1]; exact congrArg (fun m => (toFin i).1 * m + _) hJ) _ _

/-- **The component `k` of the row `i` of a tensor of small vectors made by `ofFn`, as a tensor of tensors**, is the
component `k` of `f i`, in every model. -/
theorem _root_.NumLean.Tensor.Lemmas.getElem_toTensors_ofFn {n m : Nat} (f : Fin n → SmallTensor R h(m)) (i : Fin n)
    (k : Fin m) :
    (Tensor.toTensors (Tensor.ofFn f : Tensor (SmallTensor R h(m)) (Fin n)) : Tensor (Tensor R (Fin m)) (Fin n))[i][k] =
      (f i)[k] := by
  rw [Tensor.Lemmas.getElem_toTensors, getElem_toTensor, Tensor.Lemmas.getElem_ofFn]
  rfl

/-- The tensor of small tensors made of the flat tensor `Tensor.replicate 0` (one fill of `nI * numel s` scalars, the
storage shared) has the zero small tensor at every entry. It is how a zero start is made for a tensor of small tensors:
`Tensor.replicate 0` of small tensors fills block by block. -/
theorem _root_.NumLean.Tensor.Lemmas.getElem_ofFlat_replicate_zero [Zero R] {nI : Nat} [IndexType I nI] (i : I) :
    (Tensor.ofFlat (X := SmallTensor R s) (I := I) (Tensor.replicate (0 : R) : Tensor R (Fin (nI * s.numel))))[i] =
      0 := by
  apply ext
  intro j
  have h := get_getElem_eq_array_get (Ks := Ks)
    (Tensor.ofFlat (X := SmallTensor R s) (I := I) (Tensor.replicate (0 : R) : Tensor R (Fin (nI * s.numel)))) i
    (flatIndex j)
  rw [unflatten_flatIndex] at h
  rw [h, SmallTensor.Lemmas.getElem_zero]
  have hk : (toFin i).1 * s.numel + (flatIndex j).1 < nI * s.numel :=
    Nat.mul_add_lt_mul_of_lt_of_lt_right (toFin i).2 (flatIndex j).2
  exact (Tensor.Lemmas.getElem_eq_get_data (Tensor.replicate (0 : R) : Tensor R (Fin (nI * s.numel)))
    ⟨_, hk⟩ (by rw [Tensor.size_data, Nat.mul_one]; exact hk)).symm.trans (Tensor.Lemmas.getElem_replicate _ _)

end ZeroCopy

/-! ### The rows of a matrix -/

section Rows

/-- The component `k` of the row `i` is the entry `(i, k)`. -/
@[simp] theorem _root_.NumLean.Tensor.Lemmas.getElem_row (u : Tensor R (Fin n × Fin m)) (i : Fin n) (k : ℕ)
    (hk : k < m) : (u.row i)[k] = u[(i, (⟨k, hk⟩ : Fin m))] :=
  getElem_ofFn1 _ k hk

/-- The component `k` of the sum of the rows is the sum of the column `k`. -/
theorem _root_.NumLean.Tensor.Lemmas.getElem_sumRows [CommRing R] [Star R] [TensorRingOps Ks R]
    [LawfulTensorRingOps Ks R] (u : Tensor R (Fin n × Fin m)) (k : ℕ) (hk : k < m) :
    u.sumRows[k] = ∑ i : Fin n, u[(i, (⟨k, hk⟩ : Fin m))] := by
  rw [Tensor.sumRows, getElem_ofFn1, Tensor.Lemmas.sum_eq_sum]
  exact Finset.sum_congr rfl fun i _ => Tensor.Lemmas.getElem_ofFn _ i

/-- **The sum of the rows** is the `Finset` sum of the rows. -/
theorem _root_.NumLean.Tensor.Lemmas.sumRows_eq [CommRing R] [Star R] [TensorRingOps Ks R]
    [LawfulTensorRingOps Ks R] (u : Tensor R (Fin n × Fin m)) : u.sumRows = ∑ i : Fin n, u.row i := by
  refine ext_nat fun k hk => ?_
  rw [Tensor.Lemmas.getElem_sumRows u k hk, getElem_sum Finset.univ (fun i => u.row i) ⟨k, hk⟩]
  exact Finset.sum_congr rfl fun i _ => (Tensor.Lemmas.getElem_row u i k hk).symm

end Rows

end SmallTensor.Lemmas

end NumLean
