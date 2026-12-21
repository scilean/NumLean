/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.SmallTensor.Operations
public import NumLean.SmallTensor.BasicLemmas
public import NumLean.Tensor.HasFlatRepr
public import NumLean.Index.Shape
public import NumLean.Index.ShapeLemmas
public import NumLean.Index.TensorIndexTypeLemmas
public import NumLean.Tensor.Internal.Flat
public import NumLean.Tensor.LinAlg

/-!
# Conversions between `R^[…]` and `SmallTensor R s`

A tensor `Tensor R J` indexed by a tensor index type `J` of shape `s` (`TensorIndexType J nJ r s`:
`Fin n` for `h(n)`, `Fin m × Fin n` for `h(m, n)`, `Unit`, products, and `FinHTuple s` itself) and
the small tensor `SmallTensor R s` hold the same components. `J` is implicit and comes from the
expected type or from the argument: `(x.toTensor : Float64^[3, 3])`, `Tensor.toSmallTensor (t : Float64^[3])`.

Element-wise: `SmallTensor.toTensor` and `Tensor.toSmallTensor` rebuild the value from its components
(`Tensor.ofFn` of `get` at `toFinHTuple`, `SmallTensor.ofFn` of `getElem` at `fromFinHTuple`). They are
mutually inverse (`SmallTensor.Lemmas.toSmallTensor_toTensor`, `Tensor.Lemmas.toTensor_toSmallTensor`), generically in the scalar. At `ℝ`
neither is the identity: the small tensor is the function model and the tensor is a packed array.

Zero-copy: a tensor of tensors `(R^[s])^[n] = Tensor (Tensor R J) I` and a tensor of small tensors
`(SmallTensor R s)^[n] = Tensor (SmallTensor R s) I` are both one flat storage of `nI * numel s` scalars
(`nJ = numel s`, `card_eq_numel`), so `Tensor.toSmallTensors` and `Tensor.toTensors` only change
the type: the result shares `.data` (`Tensor.Lemmas.data_toSmallTensors`, `rfl`). The size proof is the only work.
`Tests/SmallTensor/Convert.lean` checks the sharing with `ptrAddrUnsafe`.

The elements agree: `(Tensor.toSmallTensors t)[i] = Tensor.toSmallTensor t[i]` and `(Tensor.toTensors t)[i] = toTensor t[i]`
(`Tensor.Lemmas.getElem_toSmallTensors`, `Tensor.Lemmas.getElem_toTensors`), for every scalar, floats included. They need the flat
position of `J` to be the row-major offset of its tensor index (`TensorIndexType.RowMajor`, which
every index type of `NumLean/Index/TensorIndexTypeLemmas.lean` has), because the small tensors are
stored row-major (`SmallTensor.Lemmas.getComp_eq_getElem`) and a tensor of tensors stores `t[i][j]` at
`toFin i * nJ + toFin j`.

A fallback element read from a packed tensor, `(Tensor.toSmallTensors t)[i]`, copies `numel s` scalars
(`HasFlatRepr.get` returns an owning value); the whole-buffer conversion does not.

The rows of a matrix: `Tensor.row u i` is the row `i` of `u : R^[n, m]` as a small vector `R^⟦m⟧`, and
`Tensor.sumRows u` the sum of the rows (one `Tensor.sum` per column).

The conversions that take a tensor are in the namespace `Tensor` (`Tensor.toSmallTensor`,
`Tensor.toSmallTensors`, `Tensor.toTensors`), so `t.` offers them; `SmallTensor.toTensor` takes a small
tensor. The theorems are in `SmallTensor/ConvertLemmas.lean`, in the namespace `SmallTensor.Lemmas`.
-/

@[expose] public section

namespace NumLean

open Tensor

open NumLean.Tensor.Lemmas

open Tensor FinHTuple

namespace SmallTensor

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs] {r : Rank} {s : Shape r}
  {Ks : Type} [ArrayType Ks R] [HasDefaultFlatRepr R Ks]
  {J : Type} {nJ : Nat} [IndexType J nJ] [TensorIndexType J nJ r s]
variable {m n : Nat}

/-! ### The flat index and the index type -/

/-! ### Element-wise -/

/-- The tensor with the components of `x`, indexed by `J` (given by the expected type). -/
@[inline] def toTensor (x : SmallTensor R s) : Tensor R J :=
  Tensor.ofFn fun j => x.get (TensorIndexType.toFinHTuple j)

/-- The small tensor with the components of `t`. -/
@[inline] def _root_.NumLean.Tensor.toSmallTensor (t : Tensor R J) : SmallTensor R s :=
  SmallTensor.ofFn fun i => t[TensorIndexType.fromFinHTuple (I := J) i]

/-! ### Zero-copy -/

section ZeroCopy

variable {I : Type} {nI : Nat} [IndexType I nI]

/-- A tensor of tensors as a tensor of small tensors: the same storage, shared. -/
@[inline] def _root_.NumLean.Tensor.toSmallTensors (t : Tensor (Tensor R J) I) : Tensor (SmallTensor R s) I :=
  ⟨t.data, by
    rw [t.size_data, flatLength_one, TensorIndexTypeOfRank.card_eq_numel (I := J) (rank := r)]⟩

/-- A tensor of small tensors as a tensor of tensors: the same storage, shared. -/
@[inline] def _root_.NumLean.Tensor.toTensors (t : Tensor (SmallTensor R s) I) : Tensor (Tensor R J) I :=
  ⟨t.data, by
    rw [t.size_data, flatLength_one, TensorIndexTypeOfRank.card_eq_numel (I := J) (rank := r)]⟩

/-! ### The element law -/

end ZeroCopy

/-! ### The rows of a matrix -/

section Rows

/-- The row `i` of `u : R^[n, m]`, as a small vector: its component `k` is the entry `(i, k)`. -/
@[inline] def _root_.NumLean.Tensor.row (u : Tensor R (Fin n × Fin m)) (i : Fin n) : R^⟦m⟧ :=
  ofFn1 fun k => u[(i, k)]

/-- The sum of the rows of `u : R^[n, m]`: its component `k` is the sum of the column `k`, `Tensor.sum` of the
entries `(i, k)` over `i` (`Tensor.Lemmas.sumRows_eq`: the sum of the rows `Tensor.row u i`). It is not a compiled
reduction along an axis: every column is copied into a new tensor of `n` entries by `Tensor.ofFn`, a loop on the host with
the stride `m`, and then summed, so the cost is `m` allocations and `m` passes over `u`. Use it for a total or an error
norm, not in an inner loop. -/
@[inline] def _root_.NumLean.Tensor.sumRows [RingOps R] [Star R] [TensorRingOps Ks R] (u : Tensor R (Fin n × Fin m)) :
    R^⟦m⟧ :=
  ofFn1 fun k => (Tensor.ofFn fun i : Fin n => u[(i, k)] : Tensor R (Fin n)).sum

end Rows

end SmallTensor

end NumLean
