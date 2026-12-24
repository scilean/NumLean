/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.LayoutLemmas
public import NumLean.Index.FinHTupleLemmas
public import NumLean.Index.IndexTypeLemmas
public import NumLean.Index.Internal.RowMajor
public import NumLean.Index.HTuple.RangeLemmas
public import NumLean.Index.Shape

/-!
# Instances of the tensor index type classes

`TensorIndexTypeOfRank`, `TensorIndexType` and `RowMajor` for `Unit`, `Fin n`, `FinHTuple shape` and
products, `IndexType (FinHTuple shape)` (`finHTupleIndexType`), `indexTypeOfShapeIndexType` and
`indexTypeOfShapeTensorIndexType`, and the lemmas on the conversions between flat and tensor-shaped
indices (`FinHTuple.Lemmas.fromFin_leaf`, `FinHTuple.ofIndex`, `FinHTuple.Lemmas.sum_fromFin`, …). It serves the
classes in `NumLean/Index/Shape.lean`; it imports `Index/Layout` and its lemmas for `Tensor.Lemmas.layout_id_fromFin`.

The theorems that the instances do not need are in `Index/TensorIndexTypeLemmas.lean`.
-/

@[expose] public section

namespace NumLean

open Tensor

namespace TensorIndexType

open TensorIndexTypeOfRank

/-- `Unit` is the canonical scalar-tensor index: rank zero has one entry. -/
instance : TensorIndexTypeOfRank Unit 1 .unit h() where
  card_eq_numel := rfl
  tensorEquiv := (IndexType.equivFin (I := Unit)).trans (FinHTuple.equivFin h()).symm

/-- Any index type is tensor index type of rank 1. -/
instance {I nI} [IndexType I nI] : TensorIndexTypeOfRank I nI .leaf (.leaf nI) where
  card_eq_numel := by rfl
  tensorEquiv := (IndexType.equivFin (I := I)).trans (FinHTuple.equivFin h(nI)).symm

/-- Bounded tuples are flat-indexed row-major. `toFin` is computed by `HTuple.rowMajorIndex`
(equal to `FinHTuple.equivFin`, see `finHTuple_toFin_eq_equivFin`) so that compiled code does not
build the nested `Equiv`s of `equivFin` on every access. -/
instance finHTupleIndexType {r} {shape : HTuple Nat r} :
    IndexType (FinHTuple shape) shape.numel where
  toFin i := ⟨i.val.rowMajorIndex shape, HTuple.Lemmas.rowMajorIndex_lt_numel i.2⟩
  fromFin i := (FinHTuple.equivFin shape).symm i
  left_inv := by
    intro i
    have h : (⟨i.val.rowMajorIndex shape, HTuple.Lemmas.rowMajorIndex_lt_numel i.2⟩ : Fin shape.numel)
        = FinHTuple.equivFin shape i := by
      ext; rw [FinHTuple.Lemmas.equivFin_val_eq_linearIndex_zero, HTuple.Range.linearIndex_zero]
    change (FinHTuple.equivFin shape).symm ⟨_, _⟩ = i
    rw [h, Equiv.symm_apply_apply]
  right_inv := by
    intro i
    apply Fin.ext
    have h := FinHTuple.Lemmas.equivFin_val_eq_linearIndex_zero shape ((FinHTuple.equivFin shape).symm i)
    rw [Equiv.apply_symm_apply, HTuple.Range.linearIndex_zero] at h
    exact h.symm

/-- `fromFin` of the leaf tuple `FinHTuple h(n)` wraps the index. -/
theorem _root_.NumLean.FinHTuple.Lemmas.fromFin_leaf (n : Nat) (j : Fin n) :
    fromFin (I := FinHTuple h(n)) j = ⟨h(j.1), j.2⟩ :=
  rfl

open NumLean.FinHTuple.Lemmas

/-- The one-entry tuple of an index `i : I` of an `IndexType I n`: its flat position `toFin i` as a
leaf of `FinHTuple h(n)` (the row index the products of `Tensor/LinAlg.lean` pass to the kernels).
It is `fromFin (toFin i)` (`FinHTuple.Lemmas.fromFin_leaf`); an `abbrev`, so that the anonymous constructor
it stands for matches it. -/
abbrev _root_.NumLean.FinHTuple.ofIndex {I : Type*} {n : Nat} [IndexType I n] (i : I) :
    FinHTuple h(n) :=
  ⟨h((toFin i).1), (toFin i).2⟩

theorem finHTuple_toFin_eq_equivFin {r} {shape : HTuple Nat r} (i : FinHTuple shape) :
    toFin i = FinHTuple.equivFin shape i := by
  ext; change i.val.rowMajorIndex shape = _
  rw [FinHTuple.Lemmas.equivFin_val_eq_linearIndex_zero, HTuple.Range.linearIndex_zero]

instance {r} {shape : HTuple Nat r} :
    @TensorIndexTypeOfRank (FinHTuple shape) shape.numel r shape
      (finHTupleIndexType (r := r) (shape := shape)) where
  card_eq_numel := by simp
  tensorEquiv := Equiv.refl _

/-- A tensor-shaped index type is its own tensor index type: its shape is the canonical one. -/
instance {r} {shape : HTuple Nat r} :
    TensorIndexType (FinHTuple shape) shape.numel r shape where

/-- Default h-rank of `Fin n` is `.leaf` -/
instance : TensorIndexType (Fin n) n .leaf (.leaf n) where

/-- The canonical rank-zero tensor index is `Unit`. -/
instance : TensorIndexType Unit 1 .unit h() where

open TensorIndexTypeOfRank

instance {I : Type u} {J : Type v} {nI nJ : Nat}
    {p q : HTuple.Profile} {shapeI : HTuple Nat p} {shapeJ : HTuple Nat q}
    [IndexType I nI] [IndexType J nJ]
    [TensorIndexTypeOfRank I nI p shapeI] [TensorIndexTypeOfRank J nJ q shapeJ] :
    TensorIndexTypeOfRank (I × J) (nI * nJ) (.prod p q) (HTuple.prod shapeI shapeJ) where
  card_eq_numel := by
    simp [HTuple.numel, card_eq_numel (I:=I) (rank := p), card_eq_numel (I:=J) (rank := q)]
  tensorEquiv := (Equiv.prodCongr tensorEquiv tensorEquiv).trans (FinHTuple.prodEquiv _ _).symm

instance {I : Type u} {J : Type v} {nI nJ : Nat}
    {p q : HTuple.Profile} {shapeI : HTuple Nat p} {shapeJ : HTuple Nat q}
    [IndexType I nI] [IndexType J nJ]
    [TensorIndexType I nI p shapeI] [TensorIndexType J nJ q shapeJ] :
    TensorIndexType (I × J) (nI * nJ) (.prod p q) (HTuple.prod shapeI shapeJ) where

instance {r} {shape : HTuple Nat r} : RowMajor (FinHTuple shape) shape.numel r shape where
  toFin_eq_rowMajorIndex _ := rfl

instance {n : Nat} : RowMajor (Fin n) n .leaf (.leaf n) where
  toFin_eq_rowMajorIndex i := by
    simp [TensorIndexTypeOfRank.tensorEquiv, FinHTuple.equivFin, IndexType.equivFin,
      HTuple.rowMajorIndex, HTuple.numel]

instance : RowMajor Unit 1 .unit h() where
  toFin_eq_rowMajorIndex i := by
    cases i
    have := (toFin PUnit.unit).2
    change (toFin PUnit.unit).1 = 0
    omega

instance {I : Type u} {J : Type v} {nI nJ : Nat}
    {p q : HTuple.Profile} {shapeI : HTuple Nat p} {shapeJ : HTuple Nat q}
    [IndexType I nI] [IndexType J nJ]
    [TensorIndexType I nI p shapeI] [TensorIndexType J nJ q shapeJ]
    [RowMajor I nI p shapeI] [RowMajor J nJ q shapeJ] :
    RowMajor (I × J) (nI * nJ) (.prod p q) (HTuple.prod shapeI shapeJ) where
  toFin_eq_rowMajorIndex ij := by
    cases ij with | mk i j =>
    have hi := RowMajor.toFin_eq_rowMajorIndex (I := I) i
    have hj := RowMajor.toFin_eq_rowMajorIndex (I := J) j
    have hJ := TensorIndexTypeOfRank.card_eq_numel (I := J) (rank := q)
    change (toFin j).1 + nJ * (toFin i).1 = HTuple.rowMajorIndex
      (HTuple.prod (tensorEquiv i).1 (tensorEquiv j).1) (HTuple.prod shapeI shapeJ)
    simp only [HTuple.rowMajorIndex]
    rw [hi, hj, ← hJ]

@[reducible] def indexTypeOfShapeIndexType : {r : Rank} → (shape : Shape r) →
    IndexType (Tensor.indexTypeOfShape shape) shape.numel
  | _, .unit => by
      change IndexType Unit 1
      infer_instance
  | _, .leaf n => by
      change IndexType (Fin n) n
      infer_instance
  | _, .prod left right => by
      letI := indexTypeOfShapeIndexType left
      letI := indexTypeOfShapeIndexType right
      change IndexType (Tensor.indexTypeOfShape left × Tensor.indexTypeOfShape right)
        (left.numel * right.numel)
      exact inferInstance

attribute [instance] indexTypeOfShapeIndexType

/-- The recursively computed index type of any shape carries its canonical tensor layout.

This instance is useful when the shape is a runtime value: once the shape is brought into scope,
the resulting index type is still available without requiring its profile to be known in advance. -/
@[reducible] def indexTypeOfShapeTensorIndexType : {r : Rank} → (shape : Shape r) →
    TensorIndexType (Tensor.indexTypeOfShape shape) shape.numel r shape
  | _, .unit => by
      letI := indexTypeOfShapeIndexType h()
      change TensorIndexType Unit 1 .unit h()
      infer_instance
  | _, .leaf n => by
      letI := indexTypeOfShapeIndexType h(n)
      change TensorIndexType (Fin n) n .leaf h(n)
      infer_instance
  | _, .prod left right => by
      letI := indexTypeOfShapeIndexType left
      letI := indexTypeOfShapeIndexType right
      letI := indexTypeOfShapeIndexType (.prod left right)
      letI := indexTypeOfShapeTensorIndexType left
      letI := indexTypeOfShapeTensorIndexType right
      change TensorIndexType (Tensor.indexTypeOfShape left × Tensor.indexTypeOfShape right)
        (left.numel * right.numel) (.prod _ _) (.prod left right)
      exact inferInstance

attribute [instance] indexTypeOfShapeTensorIndexType

end TensorIndexType

end NumLean
