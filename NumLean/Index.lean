/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.FinHTuple
public import NumLean.Index.FinHTupleLemmas
public import NumLean.Index.FinHTuple.Map
public import NumLean.Index.FinHTuple.MapLemmas
public import NumLean.Index.FinHTuple.Permute
public import NumLean.Index.HTuple
public import NumLean.Index.HTuple.Algebra
public import NumLean.Index.HTuple.AlgebraLemmas
public import NumLean.Index.HTupleLemmas
public import NumLean.Index.HTuple.Map
public import NumLean.Index.HTuple.Notation
public import NumLean.Index.HTuple.Order
public import NumLean.Index.HTuple.OrderLemmas
public import NumLean.Index.HTuple.Refines
public import NumLean.Index.HTuple.RefinesLemmas
public import NumLean.Index.Idx
public import NumLean.Index.Idx.Instances
public import NumLean.Index.Idx.InstancesLemmas
public import NumLean.Index.IdxLemmas
public import NumLean.Index.Idx.Machine
public import NumLean.Index.Idx.MachineLemmas
public import NumLean.Index.IndexType
public import NumLean.Index.IndexTypeLemmas
public import NumLean.Index.Internal.Descriptor
public import NumLean.Index.Internal.FlatPosition
public import NumLean.Index.Internal.LayoutInjective
public import NumLean.Index.Internal.LayoutPermute
public import NumLean.Index.Internal.LayoutRange
public import NumLean.Index.Internal.Pretty
public import NumLean.Index.Internal.RowMajor
public import NumLean.Index.Internal.Triangular
public import NumLean.Index.Layout
public import NumLean.Index.LayoutLemmas
public import NumLean.Index.Order
public import NumLean.Index.OrderLemmas
public import NumLean.Index.HTuple.Range
public import NumLean.Index.HTuple.RangeLemmas
public import NumLean.Index.Shape
public import NumLean.Index.ShapeLemmas
public import NumLean.Index.TensorIndexTypeInstances
public import NumLean.Index.TensorIndexTypeLemmas
public import NumLean.Index.Triangular
public import NumLean.Index.TriangularLemmas
public import NumLean.Index.UntypedIndex

/-!
# Index: index types, shapes and layouts

How tensor entries are addressed. The theorems about the index types are in the namespace `X.Lemmas`
(`HTuple.Lemmas.…`, `FinHTuple.Lemmas.…`, `FinHTupleMap.Lemmas.…`, `Idx.Lemmas.…`, `IdxOf.Lemmas.…`), so that
`x.` completion offers the functions only; the lemmas of the `Prop` predicates keep their names.

* `IndexType.lean`, `Order.lean`, `UntypedIndex.lean`: the class of finite index types, the order
  wrappers and the untyped indices.
* `HTuple.lean`: hierarchical tuples (`HTuple`); `HTuple/`: their notation (`Notation`), affine
  maps (`Map`), operations and algebra (`Algebra`), orders (`Order`), the refinement of profiles
  (`Refines`) and ranges (`Range`).
* `FinHTuple.lean`: bounded tuples; `FinHTuple/Map.lean`: bounded affine maps between tuples and
  their constructors; `FinHTuple/Permute.lean`: the associators, with which (and the swap, `pair`, `comp`) every
  permutation of the axes is a layout and a bijection by its parts.
* `Idx.lean`: integer indices `Idx lo hi` with bounds, and their equivalence with `Fin n`;
  `Idx/Machine.lean`: machine-integer indices `Idx64 lo hi` and `Idx32 lo hi` (one structure `IdxOf`);
  `Idx/Instances.lean`: their index-type instances.
* `Shape.lean`: tensor ranks, shapes and indices and the tensor index type classes.
* `Layout.lean`: the layouts of tensors (`Tensor.Layout`, `id`, `rowMajor`, `colMajor`,
  `contiguous1D`, `swap`).

The instances are declared in public files: `IndexType` of `Empty`, `Unit`, `Fin n`, `Bool`, products
and sums in `IndexType.lean`, the raw integer indices in `UntypedIndex.lean`, the orders of products and
vectors in `Order.lean`, the tensor index classes in `TensorIndexTypeInstances.lean`, those of `Idx` in
`Idx/Instances.lean`. The lemmas are in the `…Lemmas.lean` files. The descriptors, the row-major
bijections and the layout proofs are in `Internal/`.
-/

@[expose] public section
