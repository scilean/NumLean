/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Benchmarks.Kernel.Host.TableLayouts
public import Tests.Util
public meta import Tests.Util

/-! The BLAS-1 kernels on the profile-specialized traversal (`Tensor.walk1`/`walk2`,
`NumLean/Interface/Host/Internal/LayoutWalk.lean`): `ArrayType.tensorSum`, `tensorDot`, `tensorAxpy`,
`tensorAxpySelf`, `tensorScal` and `tensorMul`, and the data-moving kernels `copySlice`,
`copySliceSelf`, `swapSliceSelf` and `tensorScatterAdd` (a broadcast destination: repeated
destinations accumulate in order), together with `layoutCount` and `layoutContiguous` against a
`List Nat` reference, and the gather of `View.extract` (`ArrayType.layoutGatherImpl`) against the
elements at a `List` of reference offsets, at `Buffer Float` and at `Buffer Complex64` (the
generic loops, not the native `Complex64` kernels), compared exactly with the `Vector` reference
model on finite data.

Profiles: `hp()`, `hp(•)`, `hp(•,•)`, `hp(•,•,•)`, `hp((•,•),•)` and products with a unit factor
on either side. The layouts have nonzero offsets and non-contiguous strides; the source `x` is
transposed (column-major) from rank 2 on; a second source has a stride-0 (broadcast) axis; the
`tensorAxpySelf` source and destination are disjoint strided slices of one storage.

The matrix kernels `tensorGemv`, `tensorGer` and `tensorGemm` (nested walks) at both storages:
row, column and `k` groups of rank 0, 1 and 2, embedded with nonzero offsets and strides ≠ 1,
with row-major and column-major (transposed) matrices, conjugated and not, with and without a `beta`, and the fresh products.

`runCase`, `runMatVec`, `runMatMul` and `runBatchMatMul` take the structure `TensorRingOps` under test: the generic one and the
ones compiled once per scalar (`Loops64.ops`, …). `runShape`, `runMatrixInPlace`: empty axes, four axes, and that an update of a
destination that nobody else holds makes no copy. These drivers are compiled once (`@[nospecialize]`) and call the methods as code
generic in the scalar does; `runContiguous` and `runGatherAll` are compiled at each scalar. -/

@[expose] public section

namespace NumLean.Tests.LayoutWalkKernels

set_option backward.do.legacy false

open NumLean Tensor NumLean.Benchmarks.Host.Table
open NumLean.Tests.Util

def mkComplex (n seed : Nat) : Tensor Complex64 (Fin n) :=
  Tensor.ofFn fun i => ⟨rand seed (2 * i.val), rand seed (2 * i.val + 1)⟩

/-! ### Layouts -/

/-- Even and odd positions of a stride-2 walk do not meet. -/
theorem disjoint_s1 {len n : Nat} (h₀ : 0 + len * 2 ≤ n ∧ 2 ≠ 0) (h₁ : 1 + len * 2 ≤ n ∧ 2 ≠ 0) :
    Disjoint (s1 len n 0 2 h₀).range (s1 len n 1 2 h₁).range := by
  apply FinHTupleMap.Lemmas.disjoint_range_of_eval_ne
  intro ⟨.leaf i, _⟩ ⟨.leaf j, _⟩ hij
  simp [s1] at hij
  omega

theorem disjoint_at0 {n a b : Nat} (ha : a < n) (hb : b < n) (hab : a ≠ b) :
    Disjoint (at0 n a ha).range (at0 n b hb).range := by
  apply FinHTupleMap.Lemmas.disjoint_range_of_eval_ne
  intro i j hij
  simp [at0] at hij
  exact hab hij

/-! ### Checks -/

section Generic

variable {Ks K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K] [Star K] [BEq K]

def vecEq {n : Nat} (x : Tensor K (Fin n)) (y : _root_.Vector K n) : Bool :=
  x.toVector.toArray == y.toArray

/-- Reference for `Tensor.layoutContiguous`: walking the axes from the last one, every axis of
extent `≠ 1` has the product of the later extents as its stride. -/
def refContiguous (shape strides : List Nat) : Bool :=
  ((shape.zip strides).foldr
    (fun (ns : Nat × Nat) (acc : Bool × Nat) =>
      (acc.1 && (ns.1 == 1 || ns.2 == acc.2), acc.2 * ns.1)) (true, 1)).1

/-- `layoutCount` and `layoutContiguous` of `map` against the references on lists. -/
def checkWalkTests {r : Rank} {shape : Shape r} {n : Nat} (label : String)
    (map : Layout shape h(n)) : IO Unit := do
  check s!"{label} layoutCount" <|
    (layoutCount r shape).toNat == shape.toList.foldl (· * ·) 1
  check s!"{label} layoutContiguous" <|
    layoutContiguous r shape map.stride
      == refContiguous shape.toList (map.stride.toList.map (·.toScalar))

/-- `ArrayType.layoutGatherImpl` into the number of elements of the shape. -/
unsafe def gatherImpl {r : Rank} {shape : Shape r} {n : Nat} (src : Tensor K (Fin n))
    (map : Layout shape h(n)) : Tensor K (Fin shape.numel) :=
  ArrayType.layoutGatherImpl src map

/-- The run-time gather of `View.extract`, `ArrayType.layoutGatherImpl`, as a safe function
(through `implemented_by`): the logical body reads `src` through `map` at the multi-index of each
flat position, as `View.extract` does. -/
@[implemented_by gatherImpl]
def gather {r : Rank} {shape : Shape r} {n : Nat} (src : Tensor K (Fin n))
    (map : Layout shape h(n)) : Tensor K (Fin shape.numel) :=
  Tensor.ofFn fun k =>
    let idx : FinHTuple shape := fromFin (I := FinHTuple shape) k
    src.get ⟨(map idx.val : HTuple Nat .leaf).toScalar, (NumLean.FinHTupleMap.Lemmas.eval_toScalar_lt_fin map) idx⟩

/-- `gather x map` (the run-time `layoutGatherImpl`) against `refOffsets` read off `x`. -/
def checkGather {r : Rank} {shape : Shape r} {n : Nat} (label : String) (x : Tensor K (Fin n))
    (map : Layout shape h(n)) : IO Unit := do
  let offsets := refOffsets map.offset.toScalar
    (shape.toList.zip (map.stride.toList.map (·.toScalar)))
  check s!"{label} gather" <|
    (gather x map).toVector.toList.map some == offsets.map fun o => x.toVector.toArray[o]?

/-- The six kernels on one shape, against the `Vector` reference: `xmap` is the source, `bmap` a
source with a broadcast axis, `ymap` the (injective) destination, `src`/`dst` disjoint slices of
one storage for `tensorAxpySelf`. -/
@[nospecialize] def runCase {r : Rank} {shape : Shape r} {nx nb ny nd : Nat} (ops : TensorRingOps Ks K) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n)) (xmap : Layout shape h(nx)) (bmap : Layout shape h(nb))
    (ymap : Layout shape h(ny)) (hy : ymap.Injective)
    (src dst : Layout shape h(nd)) (hsrc : src.Injective) (hdst : dst.Injective)
    (hd : Disjoint src.range dst.range) :
    IO Unit := do
  let x : Tensor K (Fin nx) := mk nx 1
  let y : Tensor K (Fin ny) := mk ny 2
  let d : Tensor K (Fin nd) := mk nd 3
  let b : Tensor K (Fin nb) := mk nb 5
  let a : K := (mk 1 4).toVector[0]
  check s!"{label} sum" <|
    ops.tensorSum x xmap == Vector.tensorSum x.toVector xmap
  check s!"{label} sum dst" <|
    ops.tensorSum y ymap == Vector.tensorSum y.toVector ymap
  check s!"{label} sum broadcast" <|
    ops.tensorSum b bmap == Vector.tensorSum b.toVector bmap
  check s!"{label} dot" <|
    ops.tensorDot x xmap y ymap
      == Vector.tensorDot x.toVector xmap y.toVector ymap
  check s!"{label} dot broadcast" <|
    ops.tensorDot b bmap y ymap
      == Vector.tensorDot b.toVector bmap y.toVector ymap
  check s!"{label} axpy" <| vecEq
    (ops.tensorAxpy a x xmap y ymap hy)
    (Vector.tensorAxpy a x.toVector xmap y.toVector ymap hy)
  check s!"{label} axpy broadcast" <| vecEq
    (ops.tensorAxpy a b bmap y ymap hy)
    (Vector.tensorAxpy a b.toVector bmap y.toVector ymap hy)
  check s!"{label} axpySelf" <| vecEq
    (ops.tensorAxpySelf a d src dst hdst hd)
    (Vector.tensorAxpySelf a d.toVector src dst hdst hd)
  check s!"{label} scal" <| vecEq
    (ops.tensorScal a y ymap hy)
    (Vector.tensorScal a y.toVector ymap hy)
  check s!"{label} mul" <| vecEq
    (ops.tensorMul x xmap y ymap hy)
    (Vector.tensorMul x.toVector xmap y.toVector ymap hy)
  check s!"{label} mul broadcast" <| vecEq
    (ops.tensorMul b bmap y ymap hy)
    (Vector.tensorMul b.toVector bmap y.toVector ymap hy)
  check s!"{label} copySlice" <| vecEq
    (ArrayType.copySlice (Ks := Ks) x xmap y ymap hy)
    (Vector.copySlice x.toVector xmap y.toVector ymap hy)
  check s!"{label} copySlice broadcast" <| vecEq
    (ArrayType.copySlice (Ks := Ks) b bmap y ymap hy)
    (Vector.copySlice b.toVector bmap y.toVector ymap hy)
  check s!"{label} copySliceSelf" <| vecEq
    (ArrayType.copySliceSelf (Ks := Ks) d src dst hdst hd)
    (Vector.copySliceSelf d.toVector src dst hdst hd)
  check s!"{label} swapSliceSelf" <| vecEq
    (ArrayType.swapSliceSelf (Ks := Ks) d src dst hsrc hdst hd)
    (Vector.swapSliceSelf d.toVector src dst hsrc hdst hd)
  check s!"{label} scatterAdd" <| vecEq
    (ArrayType.tensorScatterAdd (Ks := Ks) x xmap y ymap)
    (Vector.tensorScatterAdd x.toVector xmap y.toVector ymap)
  check s!"{label} scatterAdd broadcast dst" <| vecEq
    (ArrayType.tensorScatterAdd (Ks := Ks) x xmap b bmap)
    (Vector.tensorScatterAdd x.toVector xmap b.toVector bmap)
  checkGather s!"{label} x" x xmap
  checkGather s!"{label} b broadcast" b bmap
  checkGather s!"{label} y" y ymap
  checkGather s!"{label} src" d src
  checkGather s!"{label} dst" d dst
  checkWalkTests s!"{label} x" xmap
  checkWalkTests s!"{label} b" bmap
  checkWalkTests s!"{label} y" ymap
  checkWalkTests s!"{label} src" src
  checkWalkTests s!"{label} dst" dst

/-- All profiles at one storage. -/
@[nospecialize] def runAll (ops : TensorRingOps Ks K) (label : String) (mk : (n seed : Nat) → Tensor K (Fin n)) : IO Unit := do
  -- `hp()`: one index
  runCase ops s!"{label} hp()" mk (at0 7 3) (at0 7 5) (at0 9 4) (injective_rank0 _)
    (at0 6 1) (at0 6 4) (injective_rank0 _) (injective_rank0 _)
    (disjoint_at0 (by omega) (by omega) (by omega))
  -- `hp(•)`: offset 3 stride 3; broadcast `i ↦ 2`; destination offset 2 stride 2
  runCase ops s!"{label} hp(•)" mk (s1 4 15 3 3) (FinHTupleMap.const h(4) h(15) h(2))
    (s1 4 11 2 2) (injective_s1 _) (s1 4 9 0 2) (s1 4 9 1 2) (injective_s1 _) (injective_s1 _)
    (disjoint_s1 _ _)
  -- `hp(•,•)`: transposed source (strides `(1, 5)`, offset 11), row-broadcast source (strides
  -- `(0, 1)`), destination with strides `(20, 2)` and offset 12
  runCase ops s!"{label} hp(•,•)" mk
    ((FinHTupleMap.colMajorMap h(5, 6)).comp ((s1 3 5 1 1).pair (s1 4 6 2 1)))
    ((FinHTupleMap.rowMajorMap h(1, 6)).comp
      ((FinHTupleMap.const h(3) h(1) h(0)).pair (s1 4 6 1 1)))
    ((FinHTupleMap.rowMajorMap h(7, 10)).comp ((s1 3 7 1 2).pair (s1 4 10 2 2)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)))
    ((FinHTupleMap.rowMajorMap h(7, 5)).comp ((s1 3 7 0 2).pair (s1 4 5 1 1)))
    ((FinHTupleMap.rowMajorMap h(7, 5)).comp ((s1 3 7 1 2).pair (s1 4 5 1 1)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)))
    (FinHTupleMap.Lemmas.disjoint_range_comp_of_injective
      (FinHTupleMap.Lemmas.disjoint_range_pair_left (disjoint_s1 _ _))
      (FinHTupleMap.Lemmas.injective_rowMajorMap _))
  -- `hp(•,•,•)`
  runCase ops s!"{label} hp(•,•,•)" mk
    ((FinHTupleMap.colMajorMap h(3, 4, 5)).comp
      ((s1 2 3 1 1).pair ((s1 3 4 0 1).pair (s1 2 5 1 2))))
    ((FinHTupleMap.rowMajorMap h(3, 1, 5)).comp
      ((s1 2 3 1 1).pair ((FinHTupleMap.const h(3) h(1) h(0)).pair (s1 2 5 1 2))))
    ((FinHTupleMap.rowMajorMap h(5, 4, 3)).comp
      ((s1 2 5 1 2).pair ((s1 3 4 1 1).pair (s1 2 3 0 1))))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _)
        (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _))))
    ((FinHTupleMap.rowMajorMap h(5, 3, 3)).comp
      ((s1 2 5 0 2).pair ((s1 3 3 0 1).pair (s1 2 3 1 1))))
    ((FinHTupleMap.rowMajorMap h(5, 3, 3)).comp
      ((s1 2 5 1 2).pair ((s1 3 3 0 1).pair (s1 2 3 1 1))))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _)
        (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _))))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _)
        (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _))))
    (FinHTupleMap.Lemmas.disjoint_range_comp_of_injective
      (FinHTupleMap.Lemmas.disjoint_range_pair_left (disjoint_s1 _ _))
      (FinHTupleMap.Lemmas.injective_rowMajorMap _))
  -- `hp((•,•),•)`: left-nested
  runCase ops s!"{label} hp((•,•),•)" mk
    ((FinHTupleMap.colMajorMap h((3, 4), 5)).comp
      (((s1 2 3 1 1).pair (s1 3 4 0 1)).pair (s1 2 5 1 2)))
    ((FinHTupleMap.rowMajorMap h((3, 4), 1)).comp
      (((s1 2 3 1 1).pair (s1 3 4 0 1)).pair (FinHTupleMap.const h(2) h(1) h(0))))
    ((FinHTupleMap.rowMajorMap h((5, 4), 3)).comp
      (((s1 2 5 1 2).pair (s1 3 4 1 1)).pair (s1 2 3 0 1)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair
        (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)) (injective_s1 _)))
    ((FinHTupleMap.rowMajorMap h((5, 3), 3)).comp
      (((s1 2 5 0 2).pair (s1 3 3 0 1)).pair (s1 2 3 1 1)))
    ((FinHTupleMap.rowMajorMap h((5, 3), 3)).comp
      (((s1 2 5 1 2).pair (s1 3 3 0 1)).pair (s1 2 3 1 1)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair
        (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)) (injective_s1 _)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair
        (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)) (injective_s1 _)))
    (FinHTupleMap.Lemmas.disjoint_range_comp_of_injective
      (FinHTupleMap.Lemmas.disjoint_range_pair_left
        (FinHTupleMap.Lemmas.disjoint_range_pair_left (disjoint_s1 _ _)))
      (FinHTupleMap.Lemmas.injective_rowMajorMap _))
  -- `hp((),•)`: a unit factor first
  runCase ops s!"{label} hp((),•)" mk
    ((FinHTupleMap.rowMajorMap (h().prod h(15))).comp
      ((FinHTupleMap.id h()).pair (s1 4 15 3 3)))
    ((FinHTupleMap.rowMajorMap (h().prod h(15))).comp
      ((FinHTupleMap.id h()).pair (FinHTupleMap.const h(4) h(15) h(2))))
    ((FinHTupleMap.rowMajorMap (h().prod h(11))).comp ((FinHTupleMap.id h()).pair (s1 4 11 2 2)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_id _) (injective_s1 _)))
    ((FinHTupleMap.rowMajorMap (h().prod h(9))).comp ((FinHTupleMap.id h()).pair (s1 4 9 0 2)))
    ((FinHTupleMap.rowMajorMap (h().prod h(9))).comp ((FinHTupleMap.id h()).pair (s1 4 9 1 2)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_id _) (injective_s1 _)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (FinHTupleMap.Lemmas.injective_id _) (injective_s1 _)))
    (FinHTupleMap.Lemmas.disjoint_range_comp_of_injective
      (FinHTupleMap.Lemmas.disjoint_range_pair_right (disjoint_s1 _ _))
      (FinHTupleMap.Lemmas.injective_rowMajorMap _))
  -- `hp(•,())`: a unit factor last (the last leaf is not the last group)
  runCase ops s!"{label} hp(•,())" mk
    ((FinHTupleMap.rowMajorMap (h(15).prod h())).comp
      ((s1 4 15 3 3).pair (FinHTupleMap.id h())))
    ((FinHTupleMap.rowMajorMap (h(15).prod h())).comp
      ((FinHTupleMap.const h(4) h(15) h(2)).pair (FinHTupleMap.id h())))
    ((FinHTupleMap.rowMajorMap (h(11).prod h())).comp ((s1 4 11 2 2).pair (FinHTupleMap.id h())))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (FinHTupleMap.Lemmas.injective_id _)))
    ((FinHTupleMap.rowMajorMap (h(9).prod h())).comp ((s1 4 9 0 2).pair (FinHTupleMap.id h())))
    ((FinHTupleMap.rowMajorMap (h(9).prod h())).comp ((s1 4 9 1 2).pair (FinHTupleMap.id h())))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (FinHTupleMap.Lemmas.injective_id _)))
    (FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _)
      (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (FinHTupleMap.Lemmas.injective_id _)))
    (FinHTupleMap.Lemmas.disjoint_range_comp_of_injective
      (FinHTupleMap.Lemmas.disjoint_range_pair_left (disjoint_s1 _ _))
      (FinHTupleMap.Lemmas.injective_rowMajorMap _))

/-! ### Contiguous layouts (`copySlice` is one `copyRange`) -/

/-- A row-major block of `shape` at offset `off` of `M` elements. -/
def blockMap {p : Rank} (shape : Shape p) (off M : Nat) (h : off + shape.numel ≤ M) :
    Layout shape h(M) :=
  (FinHTupleMap.contiguous1D off h).comp (FinHTupleMap.rowMajorMap shape)

theorem injective_blockMap {p : Rank} (shape : Shape p) (off M : Nat) (h : off + shape.numel ≤ M) :
    (blockMap shape off M h).Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_contiguous1D off h)
    (FinHTupleMap.Lemmas.injective_rowMajorMap shape)

/-- `copySlice` between a contiguous source and a contiguous destination (and the transposed
source, which is not contiguous), against `Vector.copySlice`; `layoutContiguous` must say yes
for the blocks. -/
def runContiguous {p : Rank} (label : String) (mk : (n seed : Nat) → Tensor K (Fin n))
    (shape : Shape p) (offS offD : Nat) (M : Nat) (hs : offS + shape.numel ≤ M)
    (hd : offD + shape.numel ≤ M) : IO Unit := do
  let x : Tensor K (Fin M) := mk M 1
  let y : Tensor K (Fin M) := mk M 2
  let smap := blockMap shape offS M hs
  let dmap := blockMap shape offD M hd
  let tmap := (FinHTupleMap.contiguous1D offS hs).comp (FinHTupleMap.colMajorMap shape)
  check s!"{label} blocks are contiguous" <|
    layoutContiguous p shape smap.stride && layoutContiguous p shape dmap.stride
  check s!"{label} copySlice contiguous" <| vecEq
    (ArrayType.copySlice (Ks := Ks) x smap y dmap (injective_blockMap shape offD M hd))
    (Vector.copySlice x.toVector smap y.toVector dmap (injective_blockMap shape offD M hd))
  check s!"{label} copySlice transposed source" <| vecEq
    (ArrayType.copySlice (Ks := Ks) x tmap y dmap (injective_blockMap shape offD M hd))
    (Vector.copySlice x.toVector tmap y.toVector dmap (injective_blockMap shape offD M hd))
  checkGather s!"{label} contiguous" x smap
  checkGather s!"{label} transposed" x tmap
  checkWalkTests s!"{label} src" smap
  checkWalkTests s!"{label} transposed" tmap

def runContiguousAll (label : String) (mk : (n seed : Nat) → Tensor K (Fin n)) : IO Unit := do
  runContiguous (Ks := Ks) s!"{label} hp(•)" mk h(7) 3 11 20 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp(•,•)" mk h(3, 4) 5 2 30 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp(•,•,•)" mk h(2, 3, 4) 1 24 50 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp((•,•),•)" mk h((2, 3), 4) 0 6 40 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp(•,1,•)" mk h(3, 1, 4) 2 9 30 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp((),•)" mk (h().prod h(5)) 1 6 12 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp(•,())" mk (h(5).prod h()) 1 6 12 (by decide) (by decide)
  runContiguous (Ks := Ks) s!"{label} hp()" mk h() 3 5 8 (by decide) (by decide)

/-! ### Gathers of the shape of `View.extract`

At a scalar element, `View.extract` gathers the shape `jshape.prod h(1)`: the last leaf has extent
`1`, and `layoutGatherImpl` walks `jshape` alone. These cases have such a last leaf (strided,
transposed, with a broadcast axis, after a unit factor), the same shape nested to the right (where
the last leaf is not dropped), and empty shapes. -/

def runGatherAll (label : String) (mk : (n seed : Nat) → Tensor K (Fin n)) : IO Unit := do
  -- `hp(•,1)`: rows 3, 5, 7, 9 of a `12 × 5` grid at column 2
  checkGather s!"{label} hp(•,1)" (mk _ 7)
    ((FinHTupleMap.rowMajorMap h(12, 5)).comp ((s1 4 12 3 2).pair (s1 1 5 2 1)))
  -- `hp((•,•),1)`, column-major (transposed) source
  checkGather s!"{label} hp((•,•),1) transposed" (mk _ 8)
    ((FinHTupleMap.colMajorMap h((4, 5), 3)).comp
      (((s1 3 4 1 1).pair (s1 2 5 1 2)).pair (s1 1 3 2 1)))
  -- `hp((•,•),1)` with a stride-0 (broadcast) axis
  checkGather s!"{label} hp((•,•),1) broadcast" (mk _ 9)
    ((FinHTupleMap.rowMajorMap h((3, 1), 20)).comp
      (((s1 2 3 1 1).pair (FinHTupleMap.const h(4) h(1) h(0))).pair (s1 1 20 7 1)))
  -- `hp(•,(•,1))`: nested to the right, the last leaf of extent 1 is walked
  checkGather s!"{label} hp(•,(•,1)) broadcast" (mk _ 10)
    ((FinHTupleMap.rowMajorMap h(3, 1, 20)).comp
      ((s1 2 3 1 1).pair ((FinHTupleMap.const h(4) h(1) h(0)).pair (s1 1 20 7 1))))
  -- `hp((),1)` and `hp(1)`: one element
  checkGather s!"{label} hp((),1)" (mk _ 11)
    ((FinHTupleMap.rowMajorMap (h().prod h(60))).comp ((FinHTupleMap.id h()).pair (s1 1 60 17 1)))
  checkGather s!"{label} hp(1)" (mk _ 12) (s1 1 60 9 1)
  -- empty shapes
  checkGather s!"{label} hp(0,1)" (mk _ 13)
    ((FinHTupleMap.rowMajorMap h(12, 5)).comp ((s1 0 12 3 2).pair (s1 1 5 2 1)))
  checkGather s!"{label} hp(3,0)" (mk _ 14)
    ((FinHTupleMap.rowMajorMap h(12, 5)).comp ((s1 3 12 3 2).pair (s1 0 5 2 1)))

/-! ### Empty axes, four axes, updates in place -/

/-- A tensor of its own. An action and not a value: two equal values are one storage. -/
@[noinline, nospecialize] def fresh {n : Nat} (x : Unit → Tensor K (Fin n)) : BaseIO (Tensor K (Fin n)) :=
  return x ()

/-- The address of the storage. An action and not a value: a value that is read after an update keeps the old storage alive. -/
@[noinline, nospecialize] unsafe def address {n : Nat} (x : Tensor K (Fin n)) : BaseIO USize :=
  return ptrAddrUnsafe x.data

/-- `f` on a destination that nobody else holds: the entries of `reference`, in the memory of the destination. -/
@[nospecialize] unsafe def checkUpdate {m : Nat} (label : String) (dst : Unit → Tensor K (Fin m))
    (f : Tensor K (Fin m) → Tensor K (Fin m)) (reference : _root_.Vector K m → _root_.Vector K m) : IO Unit := do
  let d ← fresh dst
  let before ← address d
  let out := f d
  let after ← address out
  -- an empty storage may be a shared constant
  check s!"{label} stays in place" <| m == 0 || before == after
  check label <| vecEq out (reference (dst ()).toVector)

/-- The six vector methods on `shape`: a row-major source, a column-major destination, and for `tensorAxpySelf` the two halves of
one storage. Every update of a destination that nobody else holds stays in its memory. -/
@[nospecialize] unsafe def runShape {r : Rank} (ops : TensorRingOps Ks K) (label : String) (mk : (n seed : Nat) → Tensor K (Fin n))
    (shape : Shape r) : IO Unit := do
  let xmap := FinHTupleMap.rowMajorMap shape
  let ymap := FinHTupleMap.colMajorMap shape
  let hx : xmap.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  let hy : ymap.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  let x : Tensor K (Fin shape.numel) := mk _ 41
  let a : K := (mk 1 42).toVector[0]
  let n := shape.numel
  let y := fun (_ : Unit) => (mk n 43 : Tensor K (Fin n))
  check s!"{label} sum" <| ops.tensorSum (y ()) ymap == Vector.tensorSum (y ()).toVector ymap
  check s!"{label} dot" <| ops.tensorDot x xmap (y ()) ymap == Vector.tensorDot x.toVector xmap (y ()).toVector ymap
  checkUpdate s!"{label} axpy" y (fun y => ops.tensorAxpy a x xmap y ymap hy) (fun y => Vector.tensorAxpy a x.toVector xmap y ymap hy)
  checkUpdate s!"{label} scal" y (fun y => ops.tensorScal a y ymap hy) (fun y => Vector.tensorScal a y ymap hy)
  checkUpdate s!"{label} mul" y (fun y => ops.tensorMul x xmap y ymap hy) (fun y => Vector.tensorMul x.toVector xmap y ymap hy)
  checkUpdate s!"{label} axpySelf" (fun _ => mk (2 * n) 44)
    (fun d => ops.tensorAxpySelf a d (halfLo xmap) (halfHi xmap) (halfHi_injective hx) (half_disjoint xmap))
    (fun d => Vector.tensorAxpySelf a d (halfLo xmap) (halfHi xmap) (halfHi_injective hx) (half_disjoint xmap))

theorem halfLo_injective {r : Rank} {shape : Shape r} {N : Nat} {L : Layout shape h(N)} (hL : L.Injective) :
    (halfLo L).Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_contiguous1D 0 (by omega)) hL

/-- The two halves do not meet, whatever the layouts inside them. -/
theorem halves_disjoint' {r : Rank} {shape : Shape r} {N : Nat} (L M : Layout shape h(N)) :
    Disjoint (halfLo L).range (halfHi M).range := by
  rw [Set.disjoint_left]
  rintro _ ⟨i, rfl⟩ ⟨j, hj⟩
  refine Set.disjoint_left.1 (halves_disjoint N) ⟨L.evalFin i, rfl⟩ ⟨M.evalFin j, ?_⟩
  simpa [halfLo, halfHi, FinHTupleMap.evalFin] using hj

/-- The copy and the swap inside one storage, from the layout `L` of the first half to the layout `M` of the second. -/
@[nospecialize] unsafe def runSelfCopies {r : Rank} {shape : Shape r} {N : Nat} (ops : TensorType Ks) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n)) (L M : Layout shape h(N)) (hL : L.Injective) (hM : M.Injective) : IO Unit := do
  checkUpdate s!"{label} copySliceSelf" (fun _ => mk (2 * N) 67)
    (fun d => ops.copySliceSelf d (halfLo L) (halfHi M) (halfHi_injective hM) (halves_disjoint' L M))
    (fun d => Vector.copySliceSelf d (halfLo L) (halfHi M) (halfHi_injective hM) (halves_disjoint' L M))
  checkUpdate s!"{label} swapSliceSelf" (fun _ => mk (2 * N) 68)
    (fun d => ops.swapSliceSelf d (halfLo L) (halfHi M) (halfLo_injective hL) (halfHi_injective hM) (halves_disjoint' L M))
    (fun d => Vector.swapSliceSelf d (halfLo L) (halfHi M) (halfLo_injective hL) (halfHi_injective hM) (halves_disjoint' L M))

/-- `runSelfCopies` on `shape` between halves that are not row-major: columns to columns, rows to columns, every second entry. -/
@[nospecialize] unsafe def runSelfLayouts {r : Rank} (ops : TensorType Ks) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n)) (shape : Shape r) : IO Unit := do
  let row := FinHTupleMap.rowMajorMap shape
  let col := FinHTupleMap.colMajorMap shape
  let hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  let hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  let second : Layout h(shape.numel) h(2 * shape.numel) := FinHTupleMap.strided1D 0 2 (by omega)
  let hsecond : second.Injective := FinHTupleMap.Lemmas.injective_strided1D 0 2 (by omega)
  runSelfCopies ops s!"{label} columns" mk col col hcol hcol
  runSelfCopies ops s!"{label} rows to columns" mk row col hrow hcol
  runSelfCopies ops s!"{label} every second entry" mk (second.comp row) (second.comp col)
    (FinHTupleMap.Lemmas.injective_comp _ _ hsecond hrow) (FinHTupleMap.Lemmas.injective_comp _ _ hsecond hcol)

/-- The copies and the scatter-add on `shape`: a row-major source, a column-major destination, for the copies inside one storage its
two halves, and for the scatter-add also a destination of one entry, which gets every entry in turn. -/
@[nospecialize] unsafe def runCopies {r : Rank} (ops : TensorType Ks) (scatter : TensorScatterAddOps Ks K) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n)) (shape : Shape r) : IO Unit := do
  let xmap := FinHTupleMap.rowMajorMap shape
  let ymap := FinHTupleMap.colMajorMap shape
  let hx : xmap.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  let hy : ymap.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  let n := shape.numel
  let x : Tensor K (Fin n) := mk _ 61
  checkUpdate s!"{label} copySlice" (fun _ => mk n 62)
    (fun y => ops.copySlice x xmap y ymap hy) (fun y => Vector.copySlice x.toVector xmap y ymap hy)
  checkUpdate s!"{label} copySliceSelf" (fun _ => mk (2 * n) 63)
    (fun d => ops.copySliceSelf d (halfLo xmap) (halfHi xmap) (halfHi_injective hx) (half_disjoint xmap))
    (fun d => Vector.copySliceSelf d (halfLo xmap) (halfHi xmap) (halfHi_injective hx) (half_disjoint xmap))
  checkUpdate s!"{label} swapSliceSelf" (fun _ => mk (2 * n) 64)
    (fun d => ops.swapSliceSelf d (halfLo xmap) (halfHi xmap) (halfLo_injective hx) (halfHi_injective hx) (half_disjoint xmap))
    (fun d => Vector.swapSliceSelf d (halfLo xmap) (halfHi xmap) (halfLo_injective hx) (halfHi_injective hx) (half_disjoint xmap))
  checkUpdate s!"{label} scatterAdd" (fun _ => mk n 65)
    (fun y => scatter.tensorScatterAdd x xmap y ymap) (fun y => Vector.tensorScatterAdd x.toVector xmap y ymap)
  let one : Layout shape h(1) := FinHTupleMap.const shape h(1) h(0)
  checkUpdate s!"{label} scatterAdd into one entry" (fun _ => mk 1 66)
    (fun y => scatter.tensorScatterAdd x xmap y one) (fun y => Vector.tensorScatterAdd x.toVector xmap y one)

/-- `runCopies` on one to four axes, with empty ones. -/
@[nospecialize] unsafe def runCopiesAll (ops : TensorType Ks) (scatter : TensorScatterAddOps Ks K) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n)) : IO Unit := do
  runCopies ops scatter s!"{label} h()" mk h()
  runCopies ops scatter s!"{label} h(5)" mk h(5)
  runCopies ops scatter s!"{label} h(0)" mk h(0)
  runCopies ops scatter s!"{label} h(3,4)" mk h(3, 4)
  runCopies ops scatter s!"{label} h(3,0)" mk h(3, 0)
  runCopies ops scatter s!"{label} h(2,3,4)" mk h(2, 3, 4)
  runCopies ops scatter s!"{label} h(2,0,4)" mk h(2, 0, 4)
  runCopies ops scatter s!"{label} h((2,3),(2,3))" mk h((2, 3), (2, 3))
  runSelfLayouts ops s!"{label} h(5)" mk h(5)
  runSelfLayouts ops s!"{label} h(3,4)" mk h(3, 4)
  runSelfLayouts ops s!"{label} h(3,0)" mk h(3, 0)
  runSelfLayouts ops s!"{label} h(2,3,4)" mk h(2, 3, 4)

/-- `gemv`, `ger` and `gemm` on a destination that nobody else holds, for one pair of shapes. -/
@[nospecialize] unsafe def runMatrixInPlace {pr pc : Rank} (ops : TensorRingOps Ks K) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n)) (rows : Shape pr) (cols : Shape pc) : IO Unit := do
  let a : K := (mk 1 51).toVector[0]
  let A : Tensor K (Fin (rows.prod cols).numel) := mk _ 52
  let B : Tensor K (Fin (cols.prod rows).numel) := mk _ 58
  let x : Tensor K (Fin cols.numel) := mk _ 53
  let u : Tensor K (Fin rows.numel) := mk _ 54
  let inPlace {m : Nat} (name : String) (dst : Tensor K (Fin m)) (f : Tensor K (Fin m) → Tensor K (Fin m)) : IO Unit := do
    let before ← address dst
    let out := f dst
    check s!"{label} {name} stays in place" <| before == (← address out)
  let hr := fun {q : Rank} (s : Shape q) => FinHTupleMap.Lemmas.injective_rowMajorMap s
  for beta in [some a, none] do
    inPlace "gemv" (mk rows.numel 55) fun y =>
      ops.tensorGemv false a beta A (FinHTupleMap.rowMajorMap _) x (FinHTupleMap.rowMajorMap _)
        y (FinHTupleMap.rowMajorMap _) (hr _)
    inPlace "gemm" (mk (h().prod (rows.prod rows)).numel 56) fun C =>
      ops.tensorGemm false false a beta A (FinHTupleMap.rowMajorMap (rows.prod cols)).unitBatch
        B (FinHTupleMap.rowMajorMap (cols.prod rows)).unitBatch C (FinHTupleMap.rowMajorMap _) (hr _)
  inPlace "ger" (mk (rows.prod cols).numel 57) fun B =>
    ops.tensorGer a u (FinHTupleMap.rowMajorMap _) x (FinHTupleMap.rowMajorMap _) B (FinHTupleMap.rowMajorMap _) (hr _)

/-! ### `layoutContiguous` on raw shapes and strides

Extents of `1` with any stride, strides that are and are not the row-major ones, empty extents,
nested products and unit factors; the expected answer is given and compared with the list
reference too. -/

def checkRaw {p : Rank} (name : String) (shape : Shape p) (strides : HTuple (HTuple Nat .leaf) p)
    (expected : Bool) : IO Unit := do
  check s!"layoutContiguous {name}" <| layoutContiguous p shape strides == expected
  check s!"layoutContiguous {name} reference" <|
    refContiguous shape.toList (strides.toList.map (·.toScalar)) == expected
  check s!"layoutCount {name}" <| (layoutCount p shape).toNat == shape.toList.foldl (· * ·) 1

def runRaw : IO Unit := do
  checkRaw "()" h() h() true
  checkRaw "(5) stride 1" h(5) h(h(1)) true
  checkRaw "(5) stride 2" h(5) h(h(2)) false
  checkRaw "(1) stride 7" h(1) h(h(7)) true
  checkRaw "(3,4) row-major" h(3, 4) h(h(4), h(1)) true
  checkRaw "(3,4) column-major" h(3, 4) h(h(1), h(3)) false
  checkRaw "(3,4) wide rows" h(3, 4) h(h(5), h(1)) false
  checkRaw "(3,1,4) stride of the 1 is arbitrary" h(3, 1, 4) h(h(4), h(99), h(1)) true
  checkRaw "(3,1,4) stride of the 1 is the row-major one" h(3, 1, 4) h(h(4), h(4), h(1)) true
  checkRaw "(1,4) outer stride arbitrary" h(1, 4) h(h(0), h(1)) true
  checkRaw "(4,1) inner stride arbitrary" h(4, 1) h(h(1), h(13)) true
  checkRaw "(4,1) outer wrong" h(4, 1) h(h(2), h(1)) false
  checkRaw "(1,1) any strides" h(1, 1) h(h(5), h(9)) true
  checkRaw "(2,3,4) row-major" h(2, 3, 4) h(h(12), h(4), h(1)) true
  checkRaw "(2,3,4) middle wrong" h(2, 3, 4) h(h(12), h(3), h(1)) false
  checkRaw "(2,3,4) outer wrong" h(2, 3, 4) h(h(11), h(4), h(1)) false
  checkRaw "((2,3),4) row-major" h((2, 3), 4) h(h(h(12), h(4)), h(1)) true
  checkRaw "((2,3),4) wrong" h((2, 3), 4) h(h(h(12), h(5)), h(1)) false
  checkRaw "(2,(3,4)) row-major" h(2, (3, 4)) h(h(12), h(h(4), h(1))) true
  checkRaw "((),5)" (h().prod h(5)) (h().prod h(h(1))) true
  checkRaw "((),5) stride 2" (h().prod h(5)) (h().prod h(h(2))) false
  checkRaw "(5,())" (h(5).prod h()) (h(h(1)).prod h()) true
  checkRaw "(0) empty" h(0) h(h(1)) true
  checkRaw "(3,0,4)" h(3, 0, 4) h(h(0), h(4), h(1)) true
  checkRaw "(3,0,4) wrong" h(3, 0, 4) h(h(1), h(4), h(1)) false

/-! ### Matrix kernels

An index group `s` (rows, columns or `k`) is embedded into a larger grid `g` by an injective
`e : Layout s g` with nonzero offsets and strides ≠ 1; a matrix layout is the row-major or the
column-major (transposed) linearization of the product grid composed with the pair of
embeddings, a vector layout the linearization of the grid composed with the embedding. -/

/-- `gemv` (row-major and transposed `A`, row-major and column-major `x`) and `ger` on the row
group `er` and the column group `ec`. -/
@[nospecialize] def runMatVec {pr pc qr qc : Rank} {rows : Shape pr} {cols : Shape pc} {gr : Shape qr}
    {gc : Shape qc} (ops : TensorRingOps Ks K) (label : String) (mk : (n seed : Nat) → Tensor K (Fin n))
    (er : Layout rows gr) (her : er.Injective) (ec : Layout cols gc) (hec : ec.Injective) :
    IO Unit := do
  let amap := (FinHTupleMap.rowMajorMap (gr.prod gc)).comp (er.pair ec)
  let hamap : amap.Injective := FinHTupleMap.Lemmas.injective_comp _ _
    (FinHTupleMap.Lemmas.injective_rowMajorMap _) (FinHTupleMap.Lemmas.injective_of_pair her hec)
  let atmap := (FinHTupleMap.colMajorMap (gr.prod gc)).comp (er.pair ec)
  let xmap := (FinHTupleMap.rowMajorMap gc).comp ec
  let xtmap := (FinHTupleMap.colMajorMap gc).comp ec
  let ymap := (FinHTupleMap.rowMajorMap gr).comp er
  let hymap : ymap.Injective :=
    FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap _) her
  let A := mk (gr.prod gc).numel 11
  let x := mk gc.numel 12
  let y := mk gr.numel 13
  let a : K := (mk 1 14).toVector[0]
  let b : K := (mk 1 15).toVector[0]
  let rmap := FinHTupleMap.rowMajorMap rows
  for conj in [false, true] do
    for (form, beta) in [("", some b), (" beta = none", none)] do
      check s!"{label} gemv{form} conj {conj}" <| vecEq
        (ops.tensorGemv conj a beta A amap x xmap y ymap hymap)
        (Vector.tensorGemv conj a beta A.toVector amap x.toVector xmap y.toVector ymap hymap)
      check s!"{label} gemv{form} transposed conj {conj}" <| vecEq
        (ops.tensorGemv conj a beta A atmap x xtmap y ymap hymap)
        (Vector.tensorGemv conj a beta A.toVector atmap x.toVector xtmap y.toVector ymap hymap)
    -- the fresh product is `gemv` into a row-major destination that is not read
    check s!"{label} gemvNew conj {conj}" <| vecEq
      (ops.tensorGemvNew conj a A atmap x xtmap)
      (Vector.tensorGemv conj a none A.toVector atmap x.toVector xtmap (mk rows.numel 16).toVector rmap
        (FinHTupleMap.Lemmas.injective_rowMajorMap _))
  -- `ger`: `x` along the rows, `y` along the columns
  check s!"{label} ger" <| vecEq
    (ops.tensorGer a y ymap x xmap A amap hamap)
    (Vector.tensorGer a y.toVector ymap x.toVector xmap A.toVector amap hamap)
  check s!"{label} ger transposed sources" <| vecEq
    (ops.tensorGer a y ymap x xtmap A amap hamap)
    (Vector.tensorGer a y.toVector ymap x.toVector xtmap A.toVector amap hamap)

/-- `gemm` on the groups `ei` (rows), `ej` (columns) and `ek` (the sum), with a transposed `A`
and a row-major `B`, then a row-major `A` and a transposed `B`. -/
@[nospecialize] def runMatMul {pi pj pk qi qj qk : Rank} {is : Shape pi} {js : Shape pj} {ks : Shape pk}
    {gi : Shape qi} {gj : Shape qj} {gk : Shape qk} (ops : TensorRingOps Ks K) (label : String)
    (mk : (n seed : Nat) → Tensor K (Fin n))
    (ei : Layout is gi) (hei : ei.Injective) (ej : Layout js gj) (hej : ej.Injective)
    (ek : Layout ks gk) : IO Unit := do
  let amap := ((FinHTupleMap.rowMajorMap (gi.prod gk)).comp (ei.pair ek)).unitBatch
  let atmap := ((FinHTupleMap.colMajorMap (gi.prod gk)).comp (ei.pair ek)).unitBatch
  let bmap := ((FinHTupleMap.rowMajorMap (gk.prod gj)).comp (ek.pair ej)).unitBatch
  let btmap := ((FinHTupleMap.colMajorMap (gk.prod gj)).comp (ek.pair ej)).unitBatch
  let cmap := ((FinHTupleMap.rowMajorMap (gi.prod gj)).comp (ei.pair ej)).unitBatch
  let hcmap : cmap.Injective := FinHTupleMap.Lemmas.injective_unitBatch (FinHTupleMap.Lemmas.injective_comp _ _
    (FinHTupleMap.Lemmas.injective_rowMajorMap _) (FinHTupleMap.Lemmas.injective_of_pair hei hej))
  let A := mk (gi.prod gk).numel 21
  let B := mk (gk.prod gj).numel 22
  let C := mk (gi.prod gj).numel 23
  let a : K := (mk 1 24).toVector[0]
  let b : K := (mk 1 25).toVector[0]
  let rmap := FinHTupleMap.rowMajorMap (h().prod (is.prod js))
  for (conjA, conjB) in [(false, false), (true, false), (false, true), (true, true)] do
    for (form, beta) in [("", some b), (" beta = none", none)] do
      check s!"{label} gemm{form} transposed A conj {conjA} {conjB}" <| vecEq
        (ops.tensorGemm conjA conjB a beta A atmap B bmap C cmap hcmap)
        (Vector.tensorGemm conjA conjB a beta A.toVector atmap B.toVector bmap C.toVector cmap hcmap)
      check s!"{label} gemm{form} transposed B conj {conjA} {conjB}" <| vecEq
        (ops.tensorGemm conjA conjB a beta A amap B btmap C cmap hcmap)
        (Vector.tensorGemm conjA conjB a beta A.toVector amap B.toVector btmap C.toVector cmap hcmap)
    check s!"{label} gemmNew conj {conjA} {conjB}" <| vecEq
      (ops.tensorGemmNew conjA conjB a A atmap B bmap)
      (Vector.tensorGemm conjA conjB a none A.toVector atmap B.toVector bmap (mk _ 26).toVector rmap
        (FinHTupleMap.Lemmas.injective_rowMajorMap _))

/-- Batched `gemm`: the batch group `eb` is embedded with its own offset and stride in all three
layouts (row-major linearization of the batch grid in front of the matrix). -/
@[nospecialize] def runBatchMatMul {pb pi pj pk qb qi qj qk : Rank} {bs : Shape pb} {is : Shape pi}
    {js : Shape pj} {ks : Shape pk} {gb : Shape qb} {gi : Shape qi} {gj : Shape qj}
    {gk : Shape qk} (ops : TensorRingOps Ks K) (label : String) (mk : (n seed : Nat) → Tensor K (Fin n))
    (eb : Layout bs gb) (heb : eb.Injective) (ei : Layout is gi) (hei : ei.Injective)
    (ej : Layout js gj) (hej : ej.Injective) (ek : Layout ks gk) : IO Unit := do
  let amap := (FinHTupleMap.rowMajorMap (gb.prod (gi.prod gk))).comp (eb.pair (ei.pair ek))
  let bmap := (FinHTupleMap.rowMajorMap (gb.prod (gk.prod gj))).comp (eb.pair (ek.pair ej))
  let cmap := (FinHTupleMap.rowMajorMap (gb.prod (gi.prod gj))).comp (eb.pair (ei.pair ej))
  let hcmap : cmap.Injective := FinHTupleMap.Lemmas.injective_comp _ _
    (FinHTupleMap.Lemmas.injective_rowMajorMap _)
    (FinHTupleMap.Lemmas.injective_of_pair heb (FinHTupleMap.Lemmas.injective_of_pair hei hej))
  let A := mk (gb.prod (gi.prod gk)).numel 31
  let B := mk (gb.prod (gk.prod gj)).numel 32
  let C := mk (gb.prod (gi.prod gj)).numel 33
  let a : K := (mk 1 34).toVector[0]
  let b : K := (mk 1 35).toVector[0]
  let rmap := FinHTupleMap.rowMajorMap (bs.prod (is.prod js))
  for (conjA, conjB) in [(false, false), (true, false), (false, true), (true, true)] do
    for (form, beta) in [("", some b), (" beta = none", none)] do
      check s!"{label} batched gemm{form} conj {conjA} {conjB}" <| vecEq
        (ops.tensorGemm conjA conjB a beta A amap B bmap C cmap hcmap)
        (Vector.tensorGemm conjA conjB a beta A.toVector amap B.toVector bmap C.toVector cmap hcmap)
    check s!"{label} batched gemmNew conj {conjA} {conjB}" <| vecEq
      (ops.tensorGemmNew conjA conjB a A amap B bmap)
      (Vector.tensorGemm conjA conjB a none A.toVector amap B.toVector bmap (mk _ 36).toVector rmap
        (FinHTupleMap.Lemmas.injective_rowMajorMap _))

/-- Rank 0: the one index of `h()`. -/
abbrev g0 : Layout h() h() := FinHTupleMap.id h()
/-- Rank 1: `h(3)` at offset 1, stride 2 in `h(7)`. -/
abbrev g1 : Layout h(3) h(7) := s1 3 7 1 2
/-- Rank 1: `h(4)` at offset 2, stride 2 in `h(10)`. -/
abbrev g1' : Layout h(4) h(10) := s1 4 10 2 2
/-- Rank 2: `h(2, 3)` at `(1, 0)`, strides `(2, 1)` in `h(5, 4)`. -/
abbrev g2 : Layout h(2, 3) h(5, 4) := (s1 2 5 1 2).pair (s1 3 4 0 1)
/-- Rank 2: `h(2, 2)` at `(1, 1)`, strides `(1, 2)` in `h(4, 6)`. -/
abbrev g2' : Layout h(2, 2) h(4, 6) := (s1 2 4 1 1).pair (s1 2 6 1 2)
/-- Rank 3: `h(2, 2, 2)` at `(1, 1, 0)`, strides `(1, 2, 2)` in `h(4, 6, 5)`. -/
abbrev g3 : Layout h(2, 2, 2) h(4, 6, 5) := (s1 2 4 1 1).pair ((s1 2 6 1 2).pair (s1 2 5 0 2))

theorem injective_g0 : g0.Injective := FinHTupleMap.Lemmas.injective_id _
theorem injective_g1 : g1.Injective := injective_s1 _
theorem injective_g1' : g1'.Injective := injective_s1 _
theorem injective_g2 : g2.Injective :=
  FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)
theorem injective_g2' : g2'.Injective :=
  FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)
theorem injective_g3 : g3.Injective :=
  FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _)
    (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _))

/-- `gemv`, `ger` and `gemm` with groups of rank 0, 1 and 2 in every position, and batches of up to three axes. -/
@[nospecialize] def runMatrix (ops : TensorRingOps Ks K) (label : String) (mk : (n seed : Nat) → Tensor K (Fin n)) : IO Unit := do
  runMatVec ops s!"{label} rows h(2,3) cols h(4)" mk g2 injective_g2 g1' injective_g1'
  runMatVec ops s!"{label} rows h(3) cols h(2,2)" mk g1 injective_g1 g2' injective_g2'
  runMatVec ops s!"{label} rows h(2,3) cols h(2,2)" mk g2 injective_g2 g2' injective_g2'
  runMatVec ops s!"{label} rows h(3) cols h(4)" mk g1 injective_g1 g1' injective_g1'
  runMatVec ops s!"{label} rows h(0) cols h(4)" mk (s1 0 7 1 2) (injective_s1 _) g1' injective_g1'
  runMatVec ops s!"{label} rows h(3) cols h(0)" mk g1 injective_g1 (s1 0 7 1 2) (injective_s1 _)
  runMatVec ops s!"{label} rows h(2,0) cols h(2,2)" mk ((s1 2 5 1 2).pair (s1 0 4 0 1))
    (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _)) g2' injective_g2'
  runMatVec ops s!"{label} rows h(2,3) cols h(0,2)" mk g2 injective_g2 ((s1 0 4 1 1).pair (s1 2 6 1 2))
    (FinHTupleMap.Lemmas.injective_of_pair (injective_s1 _) (injective_s1 _))
  runMatVec ops s!"{label} rows h() cols h(4)" mk g0 injective_g0 g1' injective_g1'
  runMatVec ops s!"{label} rows h(3) cols h()" mk g1 injective_g1 g0 injective_g0
  runMatVec ops s!"{label} rows h() cols h()" mk g0 injective_g0 g0 injective_g0
  runMatMul ops s!"{label} i h(2,3) j h(4) k h(2,2)" mk g2 injective_g2 g1' injective_g1' g2'
  runMatMul ops s!"{label} i h(3) j h(2,2) k h(4)" mk g1 injective_g1 g2' injective_g2' g1'
  runMatMul ops s!"{label} i h(3) j h(4) k h(2)" mk g1 injective_g1 g1' injective_g1' (s1 2 5 1 2)
  runMatMul ops s!"{label} i h(3) j h(4) k h(0)" mk g1 injective_g1 g1' injective_g1' (s1 0 5 1 2)
  runMatMul ops s!"{label} i h(0) j h(2,2) k h(2,3)" mk (s1 0 7 1 2) (injective_s1 _) g2' injective_g2' g2
  runMatMul ops s!"{label} i h(3) j h(4) k h()" mk g1 injective_g1 g1' injective_g1' g0
  runMatMul ops s!"{label} i h() j h(3) k h(2,3)" mk g0 injective_g0 g1 injective_g1 g2
  runMatMul ops s!"{label} i h(4) j h() k h(3)" mk g1' injective_g1' g0 injective_g0 g1
  runBatchMatMul ops s!"{label} batch h(3) i h(4) j h(3) k h(2)" mk g1 injective_g1 g1' injective_g1' g1 injective_g1
    (s1 2 5 1 2)
  runBatchMatMul ops s!"{label} batch h(0) i h(4) j h(3) k h(2)" mk (s1 0 7 1 2) (injective_s1 _) g1' injective_g1'
    g1 injective_g1 (s1 2 5 1 2)
  runBatchMatMul ops s!"{label} batch h(3) i h(2,3) j h(4) k h(2,2)" mk g1 injective_g1
    g2 injective_g2 g1' injective_g1' g2'
  runBatchMatMul ops s!"{label} batch h(2,2) i h(3) j h() k h(4)" mk g2' injective_g2'
    g1 injective_g1 g0 injective_g0 g1'
  runBatchMatMul ops s!"{label} batch h(2,2,2) i h(3) j h(3) k h(4)" mk g3 injective_g3 g1 injective_g1 g1 injective_g1 g1'
  runBatchMatMul ops s!"{label} batch h(2,2,2) i h(2,3) j h(3) k h(4)" mk g3 injective_g3 g2 injective_g2 g1 injective_g1 g1'
  runBatchMatMul ops s!"{label} batch h(4) i h() j h(3) k h()" mk g1' injective_g1'
    g0 injective_g0 g1 injective_g1 g0

end Generic

def mkFloat32 (n seed : Nat) : Tensor Float32 (Fin n) :=
  Tensor.ofFn fun i => (rand seed i.val).toFloat32

def mkComplex32 (n seed : Nat) : Tensor Complex32 (Fin n) :=
  Tensor.ofFn fun i => ⟨(rand seed (2 * i.val)).toFloat32, (rand seed (2 * i.val + 1)).toFloat32⟩

/-- Every case of the tensor algebra for the structure `ops`. -/
@[nospecialize] unsafe def runOps {Ks K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K] [Star K] [BEq K]
    (ops : TensorRingOps Ks K) (label : String) (mk : (n seed : Nat) → Tensor K (Fin n)) : IO Unit := do
  runAll ops label mk
  runMatrix ops label mk
  runShape ops s!"{label} h()" mk h()
  runShape ops s!"{label} h(5)" mk h(5)
  runShape ops s!"{label} h(0)" mk h(0)
  runShape ops s!"{label} h(3,4)" mk h(3, 4)
  runShape ops s!"{label} h(0,4)" mk h(0, 4)
  runShape ops s!"{label} h(3,0)" mk h(3, 0)
  runShape ops s!"{label} h(2,3,4)" mk h(2, 3, 4)
  runShape ops s!"{label} h(0,3,4)" mk h(0, 3, 4)
  runShape ops s!"{label} h(2,0,4)" mk h(2, 0, 4)
  runShape ops s!"{label} h(2,3,0)" mk h(2, 3, 0)
  runShape ops s!"{label} h(2,3,2,3)" mk h(2, 3, 2, 3)
  runShape ops s!"{label} h((2,3),(2,3))" mk h((2, 3), (2, 3))
  runShape ops s!"{label} h((2,0),(2,3))" mk h((2, 0), (2, 3))
  runMatrixInPlace ops s!"{label} h(3) h(4)" mk h(3) h(4)
  runMatrixInPlace ops s!"{label} h(2,3) h(4)" mk h(2, 3) h(4)
  runMatrixInPlace ops s!"{label} h(3) h(2,2)" mk h(3) h(2, 2)
  runMatrixInPlace ops s!"{label} h(2,3) h(2,2)" mk h(2, 3) h(2, 2)

unsafe def run : IO Unit := do
  -- the generic loops, and the ones compiled once per scalar, which the instances run below their thresholds
  runOps (instTensorRingOpsOfArrayType : TensorRingOps (Buffer Float) Float) "generic Float64" mkFloat
  runOps (instTensorRingOpsOfArrayType : TensorRingOps (Buffer Complex64) Complex64) "generic Complex64" mkComplex
  runOps Loops64.ops "Loops64" mkFloat
  runOps Loops32.ops "Loops32" mkFloat32
  runOps LoopsC64.ops "LoopsC64" mkComplex
  runOps LoopsC32.ops "LoopsC32" mkComplex32
  -- the copies and the scatter-add of the instances
  runCopiesAll (inferInstanceAs (TensorType (Buffer Float))) inferInstance "copies Float64" mkFloat
  runCopiesAll (inferInstanceAs (TensorType (Buffer Float32))) inferInstance "copies Float32" mkFloat32
  runCopiesAll (inferInstanceAs (TensorType (Buffer Complex64))) inferInstance "copies Complex64" mkComplex
  runCopiesAll (inferInstanceAs (TensorType (Buffer Complex32))) inferInstance "copies Complex32" mkComplex32
  runRaw
  runContiguousAll (Ks := Buffer Float) "Float64" mkFloat
  runContiguousAll (Ks := Buffer Complex64) "Complex64" mkComplex
  runGatherAll (Ks := Buffer Float) "Float64" mkFloat
  runGatherAll (Ks := Buffer Complex64) "Complex64" mkComplex

end NumLean.Tests.LayoutWalkKernels
