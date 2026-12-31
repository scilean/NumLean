/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.Shape
public import NumLean.Index.ShapeLemmas
public import NumLean.Index.Internal.Pretty
public import NumLean.Loop

/-!
# Traversal of the index space of a layout

`walk1` and `walk2` run over the index space of a shape with one and two layouts (strides into flat storage),
`walkGroup2` and `walkGroup3` over a group of axes inside a matrix operation, for the `unsafe` tensor kernels behind
`@[implemented_by]` (`NumLean/Interface/Host/Internal/StridedTensorAlgebra.lean`).

* **Order.** The order of the logical `for_all` loops: leaves left to right, outer axes first, a
  `.unit` group is one index. The last axis is not a loop here: `body` is the strided kernel of
  that axis and gets the offsets, the strides and the count (a `.unit` group at the end is one element, stride
  `0`). Reductions threaded through `acc` therefore add in the order of the specification.
* **One and two axes** are written out: the call of `body`, and a loop of calls. The extents and the strides are read from the
  `HTuple`s once, before the loop, and nothing is allocated.
* **Every other shape** is read into its list of axes (`WalkAxes`, one node per axis), and `walkAxes1`, `walkAxes2`, `walkAxes3`
  recurse over the list. They do not depend on the profile, so they are compiled once per `body`, also when the
  profile is not known.
* **Specialization.** `walkAxes…` are `@[specialize]` without a list of arguments. With `@[specialize body]` the compiler
  specializes only for a `body` that captures no variable, and `body` captures the storages; it stays a closure then,
  called once per row with boxed offsets. `walk…` are `@[inline]`: with `@[macro_inline]` nested
  walks multiply their code.
* **Groups inside a loop.** A matrix operation walks a group of axes once per row. It reads the group once, before the
  loops (`WalkGroup.ofShape`), and walks it by `walkGroup2`, `walkGroup3`, which know two cases: one axis, and the
  list. (Three cases in each of four nested walks would be 81 copies of the inner loop when no rank is known.)
* **Count and contiguity.** `layoutCount` and `layoutContiguous` are recursions on the profile: the product of the extents, and
  whether the strides are those of a row-major walk of the shape (the test of `copySlice` for one `memcpy`).
-/

@[expose] public section

namespace NumLean
namespace Tensor

set_option backward.do.legacy false

/-! ### The axes of a walk -/

/-- The axes of a shape with three layouts, outer axes first: the extent and the stride of each layout. A walk with
fewer layouts does not read the others. -/
inductive WalkAxes where
  /-- No axis. -/
  | nil
  /-- The axis of extent `count` with the strides `xs`, `ys`, `zs`, and the axes inside it. -/
  | cons (count xs ys zs : USize) (rest : WalkAxes)

/-- The axes of `shape`, followed by the axes `rest`. A `.unit` group has no axis; one that nothing follows is an axis of one
index, so that the last axis is that of the last leaf. -/
def WalkAxes.ofShape (p : Rank) (shape : Shape p) (xStrides yStrides zStrides : HTuple (HTuple Nat .leaf) p)
    (rest : WalkAxes) : WalkAxes :=
  match p, shape, xStrides, yStrides, zStrides with
  | .unit, _, _, _, _ =>
    match rest with
    | .nil => .cons 1 0 0 0 .nil
    | .cons n xs ys zs rest => .cons n xs ys zs rest
  | .leaf, .leaf n, .leaf xs, .leaf ys, .leaf zs =>
    .cons n.toUSize xs.toScalar.toUSize ys.toScalar.toUSize zs.toScalar.toUSize rest
  | .prod l r, .prod shapeL shapeR, .prod xStridesL xStridesR, .prod yStridesL yStridesR, .prod zStridesL zStridesR =>
    ofShape l shapeL xStridesL yStridesL zStridesL (ofShape r shapeR xStridesR yStridesR zStridesR rest)

/-- A group of axes that is walked many times, inside the loops of a matrix operation, with up to three layouts: read once
before the loops (`WalkGroup.ofShape`). A group of one axis is its numbers, any other shape its list of axes. -/
structure WalkGroup where
  /-- The extent of the axis, when there is one. -/
  count : USize
  /-- Its stride in the first layout. -/
  xs : USize
  /-- Its stride in the second layout. -/
  ys : USize
  /-- Its stride in the third layout. -/
  zs : USize
  /-- The axes, when their number is not one. -/
  axes : WalkAxes

/-- The group of the axes of `shape`. -/
@[inline] def WalkGroup.ofShape (p : Rank) (shape : Shape p) (xStrides yStrides zStrides : HTuple (HTuple Nat .leaf) p) :
    WalkGroup :=
  match p, shape, xStrides, yStrides, zStrides with
  | .leaf, .leaf n, .leaf xs, .leaf ys, .leaf zs =>
    ⟨n.toUSize, xs.toScalar.toUSize, ys.toScalar.toUSize, zs.toScalar.toUSize, .nil⟩
  | .unit, _, _, _, _ => ⟨0, 0, 0, 0, .cons 1 0 0 0 .nil⟩
  | .prod l r, shape, xStrides, yStrides, zStrides =>
    ⟨0, 0, 0, 0, .ofShape (.prod l r) shape xStrides yStrides zStrides .nil⟩

/-! ### One layout -/

/-- All indices of the axes through one layout, the last axis through
`body xOff xStride count acc`. The last two axes are one loop over `body`, so that a row costs no call and no reading of the
list of axes. -/
@[specialize] unsafe def walkAxes1 {β : Type} (body : USize → USize → USize → β → β)
    (axes : WalkAxes) (xOff : USize) (acc : β) : β :=
  match axes with
  | .nil => acc
  | .cons n xs _ _ .nil => body xOff xs n acc
  | .cons m xs _ _ (.cons n xt _ _ .nil) => Id.run do
    let mut acc := acc
    for_all i in 0...m do
      acc := body (xOff + i * xs) xt n acc
    return acc
  | .cons n xs _ _ rest => Id.run do
    let mut acc := acc
    for_all i in 0...n do
      acc := walkAxes1 body rest (xOff + i * xs) acc
    return acc

/-- All indices of `shape` through one layout, the last axis through
`body xOff xStride count acc`. -/
@[inline] unsafe def walk1 {β : Type} (body : USize → USize → USize → β → β)
    (p : Rank) (shape : Shape p) (xStrides : HTuple (HTuple Nat .leaf) p)
    (xOff : USize) (acc : β) : β :=
  match p, shape, xStrides with
  | .unit, _, _ => body xOff 0 1 acc
  | .leaf, .leaf n, .leaf xs =>
    body xOff xs.toScalar.toUSize n.toUSize acc
  | .prod .leaf .leaf, .prod (.leaf m) (.leaf n), .prod (.leaf xs) (.leaf xt) => Id.run do
    let m := m.toUSize
    let n := n.toUSize
    let xs := xs.toScalar.toUSize
    let xt := xt.toScalar.toUSize
    let mut acc := acc
    for_all i in 0...m do
      acc := body (xOff + i * xs) xt n acc
    return acc
  | p, shape, xStrides =>
    walkAxes1 body (WalkAxes.ofShape p shape xStrides xStrides xStrides .nil) xOff acc

/-! ### Two layouts -/

/-- All indices of the axes through two layouts, the last axis through
`body xOff xStride yOff yStride count acc`. -/
@[specialize] unsafe def walkAxes2 {β : Type} (body : USize → USize → USize → USize → USize → β → β)
    (axes : WalkAxes) (xOff yOff : USize) (acc : β) : β :=
  match axes with
  | .nil => acc
  | .cons n xs ys _ .nil => body xOff xs yOff ys n acc
  | .cons m xs ys _ (.cons n xt yt _ .nil) => Id.run do
    let mut acc := acc
    for_all i in 0...m do
      acc := body (xOff + i * xs) xt (yOff + i * ys) yt n acc
    return acc
  | .cons n xs ys _ rest => Id.run do
    let mut acc := acc
    for_all i in 0...n do
      acc := walkAxes2 body rest (xOff + i * xs) (yOff + i * ys) acc
    return acc

/-- All indices of `shape` through two layouts, the last axis through
`body xOff xStride yOff yStride count acc`. -/
@[inline] unsafe def walk2 {β : Type} (body : USize → USize → USize → USize → USize → β → β)
    (p : Rank) (shape : Shape p) (xStrides yStrides : HTuple (HTuple Nat .leaf) p)
    (xOff yOff : USize) (acc : β) : β :=
  match p, shape, xStrides, yStrides with
  | .unit, _, _, _ => body xOff 0 yOff 0 1 acc
  | .leaf, .leaf n, .leaf xs, .leaf ys =>
    body xOff xs.toScalar.toUSize yOff ys.toScalar.toUSize n.toUSize acc
  | .prod .leaf .leaf, .prod (.leaf m) (.leaf n), .prod (.leaf xs) (.leaf xt), .prod (.leaf ys) (.leaf yt) => Id.run do
    let m := m.toUSize
    let n := n.toUSize
    let xs := xs.toScalar.toUSize
    let xt := xt.toScalar.toUSize
    let ys := ys.toScalar.toUSize
    let yt := yt.toScalar.toUSize
    let mut acc := acc
    for_all i in 0...m do
      acc := body (xOff + i * xs) xt (yOff + i * ys) yt n acc
    return acc
  | p, shape, xStrides, yStrides =>
    walkAxes2 body (WalkAxes.ofShape p shape xStrides yStrides yStrides .nil) xOff yOff acc

/-- `walk2` for a group of the profile `p`, `group = WalkGroup.ofShape p shape …`: the last axis through
`body xOff xStride yOff yStride count acc`. -/
@[inline] unsafe def walkGroup2 {β : Type} (body : USize → USize → USize → USize → USize → β → β)
    (p : Rank) (group : WalkGroup) (xOff yOff : USize) (acc : β) : β :=
  match p with
  | .leaf => body xOff group.xs yOff group.ys group.count acc
  | _ => walkAxes2 body group.axes xOff yOff acc

/-! ### Three layouts -/

/-- All indices of the axes through three layouts, the last axis through
`body xOff xStride yOff yStride zOff zStride count acc`. -/
@[specialize] unsafe def walkAxes3 {β : Type}
    (body : USize → USize → USize → USize → USize → USize → USize → β → β)
    (axes : WalkAxes) (xOff yOff zOff : USize) (acc : β) : β :=
  match axes with
  | .nil => acc
  | .cons n xs ys zs .nil => body xOff xs yOff ys zOff zs n acc
  | .cons m xs ys zs (.cons n xt yt zt .nil) => Id.run do
    let mut acc := acc
    for_all i in 0...m do
      acc := body (xOff + i * xs) xt (yOff + i * ys) yt (zOff + i * zs) zt n acc
    return acc
  | .cons n xs ys zs rest => Id.run do
    let mut acc := acc
    for_all i in 0...n do
      acc := walkAxes3 body rest (xOff + i * xs) (yOff + i * ys) (zOff + i * zs) acc
    return acc

/-- `walkGroup2` with three layouts. -/
@[inline] unsafe def walkGroup3 {β : Type}
    (body : USize → USize → USize → USize → USize → USize → USize → β → β)
    (p : Rank) (group : WalkGroup) (xOff yOff zOff : USize) (acc : β) : β :=
  match p with
  | .leaf => body xOff group.xs yOff group.ys zOff group.zs group.count acc
  | _ => walkAxes3 body group.axes xOff yOff zOff acc

/-! ### Count and contiguity -/

/-- The number of indices of `shape`, from axis to axis: see `layoutCount`. -/
@[specialize p] def layoutCountRec (p : Rank) (shape : Shape p) : USize :=
  match p, shape with
  | .unit, _ => 1
  | .leaf, .leaf n => n.toUSize
  | .prod l r, .prod shapeL shapeR => layoutCountRec l shapeL * layoutCountRec r shapeR

/-- The number of indices of `shape`: the product of its extents, as `USize` (a `.unit` group is
one index). One and two axes are written out, and the `match` is inlined into the caller, so the nodes of a run-time shape
are not built for them; more axes are the recursion on the profile. -/
@[inline] def layoutCount (p : Rank) (shape : Shape p) : USize :=
  match p, shape with
  | .unit, _ => 1
  | .leaf, .leaf n => n.toUSize
  | .prod .leaf .leaf, .prod (.leaf m) (.leaf n) => m.toUSize * n.toUSize
  | .prod l r, shape => layoutCountRec (.prod l r) shape

/-- `layoutContiguousRec p shape strides expected`: the layout with these strides visits consecutive
flat offsets on the axes of `shape`, given that the axes after them have `expected` indices in all.
Walking the leaves from the last one: an axis of extent `1` is skipped (any stride), every other
axis needs its stride to be `expected`, and `expected` grows by its extent. A `.unit` group has no
axis. -/
@[specialize p] def layoutContiguousRec (p : Rank) (shape : Shape p)
    (strides : HTuple (HTuple Nat .leaf) p) (expected : USize) : Bool :=
  match p, shape, strides with
  | .unit, _, _ => true
  | .leaf, .leaf n, .leaf s => n.toUSize == 1 || s.toScalar.toUSize == expected
  | .prod l r, .prod shapeL shapeR, .prod stridesL stridesR =>
    layoutContiguousRec r shapeR stridesR expected &&
      layoutContiguousRec l shapeL stridesL (expected * layoutCountRec r shapeR)

/-- `true` iff, walking the axes from the last one, every axis whose extent is not `1` has a stride
equal to the product of the extents after it. Then the layout with these strides visits
`off, off + 1, …, off + count - 1` in the order of the walk (`count = layoutCount p shape`), so a
copy between two such layouts is one `ArrayType.copyRange`. A rank-0 shape is contiguous. One and two axes are written
out, as in `layoutCount`: with the recursion a caller that has the strides as numbers makes both layouts anew as objects. -/
@[inline] def layoutContiguous (p : Rank) (shape : Shape p)
    (strides : HTuple (HTuple Nat .leaf) p) : Bool :=
  match p, shape, strides with
  | .unit, _, _ => true
  | .leaf, .leaf n, .leaf s => n.toUSize == 1 || s.toScalar.toUSize == 1
  | .prod .leaf .leaf, .prod (.leaf m) (.leaf n), .prod (.leaf s) (.leaf t) =>
    (n.toUSize == 1 || t.toScalar.toUSize == 1) && (m.toUSize == 1 || s.toScalar.toUSize == 1 * n.toUSize)
  | .prod l r, shape, strides => layoutContiguousRec (.prod l r) shape strides 1

end Tensor
end NumLean
