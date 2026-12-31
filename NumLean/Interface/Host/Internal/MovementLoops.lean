/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Internal.ScalarLoops
public import NumLean.Interface.Host.TensorScatter
public import NumLean.Interface.Host.TensorType

/-!
# The loops that move and scatter entries at one scalar, as definitions of their own

The commands `scatter_loops K Ks` (`tensorScatterAdd`) and `copy_loops K Ks` (`copySlice`, `copySliceSelf`, `swapSliceSelf`,
`copyGather`) declare, in the current namespace, the generic loops of `ArrayType` at a **concrete** scalar `K` on the storage
`Ks`: one definition for one axis (`…₁`), one for two axes (`…₂`), one for any rank (`…Any`), and the `@[inline]` choice between
them, as `tensor_loops` does for the tensor algebra (`Interface/Host/Internal/ScalarLoops.lean`, which has the reasons). With each
function comes the theorem that it is the generic loop (`…_eq`: proof obligation of the structures made of them). Used in
`Interface/Host/MovementLoops.lean`.
-/

@[expose] public section

namespace NumLean

open NumLean.Tensor

set_option hygiene false in
/-- `scatter_loops K Ks`: the ordered scatter-add of the scalar `K`. See the module documentation. -/
macro "scatter_loops " K:term:max Ks:term:max : command => `(
  /-- `tensorScatterAdd` over one axis. -/
  def scatterAdd₁ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n)
      (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m) : Tensor $K (Fin m) :=
    -- one index for both operands, where they have the same numbers: `docs/design/instance-methods.md`
    if h : yo = xo ∧ ys = xs then
      ArrayType.tensorScatterAdd x (Layout.ofStrides hx) y (Layout.ofStrides (Lemmas.inBounds_share h hy))
    else ArrayType.tensorScatterAdd x (Layout.ofStrides hx) y (Layout.ofStrides hy)

  /-- `tensorScatterAdd` over two axes. -/
  def scatterAdd₂ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) m) : Tensor $K
      (Fin m) :=
    ArrayType.tensorScatterAdd x (Layout.ofStrides hx) y (Layout.ofStrides hy)

  /-- `tensorScatterAdd` over a shape of any rank. -/
  def scatterAddAny {m n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) : Tensor $K (Fin m) :=
    ArrayType.tensorScatterAdd x xmap y ymap

  /-- **`tensorScatterAdd`** at the scalar: the definition for the axes of the call. -/
  @[inline] def scatterAdd {m n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) : Tensor $K (Fin m) :=
    match r, shape, xmap, ymap with
    | .leaf, .leaf k, xmap, ymap =>
      match xmap, ymap with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩ =>
        scatterAdd₁ x y k xo xs yo ys hx hy
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap =>
      match xmap, ymap with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩ =>
        scatterAdd₂ x y k l xo xs xt yo ys yt hx hy
    | _, _, xmap, ymap => scatterAddAny x xmap y ymap

  /-- `scatterAdd` is the generic loop. -/
  theorem scatterAdd_eq : @scatterAdd = @ArrayType.tensorScatterAdd $Ks $K _ _ _ := by
    funext m n r shape x xmap y ymap
    unfold scatterAdd
    rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
      | rfl
      | exact match shape, xmap, ymap with
          | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩ => by unfold scatterAdd₁; share_eq
      | exact match shape, xmap, ymap with
          | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
              ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩ => rfl
)

set_option hygiene false in
/-- `copy_loops K Ks`: the copies of the scalar `K`. See the module documentation. -/
macro "copy_loops " K:term:max Ks:term:max : command => `(
  /-- `copyGather` at the scalar. -/
  def copyGather {m n width : Nat} (x : Tensor $K (Fin (n * width))) (srcMap : Tensor.LookupMap m n) :
      Tensor $K (Fin (m * width)) :=
    ArrayType.copyGather x srcMap

  /-- `copySlice` over one axis. -/
  def copySlice₁ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n)
      (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin m) :=
    ArrayType.copySlice x (Layout.ofStrides hx) y (Layout.ofStrides hy) hinj

  /-- `copySlice` over two axes. -/
  def copySlice₂ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) m)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin m) :=
    ArrayType.copySlice x (Layout.ofStrides hx) y (Layout.ofStrides hy) hinj

  /-- `copySlice` over a shape of any rank. -/
  def copySliceAny {m n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) (hinj : ymap.Injective) : Tensor $K (Fin m) :=
    ArrayType.copySlice x xmap y ymap hinj

  /-- **`copySlice`** at the scalar: the definition for the axes of the call. -/
  @[inline] def copySlice {m n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) (hinj : ymap.Injective) : Tensor $K (Fin m) :=
    match r, shape, xmap, ymap, hinj with
    | .leaf, .leaf k, xmap, ymap, hinj =>
      match xmap, ymap, hinj with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩, hinj =>
        copySlice₁ x y k xo xs yo ys hx hy hinj
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap, hinj =>
      match xmap, ymap, hinj with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩, hinj =>
        copySlice₂ x y k l xo xs xt yo ys yt hx hy hinj
    | _, _, xmap, ymap, hinj => copySliceAny x xmap y ymap hinj

  /-- `copySliceSelf` over one axis. -/
  def copySliceSelf₁ {n : Nat} (x : Tensor $K (Fin n)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n)
      (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) n)
      (hinj : (Layout.ofStrides hy).Injective)
      (hd : Disjoint (Layout.ofStrides hx).range (Layout.ofStrides hy).range) : Tensor $K (Fin n) :=
    ArrayType.copySliceSelf x (Layout.ofStrides hx) (Layout.ofStrides hy) hinj hd

  /-- `copySliceSelf` over two axes. -/
  def copySliceSelf₂ {n : Nat} (x : Tensor $K (Fin n)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) n)
      (hinj : (Layout.ofStrides hy).Injective)
      (hd : Disjoint (Layout.ofStrides hx).range (Layout.ofStrides hy).range) : Tensor $K (Fin n) :=
    ArrayType.copySliceSelf x (Layout.ofStrides hx) (Layout.ofStrides hy) hinj hd

  /-- `copySliceSelf` over a shape of any rank. -/
  def copySliceSelfAny {n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap ymap : Layout shape h(n))
      (hinj : ymap.Injective) (hd : Disjoint xmap.range ymap.range) : Tensor $K (Fin n) :=
    ArrayType.copySliceSelf x xmap ymap hinj hd

  /-- **`copySliceSelf`** at the scalar: the definition for the axes of the call. -/
  @[inline] def copySliceSelf {n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap ymap : Layout shape h(n))
      (hinj : ymap.Injective) (hd : Disjoint xmap.range ymap.range) : Tensor $K (Fin n) :=
    match r, shape, xmap, ymap, hinj, hd with
    | .leaf, .leaf k, xmap, ymap, hinj, hd =>
      match xmap, ymap, hinj, hd with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩, hinj, hd =>
        copySliceSelf₁ x k xo xs yo ys hx hy hinj hd
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap, hinj, hd =>
      match xmap, ymap, hinj, hd with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩, hinj, hd =>
        copySliceSelf₂ x k l xo xs xt yo ys yt hx hy hinj hd
    | _, _, xmap, ymap, hinj, hd => copySliceSelfAny x xmap ymap hinj hd

  /-- `swapSliceSelf` over one axis. -/
  def swapSliceSelf₁ {n : Nat} (x : Tensor $K (Fin n)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n)
      (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) n)
      (hinj : (Layout.ofStrides hx).Injective)
      (hinj2 : (Layout.ofStrides hy).Injective)
      (hd : Disjoint (Layout.ofStrides hx).range (Layout.ofStrides hy).range) : Tensor $K (Fin n) :=
    ArrayType.swapSliceSelf x (Layout.ofStrides hx) (Layout.ofStrides hy) hinj hinj2 hd

  /-- `swapSliceSelf` over two axes. -/
  def swapSliceSelf₂ {n : Nat} (x : Tensor $K (Fin n)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) n)
      (hinj : (Layout.ofStrides hx).Injective)
      (hinj2 : (Layout.ofStrides hy).Injective)
      (hd : Disjoint (Layout.ofStrides hx).range (Layout.ofStrides hy).range) : Tensor $K (Fin n) :=
    ArrayType.swapSliceSelf x (Layout.ofStrides hx) (Layout.ofStrides hy) hinj hinj2 hd

  /-- `swapSliceSelf` over a shape of any rank. -/
  def swapSliceSelfAny {n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap ymap : Layout shape h(n))
      (hinj : xmap.Injective) (hinj2 : ymap.Injective) (hd : Disjoint xmap.range ymap.range) : Tensor $K (Fin n) :=
    ArrayType.swapSliceSelf x xmap ymap hinj hinj2 hd

  /-- **`swapSliceSelf`** at the scalar: the definition for the axes of the call. -/
  @[inline] def swapSliceSelf {n : Nat} {r : Rank} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap ymap : Layout shape h(n))
      (hinj : xmap.Injective) (hinj2 : ymap.Injective) (hd : Disjoint xmap.range ymap.range) : Tensor $K (Fin n) :=
    match r, shape, xmap, ymap, hinj, hinj2, hd with
    | .leaf, .leaf k, xmap, ymap, hinj, hinj2, hd =>
      match xmap, ymap, hinj, hinj2, hd with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩, hinj, hinj2, hd =>
        swapSliceSelf₁ x k xo xs yo ys hx hy hinj hinj2 hd
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap, hinj, hinj2, hd =>
      match xmap, ymap, hinj, hinj2, hd with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩, hinj, hinj2, hd =>
        swapSliceSelf₂ x k l xo xs xt yo ys yt hx hy hinj hinj2 hd
    | _, _, xmap, ymap, hinj, hinj2, hd => swapSliceSelfAny x xmap ymap hinj hinj2 hd

  /-- `copySlice` is the generic loop. -/
  theorem copySlice_eq : @copySlice = @ArrayType.copySlice $Ks $K _ _  := by
    funext m n r shape x xmap y ymap hinj
    unfold copySlice
    rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
      | rfl
      | exact match shape, xmap, ymap, hinj with
          | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj => rfl
      | exact match shape, xmap, ymap, hinj with
          | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
              ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj => rfl

  /-- `copySliceSelf` is the generic loop. -/
  theorem copySliceSelf_eq : @copySliceSelf = @ArrayType.copySliceSelf $Ks $K _ _  := by
    funext n r shape x xmap ymap hinj hd
    unfold copySliceSelf
    rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
      | rfl
      | exact match shape, xmap, ymap, hinj, hd with
          | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj, hd => rfl
      | exact match shape, xmap, ymap, hinj, hd with
          | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
              ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj, hd => rfl

  /-- `swapSliceSelf` is the generic loop. -/
  theorem swapSliceSelf_eq : @swapSliceSelf = @ArrayType.swapSliceSelf $Ks $K _ _  := by
    funext n r shape x xmap ymap hinj hinj2 hd
    unfold swapSliceSelf
    rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
      | rfl
      | exact match shape, xmap, ymap, hinj, hinj2, hd with
          | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj, hinj2, hd => rfl
      | exact match shape, xmap, ymap, hinj, hinj2, hd with
          | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
              ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj, hinj2, hd => rfl
)

end NumLean
