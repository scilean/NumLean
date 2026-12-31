/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.TensorAlgebra

/-!
# The loops of a tensor algebra at one scalar, as definitions of their own

The command `tensor_loops K Ks base` declares, in the current namespace, the methods of the structure
`base : TensorRingOps Ks K` at a **concrete** scalar `K` on the storage `Ks`, and the structure `ops` made of them. It is
used in `Interface/Host/ScalarLoops.lean`; `ops` is `base` (`Interface/Host/ScalarLoopsLemmas.lean`).

Why the methods are definitions of their own: Lean does not specialize inside an instance-reducible definition
(`docs/design/instance-methods.md`), so a loop written in a field of an instance runs with boxed scalars and closures when
the instance is used as a value, as in code generic in the scalar. In a plain definition the loop is specialized.

The rules of the generated code:

* **a loop is in a plain definition**, whose shape has a literal rank: `…₁` for one axis (every group of axes of a matrix
  operation has one axis), `…₂` for two axes, `…₁B` for a matrix product with a batch of one axis. `…Any` is the same method
  for shapes of any rank: it looks at the rank at run time and builds a list of the axes when there are more than two.
  One definition with several cases does not do: the compiler shares the loop between its cases, and the shared loop
  has no literal rank;
* these definitions take a layout as its numbers (`Layout.ofStrides`), so that a call builds no layout;
* **the method itself** is `@[inline]`: it reads the ranks and calls the definition for them. At a call whose ranks are
  known nothing of the choice is left.
-/

@[expose] public section

namespace NumLean

open NumLean.Tensor

/-- The affine map of the offset `off` and the strides `strides` sends the indices of `shape` below `n`: what a layout
proves of its numbers. -/
def Layout.InBounds {r : Rank} (shape : Shape r) (off : Nat) (strides : HTuple (HTuple Nat .leaf) r) (n : Nat) : Prop :=
  ∀ i : HTuple Nat r, i <ₑ shape → (HTupleMap.mk (.leaf off) strides).eval i <ₑ HTuple.leaf n

/-- The layout of an offset and strides. -/
@[inline] def Layout.ofStrides {r : Rank} {shape : Shape r} {off : Nat} {strides : HTuple (HTuple Nat .leaf) r} {n : Nat}
    (h : Layout.InBounds shape off strides n) : Layout shape h(n) :=
  ⟨⟨.leaf off, strides⟩, h⟩

/-- A layout of one axis with the offset and the stride of another one stays in bounds. (Proof obligation of the loops that run one
index through two operands: `axpy₁`, `mul₁`, `dot₁`, `scatterAdd₁`.) -/
theorem Lemmas.inBounds_share {k m xo xs yo ys : Nat} (h : yo = xo ∧ ys = xs)
    (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m) : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) m := by
  obtain ⟨rfl, rfl⟩ := h
  exact hy

/-- The layout of `inBounds_share` is the layout itself. -/
theorem Lemmas.ofStrides_share {k m xo xs yo ys : Nat} (h : yo = xo ∧ ys = xs)
    (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m) :
    Layout.ofStrides hy = Layout.ofStrides (Lemmas.inBounds_share h hy) := by
  obtain ⟨rfl, rfl⟩ := h
  rfl

/-- Closes `(if h : yo = xo ∧ ys = xs then f xo xs else f yo ys) = f yo ys`, and the same with the strides alone. -/
macro "share_eq" : tactic => `(tactic| (
  try dsimp only
  split
  · rename_i h
    first
      | (obtain ⟨h₁, h₂⟩ := h; subst h₁ h₂; rfl)
      | (subst h; rfl)
  · rfl))

/-- **The generic loops for a scalar whose `star` does nothing**: the flags of the matrix operations are not looked at, so
that a loop is compiled once, not for every value of the flags. It is `instTensorRingOpsOfArrayType`
(`Lemmas.realLoops_eq`). Not an instance. -/
@[instance_reducible, inline] def realLoops {Ks K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K] [Star K] :
    TensorRingOps Ks K :=
  { instTensorRingOpsOfArrayType with
    tensorGemv := fun _ alpha beta A amap x xmap y ymap hymap =>
      instTensorRingOpsOfArrayType.tensorGemv false alpha beta A amap x xmap y ymap hymap
    tensorGemm := fun _ _ alpha beta A amap B bmap C cmap hcmap =>
      instTensorRingOpsOfArrayType.tensorGemm false false alpha beta A amap B bmap C cmap hcmap
    tensorGemvNew := fun _ alpha A amap x xmap => instTensorRingOpsOfArrayType.tensorGemvNew false alpha A amap x xmap
    tensorGemmNew := fun _ _ alpha A amap B bmap =>
      instTensorRingOpsOfArrayType.tensorGemmNew false false alpha A amap B bmap }

set_option hygiene false in
/-- `tensor_loops K Ks base` declares in the current namespace the methods of `base : TensorRingOps Ks K` as definitions
at the concrete scalar `K`, and the structure `ops` made of them, equal to `base`. See the module
documentation. -/
macro "tensor_loops " K:term:max Ks:term:max base:term:max : command => `(
  /-- `tensorSum` over one axis. -/
  def sum₁ {n : Nat} (x : Tensor $K (Fin n)) (k xo xs : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n) : $K :=
    ($base : TensorRingOps $Ks $K).tensorSum x (Layout.ofStrides hx)

  /-- `tensorSum` over two axes. -/
  def sum₂ {n : Nat} (x : Tensor $K (Fin n)) (k l xo xs xt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n) : $K :=
    ($base : TensorRingOps $Ks $K).tensorSum x (Layout.ofStrides hx)

  /-- `tensorSum` over a shape of any rank. -/
  def sumAny {r : Rank} {n : Nat} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n)) : $K :=
    ($base : TensorRingOps $Ks $K).tensorSum x xmap

  /-- **`tensorSum`** at the scalar: the definition for the axes of the call. -/
  @[inline] def sum {r : Rank} {n : Nat} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n)) : $K :=
    match r, shape, xmap with
    | .leaf, .leaf k, xmap =>
      match xmap with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩ =>
        sum₁ x k xo xs hx
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap =>
      match xmap with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩ =>
        sum₂ x k l xo xs xt hx
    | _, _, xmap => sumAny x xmap

  /-- `tensorAxpy` over one axis. -/
  def axpy₁ {m n : Nat} (a : $K) (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n) (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin m) :=
    -- one index for both operands, where they have the same numbers: `docs/design/instance-methods.md`
    if h : yo = xo ∧ ys = xs then
      ($base : TensorRingOps $Ks $K).tensorAxpy a x (Layout.ofStrides hx) y (Layout.ofStrides (Lemmas.inBounds_share h hy))
        (Lemmas.ofStrides_share h hy ▸ hinj)
    else ($base : TensorRingOps $Ks $K).tensorAxpy a x (Layout.ofStrides hx) y (Layout.ofStrides hy) hinj

  /-- `tensorAxpy` over two axes. -/
  def axpy₂ {m n : Nat} (a : $K) (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) m)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin m) :=
    ($base : TensorRingOps $Ks $K).tensorAxpy a x (Layout.ofStrides hx) y (Layout.ofStrides hy) hinj

  /-- `tensorAxpy` over a shape of any rank. -/
  def axpyAny {r : Rank} {m n : Nat} {shape : Shape r} (a : $K) (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) (hinj : ymap.Injective) : Tensor $K (Fin m) :=
    ($base : TensorRingOps $Ks $K).tensorAxpy a x xmap y ymap hinj

  /-- **`tensorAxpy`** at the scalar: the definition for the axes of the call. -/
  @[inline] def axpy {r : Rank} {m n : Nat} {shape : Shape r} (a : $K) (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) (hinj : ymap.Injective) : Tensor $K (Fin m) :=
    match r, shape, xmap, ymap, hinj with
    | .leaf, .leaf k, xmap, ymap, hinj =>
      match xmap, ymap, hinj with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩, hinj =>
        axpy₁ a x y k xo xs yo ys hx hy hinj
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap, hinj =>
      match xmap, ymap, hinj with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩, hinj =>
        axpy₂ a x y k l xo xs xt yo ys yt hx hy hinj
    | _, _, xmap, ymap, hinj => axpyAny a x xmap y ymap hinj

  /-- `tensorScal` over one axis. -/
  def scal₁ {n : Nat} (a : $K) (x : Tensor $K (Fin n)) (k xo xs : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n) (hinj : (Layout.ofStrides hx).Injective) :
      Tensor $K (Fin n) :=
    ($base : TensorRingOps $Ks $K).tensorScal a x (Layout.ofStrides hx) hinj

  /-- `tensorScal` over two axes. -/
  def scal₂ {n : Nat} (a : $K) (x : Tensor $K (Fin n)) (k l xo xs xt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hinj : (Layout.ofStrides hx).Injective) : Tensor $K (Fin n) :=
    ($base : TensorRingOps $Ks $K).tensorScal a x (Layout.ofStrides hx) hinj

  /-- `tensorScal` over a shape of any rank. -/
  def scalAny {r : Rank} {n : Nat} {shape : Shape r} (a : $K) (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (hinj : xmap.Injective) : Tensor $K (Fin n) :=
    ($base : TensorRingOps $Ks $K).tensorScal a x xmap hinj

  /-- **`tensorScal`** at the scalar: the definition for the axes of the call. -/
  @[inline] def scal {r : Rank} {n : Nat} {shape : Shape r} (a : $K) (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (hinj : xmap.Injective) : Tensor $K (Fin n) :=
    match r, shape, xmap, hinj with
    | .leaf, .leaf k, xmap, hinj =>
      match xmap, hinj with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, hinj =>
        scal₁ a x k xo xs hx hinj
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, hinj =>
      match xmap, hinj with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩, hinj =>
        scal₂ a x k l xo xs xt hx hinj
    | _, _, xmap, hinj => scalAny a x xmap hinj

  /-- `tensorDot` over one axis. -/
  def dot₁ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n) (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m) :
      $K :=
    -- one index for both operands, where they have the same stride: `docs/design/instance-methods.md`
    if h : ys = xs then ($base : TensorRingOps $Ks $K).tensorDot x (Layout.ofStrides hx) y (Layout.ofStrides (strides := .leaf (.leaf xs)) (h ▸ hy))
    else ($base : TensorRingOps $Ks $K).tensorDot x (Layout.ofStrides hx) y (Layout.ofStrides hy)

  /-- `tensorDot` over two axes. -/
  def dot₂ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) m) : $K :=
    ($base : TensorRingOps $Ks $K).tensorDot x (Layout.ofStrides hx) y (Layout.ofStrides hy)

  /-- `tensorDot` over a shape of any rank. -/
  def dotAny {r : Rank} {m n : Nat} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) : $K :=
    ($base : TensorRingOps $Ks $K).tensorDot x xmap y ymap

  /-- **`tensorDot`** at the scalar: the definition for the axes of the call. -/
  @[inline] def dot {r : Rank} {m n : Nat} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) : $K :=
    match r, shape, xmap, ymap with
    | .leaf, .leaf k, xmap, ymap =>
      match xmap, ymap with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩ =>
        dot₁ x y k xo xs yo ys hx hy
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap =>
      match xmap, ymap with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩ =>
        dot₂ x y k l xo xs xt yo ys yt hx hy
    | _, _, xmap, ymap => dotAny x xmap y ymap

  /-- `tensorMul` over one axis. -/
  def mul₁ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n) (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) m)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin m) :=
    -- one index for both operands, where they have the same numbers: `docs/design/instance-methods.md`
    if h : yo = xo ∧ ys = xs then
      ($base : TensorRingOps $Ks $K).tensorMul x (Layout.ofStrides hx) y (Layout.ofStrides (Lemmas.inBounds_share h hy))
        (Lemmas.ofStrides_share h hy ▸ hinj)
    else ($base : TensorRingOps $Ks $K).tensorMul x (Layout.ofStrides hx) y (Layout.ofStrides hy) hinj

  /-- `tensorMul` over two axes. -/
  def mul₂ {m n : Nat} (x : Tensor $K (Fin n)) (y : Tensor $K (Fin m)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) m)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin m) :=
    ($base : TensorRingOps $Ks $K).tensorMul x (Layout.ofStrides hx) y (Layout.ofStrides hy) hinj

  /-- `tensorMul` over a shape of any rank. -/
  def mulAny {r : Rank} {m n : Nat} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) (hinj : ymap.Injective) : Tensor $K (Fin m) :=
    ($base : TensorRingOps $Ks $K).tensorMul x xmap y ymap hinj

  /-- **`tensorMul`** at the scalar: the definition for the axes of the call. -/
  @[inline] def mul {r : Rank} {m n : Nat} {shape : Shape r} (x : Tensor $K (Fin n)) (xmap : Layout shape h(n))
      (y : Tensor $K (Fin m)) (ymap : Layout shape h(m)) (hinj : ymap.Injective) : Tensor $K (Fin m) :=
    match r, shape, xmap, ymap, hinj with
    | .leaf, .leaf k, xmap, ymap, hinj =>
      match xmap, ymap, hinj with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩, hinj =>
        mul₁ x y k xo xs yo ys hx hy hinj
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap, hinj =>
      match xmap, ymap, hinj with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩, hinj =>
        mul₂ x y k l xo xs xt yo ys yt hx hy hinj
    | _, _, xmap, ymap, hinj => mulAny x xmap y ymap hinj

  /-- `tensorAxpySelf` over one axis. -/
  def axpySelf₁ {n : Nat} (a : $K) (data : Tensor $K (Fin n)) (k xo xs yo ys : Nat)
      (hx : Layout.InBounds (.leaf k) xo (.leaf (.leaf xs)) n) (hy : Layout.InBounds (.leaf k) yo (.leaf (.leaf ys)) n)
      (hinj : (Layout.ofStrides hy).Injective) (hd : Disjoint (Layout.ofStrides hx).range (Layout.ofStrides hy).range) :
      Tensor $K (Fin n) :=
    ($base : TensorRingOps $Ks $K).tensorAxpySelf a data (Layout.ofStrides hx) (Layout.ofStrides hy) hinj hd

  /-- `tensorAxpySelf` over two axes. -/
  def axpySelf₂ {n : Nat} (a : $K) (data : Tensor $K (Fin n)) (k l xo xs xt yo ys yt : Nat)
      (hx : Layout.InBounds (.prod (.leaf k) (.leaf l)) xo (.prod (.leaf (.leaf xs)) (.leaf (.leaf xt))) n)
      (hy : Layout.InBounds (.prod (.leaf k) (.leaf l)) yo (.prod (.leaf (.leaf ys)) (.leaf (.leaf yt))) n)
      (hinj : (Layout.ofStrides hy).Injective) (hd : Disjoint (Layout.ofStrides hx).range (Layout.ofStrides hy).range) :
      Tensor $K (Fin n) :=
    ($base : TensorRingOps $Ks $K).tensorAxpySelf a data (Layout.ofStrides hx) (Layout.ofStrides hy) hinj hd

  /-- `tensorAxpySelf` over a shape of any rank. -/
  def axpySelfAny {r : Rank} {n : Nat} {shape : Shape r} (a : $K) (data : Tensor $K (Fin n)) (xmap ymap : Layout shape h(n))
      (hinj : ymap.Injective) (hd : Disjoint xmap.range ymap.range) : Tensor $K (Fin n) :=
    ($base : TensorRingOps $Ks $K).tensorAxpySelf a data xmap ymap hinj hd

  /-- **`tensorAxpySelf`** at the scalar: the definition for the axes of the call. -/
  @[inline] def axpySelf {r : Rank} {n : Nat} {shape : Shape r} (a : $K) (data : Tensor $K (Fin n))
      (xmap ymap : Layout shape h(n))
      (hinj : ymap.Injective) (hd : Disjoint xmap.range ymap.range) : Tensor $K (Fin n) :=
    match r, shape, xmap, ymap, hinj, hd with
    | .leaf, .leaf k, xmap, ymap, hinj, hd =>
      match xmap, ymap, hinj, hd with
      | ⟨⟨.leaf xo, .leaf (.leaf xs)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf ys)⟩, hy⟩, hinj, hd =>
        axpySelf₁ a data k xo xs yo ys hx hy hinj hd
    | .prod .leaf .leaf, .prod (.leaf k) (.leaf l), xmap, ymap, hinj, hd =>
      match xmap, ymap, hinj, hd with
      | ⟨⟨.leaf xo, .prod (.leaf (.leaf xs)) (.leaf (.leaf xt))⟩, hx⟩,
          ⟨⟨.leaf yo, .prod (.leaf (.leaf ys)) (.leaf (.leaf yt))⟩, hy⟩, hinj, hd =>
        axpySelf₂ a data k l xo xs xt yo ys yt hx hy hinj hd
    | _, _, xmap, ymap, hinj, hd => axpySelfAny a data xmap ymap hinj hd

  /-- `tensorGemv` for a matrix, with a factor of the destination. -/
  def gemv₁ {an xn yn : Nat} (conjA : Bool) (alpha : $K) (beta : $K) (A : Tensor $K (Fin an)) (x : Tensor $K (Fin xn))
      (y : Tensor $K (Fin yn)) (i j ao ai aj xo xj yo yi : Nat)
      (ha : Layout.InBounds (.prod (.leaf i) (.leaf j)) ao (.prod (.leaf (.leaf ai)) (.leaf (.leaf aj))) an)
      (hx : Layout.InBounds (.leaf j) xo (.leaf (.leaf xj)) xn) (hy : Layout.InBounds (.leaf i) yo (.leaf (.leaf yi)) yn)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin yn) :=
    ($base : TensorRingOps $Ks $K).tensorGemv conjA alpha (some beta) A (Layout.ofStrides ha) x (Layout.ofStrides hx) y
      (Layout.ofStrides hy) hinj

  /-- `tensorGemv` for a matrix, that overwrites its destination. -/
  def gemvSet₁ {an xn yn : Nat} (conjA : Bool) (alpha : $K) (A : Tensor $K (Fin an)) (x : Tensor $K (Fin xn))
      (y : Tensor $K (Fin yn)) (i j ao ai aj xo xj yo yi : Nat)
      (ha : Layout.InBounds (.prod (.leaf i) (.leaf j)) ao (.prod (.leaf (.leaf ai)) (.leaf (.leaf aj))) an)
      (hx : Layout.InBounds (.leaf j) xo (.leaf (.leaf xj)) xn) (hy : Layout.InBounds (.leaf i) yo (.leaf (.leaf yi)) yn)
      (hinj : (Layout.ofStrides hy).Injective) : Tensor $K (Fin yn) :=
    ($base : TensorRingOps $Ks $K).tensorGemv conjA alpha none A (Layout.ofStrides ha) x (Layout.ofStrides hx) y
      (Layout.ofStrides hy) hinj

  /-- `tensorGemv` for groups of axes of any rank. -/
  def gemvAny {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : $K)
      (beta : Option $K) (A : Tensor $K (Fin an)) (amap : Layout (.prod rows cols) h(an)) (x : Tensor $K (Fin xn))
      (xmap : Layout cols h(xn)) (y : Tensor $K (Fin yn)) (ymap : Layout rows h(yn)) (hinj : ymap.Injective) :
      Tensor $K (Fin yn) :=
    ($base : TensorRingOps $Ks $K).tensorGemv conjA alpha beta A amap x xmap y ymap hinj

  /-- **`tensorGemv`** at the scalar: the definition for the axes of the call. -/
  @[inline] def gemv {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : $K)
      (beta : Option $K) (A : Tensor $K (Fin an)) (amap : Layout (.prod rows cols) h(an)) (x : Tensor $K (Fin xn))
      (xmap : Layout cols h(xn)) (y : Tensor $K (Fin yn)) (ymap : Layout rows h(yn)) (hinj : ymap.Injective) :
      Tensor $K (Fin yn) :=
    match ra, rc, rows, cols, amap, xmap, ymap, hinj with
    | .leaf, .leaf, .leaf i, .leaf j, amap, xmap, ymap, hinj =>
      match amap, xmap, ymap, hinj with
      | ⟨⟨.leaf ao, .prod (.leaf (.leaf ai)) (.leaf (.leaf aj))⟩, ha⟩, ⟨⟨.leaf xo, .leaf (.leaf xj)⟩, hx⟩,
          ⟨⟨.leaf yo, .leaf (.leaf yi)⟩, hy⟩, hinj =>
        match beta with
        | some beta => gemv₁ conjA alpha beta A x y i j ao ai aj xo xj yo yi ha hx hy hinj
        | none => gemvSet₁ conjA alpha A x y i j ao ai aj xo xj yo yi ha hx hy hinj
    | _, _, _, _, amap, xmap, ymap, hinj => gemvAny conjA alpha beta A amap x xmap y ymap hinj

  /-- `tensorGemvNew` for a matrix. -/
  def gemvNew₁ {an xn : Nat} (conjA : Bool) (alpha : $K) (A : Tensor $K (Fin an)) (x : Tensor $K (Fin xn))
      (i j ao ai aj xo xj : Nat)
      (ha : Layout.InBounds (.prod (.leaf i) (.leaf j)) ao (.prod (.leaf (.leaf ai)) (.leaf (.leaf aj))) an)
      (hx : Layout.InBounds (.leaf j) xo (.leaf (.leaf xj)) xn) : Tensor $K (Fin (HTuple.leaf i).numel) :=
    ($base : TensorRingOps $Ks $K).tensorGemvNew (rows := .leaf i) (cols := .leaf j) conjA alpha A (Layout.ofStrides ha) x
      (Layout.ofStrides hx)

  /-- `tensorGemvNew` for groups of axes of any rank. -/
  def gemvNewAny {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : $K)
      (A : Tensor $K (Fin an)) (amap : Layout (.prod rows cols) h(an)) (x : Tensor $K (Fin xn))
      (xmap : Layout cols h(xn)) : Tensor $K (Fin rows.numel) :=
    ($base : TensorRingOps $Ks $K).tensorGemvNew conjA alpha A amap x xmap

  /-- **`tensorGemvNew`** at the scalar: the definition for the axes of the call. -/
  @[inline] def gemvNew {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc} (conjA : Bool) (alpha : $K)
      (A : Tensor $K (Fin an)) (amap : Layout (.prod rows cols) h(an)) (x : Tensor $K (Fin xn))
      (xmap : Layout cols h(xn)) : Tensor $K (Fin rows.numel) :=
    match ra, rc, rows, cols, amap, xmap with
    | .leaf, .leaf, .leaf i, .leaf j, amap, xmap =>
      match amap, xmap with
      | ⟨⟨.leaf ao, .prod (.leaf (.leaf ai)) (.leaf (.leaf aj))⟩, ha⟩, ⟨⟨.leaf xo, .leaf (.leaf xj)⟩, hx⟩ =>
        gemvNew₁ conjA alpha A x i j ao ai aj xo xj ha hx
    | _, _, _, _, amap, xmap => gemvNewAny conjA alpha A amap x xmap

  /-- `tensorGer` for a matrix. -/
  def ger₁ {an xn yn : Nat} (alpha : $K) (x : Tensor $K (Fin xn)) (y : Tensor $K (Fin yn)) (A : Tensor $K (Fin an))
      (i j xo xi yo yj ao ai aj : Nat) (hx : Layout.InBounds (.leaf i) xo (.leaf (.leaf xi)) xn)
      (hy : Layout.InBounds (.leaf j) yo (.leaf (.leaf yj)) yn)
      (ha : Layout.InBounds (.prod (.leaf i) (.leaf j)) ao (.prod (.leaf (.leaf ai)) (.leaf (.leaf aj))) an)
      (hinj : (Layout.ofStrides ha).Injective) : Tensor $K (Fin an) :=
    ($base : TensorRingOps $Ks $K).tensorGer alpha x (Layout.ofStrides hx) y (Layout.ofStrides hy) A (Layout.ofStrides ha)
    hinj

  /-- `tensorGer` for groups of axes of any rank. -/
  def gerAny {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} (alpha : $K) (x : Tensor $K (Fin xn))
      (xmap : Layout rows h(xn)) (y : Tensor $K (Fin yn)) (ymap : Layout cols h(yn)) (A : Tensor $K (Fin an))
      (amap : Layout (.prod rows cols) h(an)) (hinj : amap.Injective) : Tensor $K (Fin an) :=
    ($base : TensorRingOps $Ks $K).tensorGer alpha x xmap y ymap A amap hinj

  /-- **`tensorGer`** at the scalar: the definition for the axes of the call. -/
  @[inline] def ger {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} (alpha : $K) (x : Tensor $K (Fin xn))
      (xmap : Layout rows h(xn)) (y : Tensor $K (Fin yn)) (ymap : Layout cols h(yn)) (A : Tensor $K (Fin an))
      (amap : Layout (.prod rows cols) h(an)) (hinj : amap.Injective) : Tensor $K (Fin an) :=
    match rr, rc, rows, cols, xmap, ymap, amap, hinj with
    | .leaf, .leaf, .leaf i, .leaf j, xmap, ymap, amap, hinj =>
      match xmap, ymap, amap, hinj with
      | ⟨⟨.leaf xo, .leaf (.leaf xi)⟩, hx⟩, ⟨⟨.leaf yo, .leaf (.leaf yj)⟩, hy⟩,
          ⟨⟨.leaf ao, .prod (.leaf (.leaf ai)) (.leaf (.leaf aj))⟩, ha⟩, hinj =>
        ger₁ alpha x y A i j xo xi yo yj ao ai aj hx hy ha hinj
    | _, _, _, _, xmap, ymap, amap, hinj => gerAny alpha x xmap y ymap A amap hinj

  /-- `tensorGemm` for one pair of matrices, with a factor of the destination. -/
  def gemm₁ {an bn cn : Nat} (conjA conjB : Bool) (alpha : $K) (beta : $K) (A : Tensor $K (Fin an))
      (B : Tensor $K (Fin bn)) (C : Tensor $K (Fin cn)) (i j k ao ai ak bo bk bj co ci cj : Nat)
      (ha : Layout.InBounds (.prod .unit (.prod (.leaf i) (.leaf k))) ao
      (.prod .unit (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))) an)
      (hb : Layout.InBounds (.prod .unit (.prod (.leaf k) (.leaf j))) bo
      (.prod .unit (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))) bn)
      (hc : Layout.InBounds (.prod .unit (.prod (.leaf i) (.leaf j))) co
      (.prod .unit (.prod (.leaf (.leaf ci)) (.leaf (.leaf cj)))) cn)
      (hinj : (Layout.ofStrides hc).Injective) : Tensor $K (Fin cn) :=
    ($base : TensorRingOps $Ks $K).tensorGemm (bs := .unit) (is := .leaf i) (js := .leaf j) (ks := .leaf k) conjA conjB alpha
      (some beta) A (Layout.ofStrides ha) B (Layout.ofStrides hb) C (Layout.ofStrides hc) hinj

  /-- `tensorGemm` for one pair of matrices, that overwrites its destination. -/
  def gemmSet₁ {an bn cn : Nat} (conjA conjB : Bool) (alpha : $K) (A : Tensor $K (Fin an))
      (B : Tensor $K (Fin bn)) (C : Tensor $K (Fin cn)) (i j k ao ai ak bo bk bj co ci cj : Nat)
      (ha : Layout.InBounds (.prod .unit (.prod (.leaf i) (.leaf k))) ao
      (.prod .unit (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))) an)
      (hb : Layout.InBounds (.prod .unit (.prod (.leaf k) (.leaf j))) bo
      (.prod .unit (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))) bn)
      (hc : Layout.InBounds (.prod .unit (.prod (.leaf i) (.leaf j))) co
      (.prod .unit (.prod (.leaf (.leaf ci)) (.leaf (.leaf cj)))) cn)
      (hinj : (Layout.ofStrides hc).Injective) : Tensor $K (Fin cn) :=
    ($base : TensorRingOps $Ks $K).tensorGemm (bs := .unit) (is := .leaf i) (js := .leaf j) (ks := .leaf k) conjA conjB alpha
      none A (Layout.ofStrides ha) B (Layout.ofStrides hb) C (Layout.ofStrides hc) hinj

  /-- `tensorGemmNew` for one pair of matrices. -/
  def gemmNew₁ {an bn : Nat} (conjA conjB : Bool) (alpha : $K) (A : Tensor $K (Fin an)) (B : Tensor $K (Fin bn))
      (i j k ao ai ak bo bk bj : Nat)
      (ha : Layout.InBounds (.prod .unit (.prod (.leaf i) (.leaf k))) ao
      (.prod .unit (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))) an)
      (hb : Layout.InBounds (.prod .unit (.prod (.leaf k) (.leaf j))) bo
      (.prod .unit (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))) bn) :
      Tensor $K (Fin (HTuple.prod (.unit) (.prod (.leaf i) (.leaf j))).numel) :=
    ($base : TensorRingOps $Ks $K).tensorGemmNew (bs := .unit) (is := .leaf i) (js := .leaf j) (ks := .leaf k) conjA conjB
    alpha
      A (Layout.ofStrides ha) B (Layout.ofStrides hb)

  /-- `tensorGemm` for a batch of matrices along one axis, with a factor of the destination. -/
  def gemm₁B {an bn cn : Nat} (conjA conjB : Bool) (alpha : $K) (beta : $K) (A : Tensor $K (Fin an))
      (B : Tensor $K (Fin bn)) (C : Tensor $K (Fin cn)) (b i j k ao ab ai ak bo bb bk bj co cb ci cj : Nat)
      (ha : Layout.InBounds (.prod (.leaf b) (.prod (.leaf i) (.leaf k))) ao
      (.prod (.leaf (.leaf ab)) (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))) an)
      (hb : Layout.InBounds (.prod (.leaf b) (.prod (.leaf k) (.leaf j))) bo
      (.prod (.leaf (.leaf bb)) (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))) bn)
      (hc : Layout.InBounds (.prod (.leaf b) (.prod (.leaf i) (.leaf j))) co
      (.prod (.leaf (.leaf cb)) (.prod (.leaf (.leaf ci)) (.leaf (.leaf cj)))) cn)
      (hinj : (Layout.ofStrides hc).Injective) : Tensor $K (Fin cn) :=
    ($base : TensorRingOps $Ks $K).tensorGemm (bs := .leaf b) (is := .leaf i) (js := .leaf j) (ks := .leaf k) conjA conjB
    alpha
      (some beta) A (Layout.ofStrides ha) B (Layout.ofStrides hb) C (Layout.ofStrides hc) hinj

  /-- `tensorGemm` for a batch of matrices along one axis, that overwrites its destination. -/
  def gemmSet₁B {an bn cn : Nat} (conjA conjB : Bool) (alpha : $K) (A : Tensor $K (Fin an))
      (B : Tensor $K (Fin bn)) (C : Tensor $K (Fin cn)) (b i j k ao ab ai ak bo bb bk bj co cb ci cj : Nat)
      (ha : Layout.InBounds (.prod (.leaf b) (.prod (.leaf i) (.leaf k))) ao
      (.prod (.leaf (.leaf ab)) (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))) an)
      (hb : Layout.InBounds (.prod (.leaf b) (.prod (.leaf k) (.leaf j))) bo
      (.prod (.leaf (.leaf bb)) (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))) bn)
      (hc : Layout.InBounds (.prod (.leaf b) (.prod (.leaf i) (.leaf j))) co
      (.prod (.leaf (.leaf cb)) (.prod (.leaf (.leaf ci)) (.leaf (.leaf cj)))) cn)
      (hinj : (Layout.ofStrides hc).Injective) : Tensor $K (Fin cn) :=
    ($base : TensorRingOps $Ks $K).tensorGemm (bs := .leaf b) (is := .leaf i) (js := .leaf j) (ks := .leaf k) conjA conjB
    alpha
      none A (Layout.ofStrides ha) B (Layout.ofStrides hb) C (Layout.ofStrides hc) hinj

  /-- `tensorGemmNew` for a batch of matrices along one axis. -/
  def gemmNew₁B {an bn : Nat} (conjA conjB : Bool) (alpha : $K) (A : Tensor $K (Fin an)) (B : Tensor $K (Fin bn))
      (b i j k ao ab ai ak bo bb bk bj : Nat)
      (ha : Layout.InBounds (.prod (.leaf b) (.prod (.leaf i) (.leaf k))) ao
      (.prod (.leaf (.leaf ab)) (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))) an)
      (hb : Layout.InBounds (.prod (.leaf b) (.prod (.leaf k) (.leaf j))) bo
      (.prod (.leaf (.leaf bb)) (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))) bn) :
      Tensor $K (Fin (HTuple.prod (.leaf b) (.prod (.leaf i) (.leaf j))).numel) :=
    ($base : TensorRingOps $Ks $K).tensorGemmNew (bs := .leaf b) (is := .leaf i) (js := .leaf j) (ks := .leaf k) conjA conjB
    alpha
      A (Layout.ofStrides ha) B (Layout.ofStrides hb)

  /-- `tensorGemm` for groups of axes of any rank. -/
  def gemmAny {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
      (conjA conjB : Bool) (alpha : $K) (beta : Option $K) (A : Tensor $K (Fin an))
      (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor $K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
      (C : Tensor $K (Fin cn)) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hinj : cmap.Injective) : Tensor $K (Fin cn) :=
    ($base : TensorRingOps $Ks $K).tensorGemm conjA conjB alpha beta A amap B bmap C cmap hinj

  /-- **`tensorGemm`** at the scalar: the definition for the axes of the call. -/
  @[inline] def gemm {an bn cn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
      (conjA conjB : Bool) (alpha : $K) (beta : Option $K) (A : Tensor $K (Fin an))
      (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : Tensor $K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
      (C : Tensor $K (Fin cn)) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hinj : cmap.Injective) : Tensor $K (Fin cn) :=
    match rb, ri, rj, rk, bs, is, js, ks, amap, bmap, cmap, hinj with
    | .unit, .leaf, .leaf, .leaf, .unit, .leaf i, .leaf j, .leaf k, amap, bmap, cmap, hinj =>
      match amap, bmap, cmap, hinj with
      | ⟨⟨.leaf ao, .prod .unit (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))⟩, ha⟩,
          ⟨⟨.leaf bo, .prod .unit (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))⟩, hb⟩,
          ⟨⟨.leaf co, .prod .unit (.prod (.leaf (.leaf ci)) (.leaf (.leaf cj)))⟩, hc⟩, hinj =>
        match beta with
        | some beta => gemm₁ conjA conjB alpha beta A B C i j k ao ai ak bo bk bj co ci cj ha hb hc hinj
        | none => gemmSet₁ conjA conjB alpha A B C i j k ao ai ak bo bk bj co ci cj ha hb hc hinj
    | .leaf, .leaf, .leaf, .leaf, .leaf b, .leaf i, .leaf j, .leaf k, amap, bmap, cmap, hinj =>
      match amap, bmap, cmap, hinj with
      | ⟨⟨.leaf ao, .prod (.leaf (.leaf ab)) (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))⟩, ha⟩,
          ⟨⟨.leaf bo, .prod (.leaf (.leaf bb)) (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))⟩, hb⟩,
          ⟨⟨.leaf co, .prod (.leaf (.leaf cb)) (.prod (.leaf (.leaf ci)) (.leaf (.leaf cj)))⟩, hc⟩, hinj =>
        match beta with
        | some beta => gemm₁B conjA conjB alpha beta A B C b i j k ao ab ai ak bo bb bk bj co cb ci cj ha hb hc hinj
        | none => gemmSet₁B conjA conjB alpha A B C b i j k ao ab ai ak bo bb bk bj co cb ci cj ha hb hc hinj
    | _, _, _, _, _, _, _, _, amap, bmap, cmap, hinj => gemmAny conjA conjB alpha beta A amap B bmap C cmap hinj

  /-- `tensorGemmNew` for groups of axes of any rank. -/
  def gemmNewAny {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
      (conjA conjB : Bool) (alpha : $K) (A : Tensor $K (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an))
      (B : Tensor $K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
      Tensor $K (Fin (bs.prod (is.prod js)).numel) :=
    ($base : TensorRingOps $Ks $K).tensorGemmNew conjA conjB alpha A amap B bmap

  /-- **`tensorGemmNew`** at the scalar: the definition for the axes of the call. -/
  @[inline] def gemmNew {an bn : Nat} {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
      (conjA conjB : Bool) (alpha : $K) (A : Tensor $K (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an))
      (B : Tensor $K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
      Tensor $K (Fin (bs.prod (is.prod js)).numel) :=
    match rb, ri, rj, rk, bs, is, js, ks, amap, bmap with
    | .unit, .leaf, .leaf, .leaf, .unit, .leaf i, .leaf j, .leaf k, amap, bmap =>
      match amap, bmap with
      | ⟨⟨.leaf ao, .prod .unit (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))⟩, ha⟩,
          ⟨⟨.leaf bo, .prod .unit (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))⟩, hb⟩ =>
        gemmNew₁ conjA conjB alpha A B i j k ao ai ak bo bk bj ha hb
    | .leaf, .leaf, .leaf, .leaf, .leaf b, .leaf i, .leaf j, .leaf k, amap, bmap =>
      match amap, bmap with
      | ⟨⟨.leaf ao, .prod (.leaf (.leaf ab)) (.prod (.leaf (.leaf ai)) (.leaf (.leaf ak)))⟩, ha⟩,
          ⟨⟨.leaf bo, .prod (.leaf (.leaf bb)) (.prod (.leaf (.leaf bk)) (.leaf (.leaf bj)))⟩, hb⟩ =>
        gemmNew₁B conjA conjB alpha A B b i j k ao ab ai ak bo bb bk bj ha hb
    | _, _, _, _, _, _, _, _, amap, bmap => gemmNewAny conjA conjB alpha A amap B bmap

  /-- **The loops of the scalar**, every method a definition of its own. Not an instance. -/
  @[instance_reducible, inline] def ops : TensorRingOps $Ks $K where
    tensorSum := sum
    tensorAxpy := axpy
    tensorAxpySelf := axpySelf
    tensorScal := scal
    tensorDot := dot
    tensorMul := mul
    tensorGemv := gemv
    tensorGer := ger
    tensorGemm := gemm
    tensorGemvNew := gemvNew
    tensorGemmNew := gemmNew
)

end NumLean
