/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.TensorAlgebra
public import NumLean.Interface.TensorAlgebraLemmas
public import NumLean.Interface.Host.Internal.StridedTensorType
public import NumLean.Interface.Host.Internal.LayoutWalk

/-!
# Run-time bodies of the generic `TensorRingOps` instance

`unsafe` `USize` loops over `ArrayType.uget`/`uset`, attached with `@[implemented_by]` to the
logical definitions in `NumLean/Interface/Host/Internal/TensorAlgebra.lean`; they are written once
for every storage. Every `…Impl` wrapper is attached by `@[implemented_by]` and reads its layouts
as described below. The wrappers that return a tensor wrap the updated storage by `tensorOfData`,
which trusts that the size of the destination is kept:

* Offsets and strides are `USize`; bounds are `lcProof` (the layouts are in bounds, and arrays
  have fewer than `USize.size` elements at run time).
* The last axis is a count-down loop advancing the offsets by their strides (`…Strided`). The
  axes before it are run by `Tensor.walk1`/`walk2`
  (`NumLean/Interface/Host/Internal/LayoutWalk.lean`), which read the shape and the strides straight from the
  layout's `HTuple`s: one axis is the strided kernel alone, two axes are one loop around it, and more axes are
  read into a list once. The matrix operations nest the walks of their groups (`walkGroup2`, `walkGroup3`), and the body of
  each is a function literal: `tensorGemv` walks the row group (`entriesStrided`) and, per row, the column group;
  `tensorGer` the rows (`rowsStrided`) and, per row, the columns; `tensorGemm` the batch group over the three layouts
  (`batchStrided`, outermost), per batch entry the rows (`rowsStrided`), per row the columns (`entriesStrided`) and per
  entry the `k` group. The axes of every group are read before the first loop.
* The batch group of `tensorGemm` is the first factor of the three layouts; a rank-0 batch
  (`.unit`) is one entry, and an operand shared by the batch has batch stride `0`.
* The flags of `tensorGemv`/`tensorGemm` are resolved once per call, before any loop starts.
  `conjA`, `conjB` become the operand maps `opA opB : K → K` (`fun a => a` or `star`) through the
  `@[macro_inline]` `gemvDispatch`/`gemmDispatch`, and `beta` becomes the entry store
  `store : Ks → USize → K → Ks` through `gemvWithBeta`/`gemmWithBeta`: `uset y i (s + β * uget y i)`
  for `some β`, `uset y i s` for `none`, which does not read the destination. The loops are
  `gemvRun`/`gemmRun`, with the maps and the store as specialization arguments, so each combination
  has its own loops, with no branch on a flag and no closure call per element.
* The whole-tensor operations (`x + y`, `x - y`, `a • x`, `Axpy.axpy`, `dot`/`inner`,
  `Tensor/Algebra/Ops.lean`) flatten both operands to the rank-1 `Layout.id`, so a call is one call of the
  strided `USize` kernel and builds no heap object.
* The fresh outputs (`tensorGemvNew`, `tensorGemmNew`) run the same loops with `store := push` on
  an array allocated once with its final capacity, so they have no fill pass and do not read the
  destination.
* The walks have the order of the logical `for_all` loops (outer axes first, the last leaf
  innermost), so reductions add in the same order and give the same floating-point results.
* Each element is combined exactly as in the `Vector` specification (`yᵢ + a * xᵢ`, `acc + star xᵢ
  * yᵢ`, `alpha * acc + β * cᵢⱼ` with `acc` folded left from `0` over `opA a * opB b`, …), so the
  results are bit-identical to it. Scalar constants (the `0` of the accumulators, `alpha`, `β`,
  `alpha * xᵢ` of `tensorGer`) are computed by the wrappers or per row and passed in, never written
  as literals inside the loops.
* Everything is `@[specialize]` (loops) or `@[inline]` (wrappers), so at a concrete storage the
  element access is its inline `uget`/`uset` and the arithmetic its scalar operations.
-/

@[expose] public section

namespace NumLean

namespace ArrayType

open Tensor

set_option backward.do.legacy false

section Loops

variable {Ks : Type} {K : Type} [ArrayType Ks K] [RingOps K]

/-! ### Reductions -/

/-- `acc + xs[idx] + xs[idx + stride] + …` (`count` terms, left to right). -/
@[specialize] unsafe def sumStrided (xs : Ks) (idx stride count : USize) (acc : K) : K :=
  if count == 0 then
    acc
  else
    sumStrided xs (idx + stride) stride (count - 1) (acc + ArrayType.uget xs idx lcProof)

/-- `acc + star xs[xIdx] * ys[yIdx] + …` (`count` terms, left to right). -/
@[specialize] unsafe def dotStrided [Star K] (xs : Ks) (xIdx xStride : USize)
    (ys : Ks) (yIdx yStride : USize) (count : USize) (acc : K) : K :=
  if count == 0 then
    acc
  else
    dotStrided xs (xIdx + xStride) xStride ys (yIdx + yStride) yStride (count - 1)
      (acc + star (ArrayType.uget xs xIdx lcProof) * ArrayType.uget ys yIdx lcProof)

/-- `acc + opA as[aIdx] * opB xs[xIdx] + …` (`count` terms, left to right): the inner sums of
`tensorGemv` and `tensorGemm`. `opA`/`opB` are the operand maps chosen by the conjugation flags
(`fun a => a` or `star`); they are specialization arguments, so at a call with literal maps the loop
has no closure call. -/
@[specialize] unsafe def mulAddStrided (opA opB : K → K) (as : Ks) (aIdx aStride : USize)
    (xs : Ks) (xIdx xStride : USize) (count : USize) (acc : K) : K :=
  if count == 0 then
    acc
  else
    mulAddStrided opA opB as (aIdx + aStride) aStride xs (xIdx + xStride) xStride (count - 1)
      (acc + opA (ArrayType.uget as aIdx lcProof) * opB (ArrayType.uget xs xIdx lcProof))

/-! ### Element-wise updates -/

/-- `ys[yIdx] := ys[yIdx] + a * xs[xIdx]` for `count` strided pairs. -/
@[specialize] unsafe def axpyStrided (a : K) (xs : Ks) (xIdx xStride : USize)
    (ys : Ks) (yIdx yStride : USize) (count : USize) : Ks :=
  if count == 0 then
    ys
  else
    let y := ArrayType.uget ys yIdx lcProof + a * ArrayType.uget xs xIdx lcProof
    axpyStrided a xs (xIdx + xStride) xStride (ArrayType.uset ys yIdx y lcProof)
      (yIdx + yStride) yStride (count - 1)

/-- `data[dstIdx] := data[dstIdx] + a * data[srcIdx]` for `count` strided pairs (the source and
destination elements are disjoint, so reading the updated `data` reads the original sources). -/
@[specialize] unsafe def axpySelfStrided (a : K) (data : Ks)
    (srcIdx srcStride dstIdx dstStride : USize) (count : USize) : Ks :=
  if count == 0 then
    data
  else
    let y := ArrayType.uget data dstIdx lcProof + a * ArrayType.uget data srcIdx lcProof
    axpySelfStrided a (ArrayType.uset data dstIdx y lcProof) (srcIdx + srcStride) srcStride
      (dstIdx + dstStride) dstStride (count - 1)

/-- `xs[idx] := a * xs[idx]` for `count` strided elements. -/
@[specialize] unsafe def scalStrided (a : K) (xs : Ks) (idx stride count : USize) : Ks :=
  if count == 0 then
    xs
  else
    let x := a * ArrayType.uget xs idx lcProof
    scalStrided a (ArrayType.uset xs idx x lcProof) (idx + stride) stride (count - 1)

/-- `ys[yIdx] := ys[yIdx] * xs[xIdx]` for `count` strided pairs. -/
@[specialize] unsafe def mulStrided (xs : Ks) (xIdx xStride : USize)
    (ys : Ks) (yIdx yStride : USize) (count : USize) : Ks :=
  if count == 0 then
    ys
  else
    let y := ArrayType.uget ys yIdx lcProof * ArrayType.uget xs xIdx lcProof
    mulStrided xs (xIdx + xStride) xStride (ArrayType.uset ys yIdx y lcProof)
      (yIdx + yStride) yStride (count - 1)

/-! ### Matrix kernels

Three loops over the last axis of a group, whose bodies are functions of the offsets: `entriesStrided` over the
entries of a destination, `rowsStrided` over two layouts and `batchStrided` over three. The wrappers nest them: the
body of a loop is the walk over the next group (`walkGroup2`, `mulAddWalk`), written as a function literal at the
call, so that the loops are specialized for it. The offsets that do not change in the loop and the numbers of the group
are captured by the body.

The operand maps `opA opB` and the entry store `store`, which writes the value `s = alpha * acc` of
an entry into the destination, are specialization arguments too (see the module docstring). -/

/-- `acc + ∑ opA as[a] * opB xs[x]` over a group of axes (of the profile `r`) through two layouts, outer axes first: the
inner sums of `tensorGemv` and `tensorGemm`. -/
@[inline] unsafe def mulAddWalk (opA opB : K → K) (r : Rank) (group : WalkGroup) (as : Ks) (aOff : USize)
    (xs : Ks) (xOff : USize) (acc : K) : K :=
  walkGroup2 (fun aIdx aStride xIdx xStride count acc =>
      mulAddStrided opA opB as aIdx aStride xs xIdx xStride count acc)
    r group aOff xOff acc

/-- `count` entries of a product along the last axis of the destination: `y := store y yIdx (alpha * entry idx)`,
where `entry idx` is the inner sum at the offset `idx` of the operand that moves with the destination. The rows of
`tensorGemv`, the columns of one row of `tensorGemm`. -/
@[specialize] unsafe def entriesStrided (entry : USize → K) (store : Ks → USize → K → Ks) (alpha : K)
    (idx stride : USize) (y : Ks) (yIdx yStride : USize) (count : USize) : Ks :=
  if count == 0 then
    y
  else
    let acc := entry idx
    entriesStrided entry store alpha (idx + stride) stride (store y yIdx (alpha * acc)) (yIdx + yStride) yStride (count - 1)

/-- `count` rows along the last row axis: `y := row idx yIdx y`, both offsets advancing by their strides. The rows of
`tensorGer` and of one batch entry of `tensorGemm`. -/
@[specialize] unsafe def rowsStrided (row : USize → USize → Ks → Ks) (idx stride : USize) (y : Ks) (yIdx yStride : USize)
    (count : USize) : Ks :=
  if count == 0 then
    y
  else
    let y := row idx yIdx y
    rowsStrided row (idx + stride) stride y (yIdx + yStride) yStride (count - 1)

/-- `count` batch entries of `tensorGemm` along the last batch axis: `C := entry aIdx bIdx cIdx C`, the offsets of `A`, `B` and
`C` advancing by their batch strides (`0` for an operand shared by the batch). -/
@[specialize] unsafe def batchStrided (entry : USize → USize → USize → Ks → Ks) (aIdx aStride bIdx bStride : USize)
    (C : Ks) (cIdx cStride : USize) (count : USize) : Ks :=
  if count == 0 then
    C
  else
    let C := entry aIdx bIdx cIdx C
    batchStrided entry (aIdx + aStride) aStride (bIdx + bStride) bStride C (cIdx + cStride) cStride (count - 1)

end Loops

/-! ### Matrix products with resolved flags

`gemvRun`/`gemmRun` run the loops for given operand maps and entry store, on the destination
storage `yData`/`cData` with its layout; `gemvWithBeta`/`gemmWithBeta` resolve `beta` into the store.
Both are `@[inline]`. -/

section Products

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K]

/-- The loops of `tensorGemv` for the operand map `opA` and the entry store `store`, on the
destination storage `yData` with the offset `yOff` and the strides `yStrides`. -/
@[inline] unsafe def gemvRun {an xn : Nat} {ra rc : Rank} {rows : Shape ra} {cols : Shape rc}
    (opA : K → K) (store : Ks → USize → K → Ks) (alpha : K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (yData : Ks) (yOff : USize) (yStrides : HTuple (HTuple Nat .leaf) ra) : Ks :=
  let zero : K := 0
  let xOff := xmap.offsetUSize
  let colGroup := WalkGroup.ofShape rc cols amap.stride.snd xmap.stride xmap.stride
  let rowGroup := WalkGroup.ofShape ra rows amap.stride.fst yStrides yStrides
  walkGroup2
    (fun aIdx aRowStride yIdx yStride count yData =>
      entriesStrided (fun aIdx => mulAddWalk opA (fun b => b) rc colGroup A.data aIdx x.data xOff zero)
        store alpha aIdx aRowStride yData yIdx yStride count)
    ra rowGroup amap.offsetUSize yOff yData

/-- `gemvRun` with the entry store resolved from `beta`. -/
@[inline] unsafe def gemvWithBeta {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (opA : K → K) (alpha : K) (beta : Option K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (yData : Ks) (ymap : Layout rows h(yn)) : Ks :=
  match beta with
  | some β =>
    gemvRun opA (fun y i s => ArrayType.uset y i (s + β * ArrayType.uget y i lcProof) lcProof)
      alpha A amap x xmap yData ymap.offsetUSize ymap.stride
  | none =>
    gemvRun opA (fun y i s => ArrayType.uset y i s lcProof) alpha A amap x xmap yData ymap.offsetUSize ymap.stride

/-- The loops of `tensorGemm` for the operand maps `opA`, `opB` and the entry store `store`, on the
destination storage `cData` with the offset `cOff` and the strides `cBStrides`, `cIStrides`, `cJStrides` of its groups: the
batch group `bs` (the first factor of the layouts), then the rows `is`, the columns `js` and, for an entry, the sum over
`ks`. A rank-0 batch is one entry. -/
@[inline] unsafe def gemmRun {an bn : Nat} {rb ri rj rk : Rank}
    {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    (opA opB : K → K) (store : Ks → USize → K → Ks) (alpha : K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an))
    (B : Tensor K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (cData : Ks) (cOff : USize) (cBStrides : HTuple (HTuple Nat .leaf) rb) (cIStrides : HTuple (HTuple Nat .leaf) ri)
    (cJStrides : HTuple (HTuple Nat .leaf) rj) : Ks :=
  let zero : K := 0
  let bGroup := WalkGroup.ofShape rb bs amap.stride.fst bmap.stride.fst cBStrides
  let iGroup := WalkGroup.ofShape ri is amap.stride.snd.fst cIStrides cIStrides
  let jGroup := WalkGroup.ofShape rj js bmap.stride.snd.snd cJStrides cJStrides
  let kGroup := WalkGroup.ofShape rk ks amap.stride.snd.snd bmap.stride.snd.fst bmap.stride.snd.fst
  walkGroup3
    (fun aIdx aStride bIdx bStride cIdx cStride count cData =>
      batchStrided (fun aOff bOff cOff cData =>
          walkGroup2 (fun aIdx aIStride cIdx cIStride count cData =>
              rowsStrided (fun aIdx cIdx cData =>
                  walkGroup2 (fun bIdx bJStride cIdx cJStride count cData =>
                      entriesStrided (fun bIdx => mulAddWalk opA opB rk kGroup A.data aIdx B.data bIdx zero)
                        store alpha bIdx bJStride cData cIdx cJStride count)
                    rj jGroup bOff cIdx cData)
                aIdx aIStride cData cIdx cIStride count)
            ri iGroup aOff cOff cData)
        aIdx aStride bIdx bStride cData cIdx cStride count)
    rb bGroup amap.offsetUSize bmap.offsetUSize cOff cData

/-- `gemmRun` with the entry store resolved from `beta`. -/
@[inline] unsafe def gemmWithBeta {an bn cn : Nat} {rb ri rj rk : Rank}
    {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    (opA opB : K → K) (alpha : K) (beta : Option K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an))
    (B : Tensor K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (cData : Ks) (cmap : Layout (.prod bs (.prod is js)) h(cn)) : Ks :=
  match beta with
  | some β =>
    gemmRun opA opB
      (fun c i s => ArrayType.uset c i (s + β * ArrayType.uget c i lcProof) lcProof)
      alpha A amap B bmap cData cmap.offsetUSize cmap.stride.fst cmap.stride.snd.fst cmap.stride.snd.snd
  | none =>
    gemmRun opA opB (fun c i s => ArrayType.uset c i s lcProof)
      alpha A amap B bmap cData cmap.offsetUSize cmap.stride.fst cmap.stride.snd.fst cmap.stride.snd.snd

end Products

/-! ### Wrappers with the signatures of the logical definitions -/

section Wrappers

variable {Ks : Type} {K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K] [Star K]

/-- The flag of a conjugated operand, resolved once per call: `k` is run with the operand map
`fun a => a` (`conjA = false`) or `star` (`conjA = true`). `@[macro_inline]`, so that with a literal
`k` each branch reaches the loops with a literal map, which `gemvRun` specialises on. (With
`@[inline]` the compiler keeps `k` as a local function used in several branches, calls it through a
closure, and the loops lose their specialisation: 20-60 times slower.) -/
@[macro_inline] unsafe def gemvDispatch (conjA : Bool) (k : (K → K) → Ks) : Ks :=
  match conjA with
  | false => k (fun a => a)
  | true => k star

/-- `gemvDispatch` for the two operands of a product: `k` is run with the operand maps of the four
flag pairs, `fun a => a` or `star` for each. -/
@[macro_inline] unsafe def gemmDispatch (conjA conjB : Bool) (k : (K → K) → (K → K) → Ks) :
    Ks :=
  match conjA, conjB with
  | false, false => k (fun a => a) (fun b => b)
  | false, true => k (fun a => a) star
  | true, false => k star (fun b => b)
  | true, true => k star star

/-- Run-time body of `ArrayType.tensorSum` (sum of the elements of a layout). -/
@[inline] unsafe def tensorSumImpl {r : Rank} {n : Nat} {shape : Shape r}
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n)) : K :=
  walk1 (fun off stride count acc => sumStrided xs.data off stride count acc)
    r shape xmap.stride xmap.offsetUSize 0

/-- Run-time body of `ArrayType.tensorAxpy` (`y + a • x` through two layouts). `tensorOfData`
trusts that the size of `ys` is kept. -/
@[inline] unsafe def tensorAxpyImpl {r : Rank} {m n : Nat} {shape : Shape r} (a : K)
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m))
    (_hymap : ymap.Injective) : Tensor K (Fin m) :=
  tensorOfData <| walk2
    (fun xIdx xStride yIdx yStride count yData =>
      axpyStrided a xs.data xIdx xStride yData yIdx yStride count)
    r shape xmap.stride ymap.stride xmap.offsetUSize ymap.offsetUSize
    ys.data

/-- Run-time body of `ArrayType.tensorAxpySelf` (axpy within one storage). `tensorOfData` trusts
that the size is kept; the disjointness hypothesis makes the in-place updates agree with the logical
function. -/
@[inline] unsafe def tensorAxpySelfImpl {r : Rank} {n : Nat} {shape : Shape r} (a : K)
    (data : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dstMap : Layout shape h(n))
    (_hdst : dstMap.Injective) (_h : Disjoint srcMap.range dstMap.range) : Tensor K (Fin n) :=
  tensorOfData <| walk2
    (fun srcIdx srcStride dstIdx dstStride count buf =>
      axpySelfStrided a buf srcIdx srcStride dstIdx dstStride count)
    r shape srcMap.stride dstMap.stride srcMap.offsetUSize
    dstMap.offsetUSize data.data

/-- Run-time body of `ArrayType.tensorScal` (scaling through a layout). `tensorOfData` trusts that
the size is kept. -/
@[inline] unsafe def tensorScalImpl {r : Rank} {n : Nat} {shape : Shape r} (a : K)
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (_hxmap : xmap.Injective) : Tensor K (Fin n) :=
  tensorOfData <| walk1 (fun idx stride count xData => scalStrided a xData idx stride count)
    r shape xmap.stride xmap.offsetUSize xs.data

/-- Run-time body of `ArrayType.tensorDot` (inner product of two layouts). -/
@[inline] unsafe def tensorDotImpl {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m)) : K :=
  walk2
    (fun xIdx xStride yIdx yStride count acc =>
      dotStrided xs.data xIdx xStride ys.data yIdx yStride count acc)
    r shape xmap.stride ymap.stride xmap.offsetUSize ymap.offsetUSize 0

/-- Run-time body of `ArrayType.tensorMul` (pointwise product into the layout of `ys`).
`tensorOfData` trusts that the size of `ys` is kept. -/
@[inline] unsafe def tensorMulImpl {r : Rank} {m n : Nat} {shape : Shape r}
    (xs : Tensor K (Fin n)) (xmap : Layout shape h(n))
    (ys : Tensor K (Fin m)) (ymap : Layout shape h(m))
    (_hymap : ymap.Injective) : Tensor K (Fin m) :=
  tensorOfData <| walk2
    (fun xIdx xStride yIdx yStride count yData =>
      mulStrided xs.data xIdx xStride yData yIdx yStride count)
    r shape xmap.stride ymap.stride xmap.offsetUSize ymap.offsetUSize
    ys.data

/-- Run-time body of `ArrayType.tensorGemv` (`y ← alpha * op(A) x + beta * y`, `op(A)` conjugated
when `conjA`), through `gemvDispatch` and `gemvWithBeta`. `tensorOfData` trusts that the size of `y`
is kept. -/
@[inline] unsafe def tensorGemvImpl {an xn yn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (conjA : Bool) (alpha : K) (beta : Option K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn))
    (y : Tensor K (Fin yn)) (ymap : Layout rows h(yn))
    (_hymap : ymap.Injective) : Tensor K (Fin yn) :=
  tensorOfData <|
    gemvDispatch conjA fun opA => gemvWithBeta opA alpha beta A amap x xmap y.data ymap

/-- Run-time body of `ArrayType.tensorGer` (rank-one update of `A`). `tensorOfData` trusts that the
size of `A` is kept. -/
@[inline] unsafe def tensorGerImpl {an xn yn : Nat} {rr rc : Rank} {rows : Shape rr}
    {cols : Shape rc} (alpha : K)
    (x : Tensor K (Fin xn)) (xmap : Layout rows h(xn))
    (y : Tensor K (Fin yn)) (ymap : Layout cols h(yn))
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (_hamap : amap.Injective) : Tensor K (Fin an) :=
  let yOff := ymap.offsetUSize
  let colGroup := WalkGroup.ofShape rc cols ymap.stride amap.stride.snd amap.stride.snd
  let rowGroup := WalkGroup.ofShape rr rows xmap.stride amap.stride.fst amap.stride.fst
  tensorOfData <| walkGroup2
    (fun xIdx xStride aIdx aRowStride count aData =>
      rowsStrided (fun xIdx aIdx aData =>
          let ax := alpha * ArrayType.uget x.data xIdx lcProof
          walkGroup2 (fun yIdx yStride aIdx aStride count aData =>
              axpyStrided ax y.data yIdx yStride aData aIdx aStride count)
            rc colGroup yOff aIdx aData)
        xIdx xStride aData aIdx aRowStride count)
    rr rowGroup xmap.offsetUSize amap.offsetUSize A.data

/-- Run-time body of `ArrayType.tensorGemm` (`C[b] ← alpha * op(A[b]) op(B[b]) + beta * C[b]` for
every batch index `b`, `op` conjugating when `conjA`/`conjB`), through `gemmDispatch` and
`gemmWithBeta`. `tensorOfData` trusts that the size of `C` is kept. -/
@[inline] unsafe def tensorGemmImpl {an bn cn : Nat} {rb ri rj rk : Rank}
    {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    (conjA conjB : Bool) (alpha : K) (beta : Option K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an))
    (B : Tensor K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : Tensor K (Fin cn)) (cmap : Layout (.prod bs (.prod is js)) h(cn))
    (_hcmap : cmap.Injective) : Tensor K (Fin cn) :=
  tensorOfData <|
    gemmDispatch conjA conjB fun opA opB =>
      gemmWithBeta opA opB alpha beta A amap B bmap C.data cmap

/-- Run-time body of `ArrayType.tensorGemvNew` (`alpha * op(A) x` into a fresh dense output, `op(A)`
conjugated when `conjA`), through `gemvDispatch`. The result is allocated once, empty, with capacity
`rows.numel`; the loops are `gemvRun` with `store := push`, which does not look at the index of an entry, so the offset and
the strides given for the output are not used (they are those of the rows of `A`).

Trusted, as in `layoutGatherImpl`: the walks visit the rows `i` in row-major order (outer axes
first, the last leaf innermost) and push once per row, so the `k`-th push is entry `k`, which is the
entry at the row-major flat index `k` of the output layout. An empty row shape pushes nothing, so
the size of the result is `rows.numel` (`tensorOfData`). -/
@[inline] unsafe def tensorGemvNewImpl {an xn : Nat} {ra rc : Rank} {rows : Shape ra}
    {cols : Shape rc} (conjA : Bool) (alpha : K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod rows cols) h(an))
    (x : Tensor K (Fin xn)) (xmap : Layout cols h(xn)) : Tensor K (Fin rows.numel) :=
  let dst : Ks := ArrayType.emptyWithCapacity (layoutCount ra rows).toNat
  tensorOfData <|
    gemvDispatch conjA fun opA =>
      gemvRun opA (fun y _ s => ArrayType.push y s) alpha A amap x xmap dst 0 amap.stride.fst

/-- Run-time body of `ArrayType.tensorGemmNew` (`alpha * op(A[b]) op(B[b])` for every batch index
`b`, into a fresh dense output), through `gemmDispatch`. The result is allocated once, empty, with
capacity `(bs.prod (is.prod js)).numel`; the loops are `gemmRun` with `store := push`, which does not look at the index of
an entry, so the offset and the strides given for the output are not used (they are those of `A` and `B`).

Trusted, as in `layoutGatherImpl`: the walks visit `(b, i, j)` in row-major order (the batch
outermost, outer axes first, the last leaf innermost) and push once per entry, so the `k`-th push is
entry `k`, which is the entry at the row-major flat index `k` of the output layout. An empty shape
(any extent `0` in `bs`, `is` or `js`) pushes nothing, so the size of the result is
`(bs.prod (is.prod js)).numel` (`tensorOfData`); an empty `ks` still pushes `0`s. -/
@[inline] unsafe def tensorGemmNewImpl {an bn : Nat} {rb ri rj rk : Rank}
    {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    (conjA conjB : Bool) (alpha : K)
    (A : Tensor K (Fin an)) (amap : Layout (.prod bs (.prod is ks)) h(an))
    (B : Tensor K (Fin bn)) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    Tensor K (Fin (bs.prod (is.prod js)).numel) :=
  let dst : Ks := ArrayType.emptyWithCapacity (layoutCount rb bs * (layoutCount ri is * layoutCount rj js)).toNat
  tensorOfData <|
    gemmDispatch conjA conjB fun opA opB =>
      gemmRun opA opB (fun c _ s => ArrayType.push c s) alpha A amap B bmap dst
        0 amap.stride.fst amap.stride.snd.fst bmap.stride.snd.snd

end Wrappers

end ArrayType

end NumLean
