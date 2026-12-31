/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import NumLean.Meta.CodegenCheck
public meta import NumLean
public import Tests.Util
public meta import Tests.Util
public meta import NumLean.Meta.CodegenCheck

/-! `*ᵥ` without the zero fill, bit for bit against the formulas of the previous implementation.

`matMul`, `matVecMul` and `vecMatMul` (`A *ᵥ B`, `A *ᵥ x`, `x *ᵥ A`) and `View.matMul`,
`View.matVecMul`, `View.vecMatMul` now call `tensorGemmNew`/`tensorGemvNew` (one fresh output, no
destination to fill). Before, they called `tensorGemm`/`tensorGemv … (some 0)` on a destination
`Tensor.replicate 0`, and the `View` products `InjectiveView.matMulAdd` & co on a zero
`InjectiveView` at `.id` (with `β = 1`). The references are spelled out below and the results are
compared through `toBits` of every part at `Float64`, `Float32` and `Complex64` (the native
instance), on `toView` operands and on a transposed view.

The results are equal bit for bit because each entry is `s + 0 * 0 = s`: the fold over the inner
index starts at `+0` and is never `-0` (`+0 + (-0) = +0`), so adding the zero destination entry
(scaled by `β = 0` or `1`) does not change the bits. The sizes include `nL ≥ 4` with `nL mod 4 ≠ 0`
(the native panel path), an inner dimension `0` and an empty output dimension. -/

@[expose] public section

namespace NumLean.Tests.MatMulNoFill

set_option backward.do.legacy false

open NumLean Tensor TensorRingOps
open NumLean.Tests.Util

/-! ### IR: one allocation, no fill pass

The final IR of `matMul` at `Float64` through the generic loops (checked on the module that defines the wrapper,
with `NumLean.CodegenCheck`), against a control with the formula of the previous implementation. The generic
instance is named in both: at `Float64` instance search finds the dispatch between the generic loops and the
compiled kernels, whose family also contains the launch of a kernel (with the bulk fill of its fresh output). -/

section IR

open NumLean.CodegenCheck

/-- `A *ᵥ B` at `Float64` **through NumLean's generic loops** (`instTensorRingOpsOfArrayType`, named: the instance
of `Float64` is the dispatch between these loops and the compiled kernels, `KernelLang.Host.tensorRingOpsAuto64`,
and this test is about the code of the loops), with the sizes as arguments so that no constant is hoisted out of
the function (a closed `emptyWithCapacity` would be a shared constant, copied by its first push). -/
@[noinline] def matMulF64 (n k m : Nat) (A : @& Float64^[n, k]) (B : @& Float64^[k, m]) :
    Float64^[n, m] :=
  letI : TensorRingOps (Buffer Float64) Float64 := instTensorRingOpsOfArrayType
  A *ᵥ B

/-- The control: the formula of the previous implementation, `tensorGemm … (some 0)` on
`Tensor.replicate 0`, which fills the destination with zeros before the GEMM. -/
@[noinline] def masterMatMulF64 (n k m : Nat) (A : @& Float64^[n, k]) (B : @& Float64^[k, m]) :
    Float64^[n, m] :=
  let amap := ((Layout.rowMajor h(n, k)).cast h(n, k) _).unitBatch
  let bmap := ((Layout.rowMajor h(k, m)).cast h(k, m) _).unitBatch
  let cmap := ((Layout.rowMajor h(n, m)).cast h(n, m) _).unitBatch
  ofFlat ((instTensorRingOpsOfArrayType : TensorRingOps (Buffer Float) Float).tensorGemm false false (1 : Float)
    (some 0) A.flat amap B.flat bmap (Tensor.replicate (I := Fin (n * m * 1)) (0 : Float)) cmap
    (by grind))

run_meta do
  -- 1. The GEMM loops are specialized into the family of `matMulF64` (the compiler emitted
  -- `…batchStrided._at_…matMulF64.spec_…`), with the scalar operations inlined.
  assertIRHas ``matMulF64
    ["batchStrided", "rowsStrided", "entriesStrided", "mulAddStrided", "Float.mul",
     "Float.add"] (family := true) (boxed := false)
  -- 2. No fill: nothing of what the control's fill is made of (`Tensor.replicate`, the
  -- `Buffer.ofUFn.loop` that writes the zeros, the uninitialised allocation it fills).
  assertIRLacks ``matMulF64 ["replicate", "ofUFn", "allocUninit", "unshareUninit"]
    (family := true) (boxed := false)
  -- 3. One allocation of the result: the single `emptyWithCapacity` of the output, and no other
  -- array allocation; the entries are pushed, in the loops, by `Bytes.shrink`/`pushZeros`/`writeFloat`.
  unless (← countIn ``matMulF64 "ByteArray.emptyWithCapacity") == 1 do
    throwError "matMulF64: expected exactly one ByteArray.emptyWithCapacity in the family"
  assertIRLacks ``matMulF64 ["mkEmpty", ":= Array.emptyWithCapacity", "Array.mkArray", "FloatArray"]
    (family := true) (boxed := false)
  -- The loops: no closure call, no boxing, no allocation (the pushes only touch the exclusive
  -- result; `Nat` arithmetic of a push is the size in elements, `Nat.shiftRight`/`Nat.mul`).
  assertIRLacks ``matMulF64 ["pap ", "app "] (family := true) (boxed := false)
  for d in ← irDeclsOfFamily ``matMulF64 (boxed := false) (closed := false) do
    let n := d.name.toString
    if ["batchStrided", "rowsStrided", "entriesStrided", "mulAddStrided"].any
        (containsStr n) then
      assertHotPath d.name (allow := ["Nat.shiftRight", "Nat.mul", "Bytes.shrink",
        "Bytes.pushZeros", "Bytes.writeFloat", "ByteArray.size"]) (family := false)

run_meta do
  -- 4. The control has the fill (so the needles of 2 are not stale): it allocates the zero destination with
  -- `Tensor.replicate` (few entries: the loop `Buffer.ofUFn.loop` into `Bytes.allocUninit`; many: the
  -- specialised `Buffer.replicateMany`, one `memset`, `Bytes.zeros`) and writes the result in place.
  assertIRHas ``masterMatMulF64 ["Tensor.replicate", "Buffer.ofUFn.loop", "Bytes.allocUninit", "replicateMany"]
    (family := true) (boxed := false)
  assertIRHas ``masterMatMulF64 ["batchStrided", "entriesStrided"] (family := true)
    (boxed := false)

/-- `A *ᵥ B` at `Float64` through the instance, as a user writes it. Declared after the checks above: the
compiler shares the specialisations of equal terms, and the family of a declaration is found by name. -/
@[noinline] def matMulInstF64 (n k m : Nat) (A : @& Float64^[n, k]) (B : @& Float64^[k, m]) :
    Float64^[n, m] :=
  A *ᵥ B

run_meta do
  -- 5. The instance: `A *ᵥ B` as a user writes it contains both branches of the dispatch: a call of the loops of the
  -- library for one pair of matrices (`Loops64.gemmNew₁`, whose code is that of 1. to 3.), and the product by tiles of the
  -- compiled kernels, specialised into the family. No loop is copied into the caller.
  assertIRHas ``matMulInstF64 ["Loops64.gemmNew₁", "gemmNewByTiles"] (family := true) (boxed := false)
  assertIRLacks ``matMulInstF64 ["batchStrided"] (family := true) (boxed := false)

end IR

/-- A scalar type of a test run: its pseudo-random values and bit patterns. -/
structure TestScalar (Ks K : Type) [ArrayType Ks K] [HasDefaultFlatRepr K Ks] where
  val : (seed i : Nat) → K
  bits : K → List UInt64

def float64Scalar : TestScalar (Buffer Float) Float where
  val := rand
  bits x := [x.toBits]

def float32Scalar : TestScalar (Buffer Float32) Float32 where
  val seed i := (rand seed i).toFloat32
  bits x := [x.toBits.toUInt64]

def complex64Scalar : TestScalar (Buffer Complex64) Complex64 where
  val seed i := ⟨rand seed (2 * i), rand seed (2 * i + 1)⟩
  bits z := [z.re.toBits, z.im.toBits]

section Generic

variable {Ks K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K] [Star K]
  [TensorRingOps Ks K] [TensorType Ks]

/-- The bit patterns of the flat entries of a tensor. -/
def bitsOf {I : Type} {n : Nat} [IndexType I n] (S : TestScalar Ks K) (x : Tensor K I) :
    Array (List UInt64) :=
  x.flat.toVector.toArray.map S.bits

/-- Random matrix with a seed. -/
def mat (S : TestScalar Ks K) (m n seed : Nat) : Tensor K (Fin m × Fin n) :=
  Tensor.ofFn fun ij => S.val seed (ij.1.val * n + ij.2.val)

/-- Random vector with a seed. -/
def vec (S : TestScalar Ks K) (m seed : Nat) : Tensor K (Fin m) :=
  Tensor.ofFn fun i => S.val seed i.val

/-- Master's `matMul`: `tensorGemm … (some 0)` on a zero destination, row-major `unitBatch`
layouts. -/
def refMatMul {m n p : Nat} (A : Tensor K (Fin m × Fin n)) (B : Tensor K (Fin n × Fin p)) :
    Tensor K (Fin m × Fin p) :=
  let amap := ((Layout.rowMajor h(m, n)).cast h(m, n) _).unitBatch
  let bmap := ((Layout.rowMajor h(n, p)).cast h(n, p) _).unitBatch
  let cmap := ((Layout.rowMajor h(m, p)).cast h(m, p) _).unitBatch
  ofFlat (tensorGemm false false (1 : K) (some 0)
    A.flat amap B.flat bmap
    (Tensor.replicate (I := Fin (m * p * 1)) (0 : K)) cmap (by grind))

/-- Master's `matVecMul`: `tensorGemv … (some 0)` on a zero destination. -/
def refMatVecMul {m n : Nat} (A : Tensor K (Fin m × Fin n)) (y : Tensor K (Fin n)) :
    Tensor K (Fin m) :=
  let amap : Layout h(m, n) h(m * n * 1) := Layout.rowMajor h(m, n) |>.cast _ _
  let xmap : Layout h(m) h(m * 1) := (Layout.id h(m)).cast h(m) h(m * 1)
  let ymap : Layout h(n) h(n * 1) := (Layout.id h(n)).cast h(n) h(n * 1)
  ofFlat (tensorGemv false (1 : K) (some 0) (rows := h(m)) (cols := h(n))
    A.flat amap y.flat ymap (Tensor.replicate (I := Fin (m * 1)) (0 : K)) xmap (by grind))

/-- Master's `vecMatMul`: `tensorGemv … (some 0)` on a zero destination, column-major `A`. -/
def refVecMatMul {m n : Nat} (x : Tensor K (Fin m)) (A : Tensor K (Fin m × Fin n)) :
    Tensor K (Fin n) :=
  let amap : Layout h(n, m) h(m * n * 1) :=
    Layout.colMajor h(n, m) |>.cast _ _ rfl (by simp; ring)
  let xmap : Layout h(m) h(m * 1) := (Layout.id h(m)).cast h(m) h(m * 1)
  let ymap : Layout h(n) h(n * 1) := (Layout.id h(n)).cast h(n) h(n * 1)
  ofFlat (tensorGemv false (1 : K) (some 0) (rows := h(n)) (cols := h(m))
    A.flat amap x.flat xmap (Tensor.replicate (I := Fin (n * 1)) (0 : K)) ymap (by grind))

/-- A zero `InjectiveView` at `.id`. -/
def zeroDst (I : Type) {nI irank ishape} [IndexType I nI] [TensorIndexType I nI irank ishape] :
    InjectiveView K I I :=
  (Tensor.replicate (I := I) (0 : K)).toView.toInjectiveView

/-- The transpose of an `n × m` matrix as a view `(i, j) ↦ base[j, i]`. -/
def transposedView {m n : Nat} (base : Tensor K (Fin n × Fin m)) :
    View K (Fin m × Fin n) (Fin n × Fin m) :=
  base.mkView (Layout.swap h(m) h(n))

/-- All the products of one size `(m, n, p)`: `A : m × n`, `B : n × p`, `x : n` (matVec) and
`z : m` (vecMat). -/
def sizeCase (S : TestScalar Ks K) (m n p : Nat) : IO Unit := do
  let nm := s!"{m}x{n}x{p}"
  let A := mat S m n 1
  let B := mat S n p 2
  let y := vec S n 3
  let z := vec S m 4
  let At := mat S n m 5          -- the base of the transposed view of an `m × n` matrix
  -- Tensor products
  check s!"{nm} matMul" <| bitsOf S (A *ᵥ B) == bitsOf S (refMatMul A B)
  check s!"{nm} matVecMul" <| bitsOf S (A *ᵥ y) == bitsOf S (refMatVecMul A y)
  check s!"{nm} vecMatMul" <| bitsOf S (z *ᵥ A) == bitsOf S (refVecMatMul z A)
  -- View products on `toView` operands against the `Add` forms on a zero destination
  check s!"{nm} View.matMul" <|
    bitsOf S (View.matMul A.asView B.asView)
      == bitsOf S (InjectiveView.matMulAdd A.asView B.asView
           (zeroDst (K := K) (Fin m × Fin p))).data
  check s!"{nm} View.matVecMul" <|
    bitsOf S (View.matVecMul A.asView y.asView)
      == bitsOf S (InjectiveView.matVecMulAdd A.asView y.asView
           (zeroDst (K := K) (Fin m))).data
  check s!"{nm} View.vecMatMul" <|
    bitsOf S (View.vecMatMul z.asView A.asView)
      == bitsOf S (InjectiveView.vecMatMulAdd z.asView A.asView
           (zeroDst (K := K) (Fin n))).data
  -- the View products agree with the Tensor products on identity views
  check s!"{nm} View.matMul = matMul" <|
    bitsOf S (View.matMul A.asView B.asView) == bitsOf S (A *ᵥ B)
  -- a transposed (non-identity) view as the matrix operand
  let T := transposedView (K := K) (m := m) (n := n) At
  check s!"{nm} View.matMul transposed" <|
    bitsOf S (View.matMul T B.asView)
      == bitsOf S (InjectiveView.matMulAdd T B.asView
           (zeroDst (K := K) (Fin m × Fin p))).data
  check s!"{nm} View.matVecMul transposed" <|
    bitsOf S (View.matVecMul T y.asView)
      == bitsOf S (InjectiveView.matVecMulAdd T y.asView
           (zeroDst (K := K) (Fin m))).data
  check s!"{nm} View.vecMatMul transposed" <|
    bitsOf S (View.vecMatMul z.asView T)
      == bitsOf S (InjectiveView.vecMatMulAdd z.asView T
           (zeroDst (K := K) (Fin n))).data

/-- Every size: `nL ≥ 4` with `nL mod 4 ≠ 0`, inner dimension `0`, empty output dimensions. -/
def suite (S : TestScalar Ks K) : IO Unit := do
  for (m, n, p) in [(3, 4, 5), (4, 6, 6), (5, 3, 7), (6, 5, 9), (2, 7, 13), (1, 1, 1),
      (3, 0, 4), (0, 3, 4), (3, 3, 0), (0, 0, 0), (1, 5, 4), (7, 2, 1)] do
    sizeCase S m n p

end Generic

def run : IO Unit := do
  suite float64Scalar
  suite float32Scalar
  suite complex64Scalar

end NumLean.Tests.MatMulNoFill
