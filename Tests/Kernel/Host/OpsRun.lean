/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host
public import Tests.Kernel.Host.Util

/-!
# The updates of `Ops/` on the host against the interpreter, and updates in place

`runOps`, at `Float32` and at `Float64`: the operations of `NumLean/Kernel/Ops/` through the `KernelOps` of the host (the kernels
compiled with the library, `Host/Precompiled.lean`, or by the JIT) against the same operations through the interpreter, every
scalar bit for bit:

* `Ops.axpy`, for shapes of ranks 0 to 8 and the row-major and column-major layouts of `x` and of `y`: **strided layouts**, and a
  launch over more axes than the registered members of the family, which the JIT compiles;
* `Ops.scal`, `mul`, `scatterSet`, `scatterXpby`, for the same shapes and layouts;
* `Ops.gerGathered`, for row and column shapes of ranks 1 and 2 and row-major and column-major layouts of the matrix and of the
  vectors;

and `runInPlace` (unsafe: it reads addresses):

* **an update in place of a tensor that nothing else holds stores into its buffer**: the result is the same object;
* **an update in place of a tensor that is still held does not change it**: the result is another object, and the held tensor has
  its contents.

The products and the matrix-vector product are checked in `GemmTile.lean`, `GemvMatRun.lean`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host

open NumLean.KernelLang NumLean NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- `axpy` over a shape, for the four pairs of layouts. -/
def opsAxpy (T : Tally) (X : PrecOps R) (H : KernelOps R) {q : Rank} (shape : Shape q) (name : String) :
    IO Unit := do
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  have hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  have hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  let x : R^[N] := vec N (g X 61)
  let y : R^[N] := vec N (g X 62)
  let a : R := X.ofFloat 0.7
  let one (xmap ymap : Layout shape h(N)) (hy : ymap.Injective) (lname : String) : IO Unit := do
    same X s!"axpy {name} {lname}" (letI := H; Ops.axpy a x xmap y ymap hy) (Ops.axpy a x xmap y ymap hy)
    T.launches.modify (· + 1)
  one row row hrow "row/row"
  one col row hrow "col/row"
  one row col hcol "row/col"
  one col col hcol "col/col"

/-- `scal`, `mul`, `scatterSet` and `scatterXpby` over a shape, through row-major and column-major
layouts. -/
def opsUpdate (T : Tally) (X : PrecOps R) (H : KernelOps R) {q : Rank} (shape : Shape q) (name : String) :
    IO Unit := do
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  have hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  have hcol : col.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap shape).1
  let x : R^[N] := vec N (g X 81)
  let y : R^[N] := vec N (g X 82)
  let P : R^[shape.numel] := vec _ (g X 83)
  let a : R := X.ofFloat (-0.6)
  let one (xmap ymap : Layout shape h(N)) (hy : ymap.Injective) (lname : String) : IO Unit := do
    same X s!"scal {name} {lname}" (letI := H; Ops.scal a y ymap hy) (Ops.scal a y ymap hy)
    same X s!"mul {name} {lname}" (letI := H; Ops.mul x xmap y ymap hy) (Ops.mul x xmap y ymap hy)
    same X s!"scatterSet {name} {lname}" (letI := H; Ops.scatterSet P y ymap hy) (Ops.scatterSet P y ymap hy)
    same X s!"scatterXpby {name} {lname}" (letI := H; Ops.scatterXpby a P y ymap hy) (Ops.scatterXpby a P y ymap hy)
    T.launches.modify (· + 4)
  one row row hrow "row/row"
  one col row hrow "col/row"
  one row col hcol "row/col"
  one col col hcol "col/col"

/-- `gerGathered` over a row shape and a column shape, through row-major and column-major
layouts of the matrix and of the vectors. -/
def opsGer (T : Tally) (X : PrecOps R) (H : KernelOps R) {rr rc : Rank} (rows : Shape rr) (cols : Shape rc)
    (name : String) : IO Unit := do
  let an := (rows.prod cols).numel
  let A : R^[an] := vec an (g X 84)
  let x : R^[cols.numel] := vec _ (g X 85)
  let y : R^[rows.numel] := vec _ (g X 86)
  let alpha : R := X.ofFloat 1.7
  let arow : Layout (rows.prod cols) h(an) := Layout.rowMajor _
  let acol : Layout (rows.prod cols) h(an) := Layout.colMajor _
  have harow : arow.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  have hacol : acol.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
  let xrow : Layout cols h(cols.numel) := Layout.rowMajor _
  let xcol : Layout cols h(cols.numel) := Layout.colMajor _
  let yrow : Layout rows h(rows.numel) := Layout.rowMajor _
  let ycol : Layout rows h(rows.numel) := Layout.colMajor _
  have hyrow : yrow.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  have hycol : ycol.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap _).1
  let one (amap : Layout (rows.prod cols) h(an)) (ha : amap.Injective) (xmap : Layout cols h(cols.numel))
      (ymap : Layout rows h(rows.numel)) (_hy : ymap.Injective) (lname : String) : IO Unit := do
    -- the rank-one update `A := A + alpha y xᵀ` (`y` over the rows, `x` over the columns)
    same X s!"gerGathered {name} {lname}" (letI := H; Ops.gerGathered alpha y ymap x xmap A amap ha)
      (Ops.gerGathered alpha y ymap x xmap A amap ha)
    T.launches.modify (· + 3)
  one arow harow xrow yrow hyrow "row, row, row"
  one acol hacol xrow yrow hyrow "col, row, row"
  one arow harow xcol ycol hycol "row, col, col"
  one acol hacol xcol ycol hycol "col, col, col"

/-- The operations at one precision. -/
def opsAll (T : Tally) (X : PrecOps R) (H : KernelOps R) : IO Unit := do
  opsAxpy T X H h(7) "h(7)"
  opsAxpy T X H h(0) "h(0)"
  opsAxpy T X H h(3, 5) "h(3, 5)"
  opsAxpy T X H h(2, 3, 4) "h(2, 3, 4)"
  opsAxpy T X H h(5, 3, 4) "h(5, 3, 4)"
  opsAxpy T X H h(2, 1, 3, 1, 4) "h(2, 1, 3, 1, 4)"
  opsAxpy T X H h(3, 2, 2, 3, 2) "h(3, 2, 2, 3, 2)"
  -- eight axes, two layouts in opposite orders: more axes than the compiled members
  opsAxpy T X H h(2, 3, 2, 2, 3, 2, 2, 2) "h(2, 3, 2, 2, 3, 2, 2, 2)"
  opsUpdate T X H h(7) "h(7)"
  opsUpdate T X H h(0) "h(0)"
  opsUpdate T X H h(1) "h(1)"
  opsUpdate T X H h(3, 5) "h(3, 5)"
  opsUpdate T X H h(5, 3, 4) "h(5, 3, 4)"
  opsUpdate T X H h(2, 1, 3, 1, 4) "h(2, 1, 3, 1, 4)"
  opsUpdate T X H h(3, 2, 2, 3, 2) "h(3, 2, 2, 3, 2)"
  opsUpdate T X H h(2, 3, 2, 2, 3, 2, 2, 2) "h(2, 3, 2, 2, 3, 2, 2, 2)"
  opsGer T X H h(4) h(5) "4 x 5"
  opsGer T X H h(1) h(7) "1 x 7"
  opsGer T X H h(3) h(300) "3 x 300"
  opsGer T X H h(2, 3) h(3, 2) "(2, 3) x (3, 2)"
  opsGer T X H h(5) h(2, 3, 2) "5 x (2, 3, 2)"

end

/-- **Updates in place**: a tensor that nothing else holds is stored into; a tensor that is still held is not
changed. -/
unsafe def runInPlace : IO Unit := do
  -- a size that the compiler does not know: a tensor that is a constant of the program is held by the program
  let N := 1000 + (← IO.rand 0 0)
  let shape : Shape _ := h(N)
  let row : Layout shape h(N) := Layout.rowMajor shape
  have hrow : row.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap shape
  let x : Float64^[N] := vec N (g p64 71)
  let y0 : Float64^[N] := vec N (g p64 72)
  let a : Float64 := 0.3
  let want := Ops.axpy a x row y0 row hrow
  -- a tensor of its own (built from `y0` by another expression: the compiler shares equal expressions)
  let y : Float64^[N] := Tensor.ofFn fun i => y0[i]
  let addr := ptrAddrUnsafe y.data
  let r := Ops.axpy a x row y row hrow
  same p64 "axpy in place, a tensor of its own" r want
  unless ptrAddrUnsafe r.data == addr do
    throw <| IO.userError "host backend test failed: an update in place of a tensor that nothing else holds made a copy"
  -- a tensor that is still held
  let y' : Float64^[N] := Tensor.ofFn fun i => y0[i] + 0
  let addr' := ptrAddrUnsafe y'.data
  let r' := Ops.axpy a x row y' row hrow
  same p64 "axpy in place, a held tensor" r' want
  if ptrAddrUnsafe r'.data == addr' then
    throw <| IO.userError "host backend test failed: an update in place stored into a tensor that is still held"
  same p64 "axpy in place, the held tensor afterwards" y' y0
  -- the same for the scaling of every entry
  let s : Float64^[N] := vec N (g p64 73)
  let addrS := ptrAddrUnsafe s.data
  let rs := Ops.scalAll a s
  unless ptrAddrUnsafe rs.data == addrS do
    throw <| IO.userError "host backend test failed: scalAll of a tensor that nothing else holds made a copy"
  -- `y := y + Vᵀ c`, for `V` of ten rows stored by rows
  let V : Float64^[h(N, 10).numel] := vec _ (g p64 74)
  let c : Float64^[10] := vec 10 (g p64 75)
  let update (y : Float64^[N]) : Float64^[N] :=
    TensorRingOps.tensorGemv false a (some 1) V (Layout.colMajor h(N, 10)) c (Layout.rowMajor h(10)) y row hrow
  let wantV := update y0
  let z : Float64^[N] := Tensor.ofFn fun i => y0[i] - 0
  let addrZ := ptrAddrUnsafe z.data
  let rz := update z
  same p64 "gemv by columns in place, a tensor of its own" rz wantV
  unless ptrAddrUnsafe rz.data == addrZ do
    throw <| IO.userError "host backend test failed: the product with a matrix stored by columns made a copy of a tensor that nothing else holds"
  let z' : Float64^[N] := Tensor.ofFn fun i => y0[i] * 1
  let rz' := update z'
  same p64 "gemv by columns in place, a held tensor" rz' wantV
  same p64 "gemv by columns in place, the held tensor afterwards" z' y0
  IO.println "host backend: an update in place stores into a tensor that nothing else holds, and copies one that is held"

/-- The operations at both precisions. -/
def runOps : IO Unit := do
  let T ← Tally.new
  opsAll T p32 (inferInstance : KernelOps Float32)
  opsAll T p64 (inferInstance : KernelOps Float64)
  IO.println s!"host backend: {← T.launches.get} compiled launches of the operations (axpy, scal, mul, scatterSet, scatterXpby, gerGathered) agree with the interpreter bit for bit"

end NumLean.Tests.KernelLang.Host
