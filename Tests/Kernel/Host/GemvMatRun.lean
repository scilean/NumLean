/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host
public import Tests.Kernel.Host.Util

/-!
# The matrix-vector product of a matrix through any layout on the host, against the interpreter

`runGemvMat`, at `Float32` and at `Float64`, through the `KernelOps` of the host:

* `Ops.gemvRowsByChunksMat`, `gemvNewByChunks`, `gemvByChunks` (without and with `beta`) against `Ops.gemvRowsByChunks`,
  `Ops.gemvNewByChunksRef`, `Ops.gemvByChunksRef` through the interpreter, **every scalar bit for bit**, for matrices of `I x K` with
  `K` below, at and above the multiples of the `16` lanes and smaller than `16`, and
  * the matrix row-major, column-major (the transposed layout), and a strided sub-matrix of a larger matrix (the
    rows from `1` by `2`, the columns from `2` by `3`) stored row-major and column-major;
  * `x` row-major, contiguous from an offset, and strided; `y` row-major and strided;
* the launches of `gemvMatChunk4`, of `gemvMatSet4` (which stores `alpha * row` through the layout of `y`, into `y`), and for a
  matrix stored by columns with at least `32` rows of `gemvCol32` and `gemvColAdd32`: they run without bounds tests (`Host.verdict`);
* shapes that are not a matrix (rows and columns of rank 2 and 3), with `x` row-major (not gathered) and column-major (gathered);
* a matrix with enough work for several threads: the rows on the pool give the same bits.

`lake test` runs it (`runGemvMat`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host

open NumLean.KernelLang NumLean NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- The four operations for one choice of layouts of a matrix, against the operations in the order of the host
through the interpreter; and the launch of the kernel by every compiled code. -/
def matOne (T : Tally) (X : PrecOps R) (H : KernelOps R)
    {I K an xn yn : Nat} (amap : Layout h(I, K) h(an)) (xmap : Layout h(K) h(xn)) (ymap : Layout h(I) h(yn))
    (hy : ymap.Injective) (name : String) : IO Unit := do
  let A : R^[an] := vec an (g X 95)
  let x : R^[xn] := vec xn (g X 96)
  let y : R^[yn] := vec yn (g X 97)
  let zero : R^[I] := vec I fun _ => X.ofFloat 0
  let alpha : R := X.ofFloat 1.7
  let beta : R := X.ofFloat (-0.4)
  let matInts := Ops.matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
    (Layout.leafStride xmap)
  if 0 < I ∧ 0 < K then
    -- the kernel of a matrix stored by columns (`Ops.colOK`)
    if Layout.rowStride amap == 1 && decide (32 ≤ I) then
      unchecked X s!"gemvCol 32 {name}" gemvCol32
        ((I : Int), ((K : Int), (Layout.offZ amap, (Layout.colStride amap, (Layout.offZ xmap, (Layout.leafStride xmap,
          (alpha, ())))))))
        (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [(I + 32 - 1) / 32] I
      if Layout.leafStride ymap == 1 then
        unchecked X s!"gemvColAdd 32 {name}" gemvColAdd32
          ((I : Int), ((K : Int), (Layout.offZ amap, (Layout.colStride amap, (Layout.offZ xmap, (Layout.leafStride xmap,
            (Layout.offZ ymap, (alpha, (beta, ())))))))))
          (AnyBuf.ofTensor y, (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ()))) [(I + 32 - 1) / 32] yn
    unchecked X s!"gemvMatChunk4 {name}" gemvMatChunk4 ((K : Int), Env.ints matInts 5)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] I
    unchecked X s!"gemvMatSet4 {name}" gemvMatSet4
      (Reduce.paramsS (K : Int) matInts (Layout.offZ ymap) (Layout.leafStride ymap) alpha)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] yn
  same X s!"gemvRowsByChunksMat {name}" (letI := H; Ops.gemvRowsByChunksMat A amap x xmap zero) (Ops.gemvRowsByChunks A amap x xmap zero)
  same X s!"gemvNewByChunks {name}" (letI := H; Ops.gemvNewByChunks alpha A amap x xmap)
    (Ops.gemvNewByChunksRef alpha A amap x xmap zero)
  same X s!"gemvByChunks {name}, no beta" (letI := H; Ops.gemvByChunks alpha none A amap x xmap y ymap hy)
    (Ops.gemvByChunksRef alpha none A amap x xmap y ymap hy zero)
  same X s!"gemvByChunks {name}, beta" (letI := H; Ops.gemvByChunks alpha (some beta) A amap x xmap y ymap hy)
    (Ops.gemvByChunksRef alpha (some beta) A amap x xmap y ymap hy zero)
  T.launches.modify (· + 4)

/-- A matrix of `I x K` through every layout of the matrix, of `x` and of `y` of the module documentation. -/
def matAll (T : Tally) (X : PrecOps R) (H : KernelOps R)
    (I K : Nat) : IO Unit := do
  let name := s!"{I} x {K}"
  let arow : Layout h(I, K) h(h(I, K).numel) := Layout.rowMajor _
  let acol : Layout h(I, K) h(h(I, K).numel) := Layout.colMajor _
  -- a sub-matrix of a matrix of `(2 I + 1) x (3 K + 2)`: the rows from `1` by `2`, the columns from `2` by `3`
  let sub : FinHTupleMap h(I, K) h(2 * I + 1, 3 * K + 2) :=
    (FinHTupleMap.strided1D (len := I) (n := 2 * I + 1) 1 2 ⟨by omega, by decide⟩).pair
      (FinHTupleMap.strided1D (len := K) (n := 3 * K + 2) 2 3 ⟨by omega, by decide⟩)
  let asubR : Layout h(I, K) h(h(2 * I + 1, 3 * K + 2).numel) := sub.linearizeRowMajor
  let asubC : Layout h(I, K) h(h(2 * I + 1, 3 * K + 2).numel) := sub.linearizeColMajor
  let xrow : Layout h(K) h(h(K).numel) := Layout.rowMajor _
  let xoff : Layout h(K) h(K + 1) := FinHTupleMap.contiguous1D 1 (by omega)
  let xstr : Layout h(K) h(2 * K + 3) := FinHTupleMap.strided1D 3 2 ⟨by omega, by decide⟩
  let yrow : Layout h(I) h(h(I).numel) := Layout.rowMajor _
  let ystr : Layout h(I) h(3 * I + 1) := FinHTupleMap.strided1D 1 3 ⟨by omega, by decide⟩
  have hyrow : yrow.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  have hystr : ystr.Injective := FinHTupleMap.Lemmas.injective_strided1D _ _ _
  let forA {an : Nat} (amap : Layout h(I, K) h(an)) (aname : String) : IO Unit := do
    matOne T X H amap xrow yrow hyrow s!"{name}, A {aname}, x row-major, y row-major"
    matOne T X H amap xoff ystr hystr s!"{name}, A {aname}, x from 1, y strided"
    matOne T X H amap xstr yrow hyrow s!"{name}, A {aname}, x strided, y row-major"
    matOne T X H amap xstr ystr hystr s!"{name}, A {aname}, x strided, y strided"
  forA arow "row-major"
  forA acol "column-major"
  forA asubR "a sub-matrix, row-major"
  forA asubC "a sub-matrix, column-major"

/-- Shapes that are not a matrix: the compiled forms against the operations in the order of the host, with `x`
row-major (not gathered) and column-major (gathered). -/
def matOther (T : Tally) (X : PrecOps R) (H : KernelOps R)
    {rr rc : Rank} (rows : Shape rr) (cols : Shape rc) (name : String) : IO Unit := do
  let an := (rows.prod cols).numel
  let A : R^[an] := vec an (g X 95)
  let x : R^[cols.numel] := vec _ (g X 96)
  let y : R^[rows.numel] := vec _ (g X 97)
  let zero : R^[rows.numel] := vec _ fun _ => X.ofFloat 0
  let alpha : R := X.ofFloat 1.7
  let beta : R := X.ofFloat (-0.4)
  let arow : Layout (rows.prod cols) h(an) := Layout.rowMajor _
  let acol : Layout (rows.prod cols) h(an) := Layout.colMajor _
  let yrow : Layout rows h(rows.numel) := Layout.rowMajor rows
  let ycol : Layout rows h(rows.numel) := Layout.colMajor rows
  have hyrow : yrow.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap rows
  have hycol : ycol.Injective := (FinHTupleMap.Lemmas.bijective_colMajorMap rows).1
  let one (amap : Layout (rows.prod cols) h(an)) (xmap : Layout cols h(cols.numel)) (ymap : Layout rows h(rows.numel))
      (hy : ymap.Injective) (lname : String) : IO Unit := do
    same X s!"gemvRowsByChunksMat {name} {lname}" (letI := H; Ops.gemvRowsByChunksMat A amap x xmap zero)
      (Ops.gemvRowsByChunks A amap x xmap zero)
    same X s!"gemvNewByChunks {name} {lname}" (letI := H; Ops.gemvNewByChunks alpha A amap x xmap)
      (Ops.gemvNewByChunksRef alpha A amap x xmap zero)
    same X s!"gemvByChunks {name} {lname}, no beta" (letI := H; Ops.gemvByChunks alpha none A amap x xmap y ymap hy)
      (Ops.gemvByChunksRef alpha none A amap x xmap y ymap hy zero)
    same X s!"gemvByChunks {name} {lname}, beta" (letI := H; Ops.gemvByChunks alpha (some beta) A amap x xmap y ymap hy)
      (Ops.gemvByChunksRef alpha (some beta) A amap x xmap y ymap hy zero)
    T.launches.modify (· + 4)
  one arow (Layout.rowMajor cols) yrow hyrow "row/row/row"
  one acol (Layout.rowMajor cols) ycol hycol "col/row/col"
  one arow (Layout.colMajor cols) ycol hycol "row/col/col"
  one acol (Layout.colMajor cols) yrow hyrow "col/col/row"

/-- The matrix-vector product of a matrix at one precision. -/
def matPrec (T : Tally) (X : PrecOps R) (H : KernelOps R) :
    IO Unit := do
  for (I, K) in [(4, 5), (1, 7), (7, 1), (1, 1), (5, 15), (5, 16), (5, 17), (2, 31), (2, 32), (2, 33), (16, 16),
      (33, 48), (3, 300), (20, 3), (0, 5), (3, 0), (32, 5), (70, 37), (64, 16), (100, 1), (45, 0), (64, 5), (130, 33), (65, 0)] do
    matAll T X H I K
  matOther T X H h(2, 3) h(3, 2) "(2, 3) x (3, 2)"
  matOther T X H h(5) h(2, 3, 4) "5 x (2, 3, 4)"
  matOther T X H h(2, 2, 2) h(17) "(2, 2, 2) x 17"

end

/-- The matrix-vector product of a matrix through any layout at both precisions. -/
def runGemvMat : IO Unit := do
  let T ← Tally.new
  matPrec T p32 (inferInstance : KernelOps Float32)
  matPrec T p64 (inferInstance : KernelOps Float64)
  -- enough work for several threads (`Host.Jit.launchTeam`): the rows on the pool give the same bits
  matAll T p64 (inferInstance : KernelOps Float64) 130 2600
  IO.println s!"host backend: {← T.launches.get} compiled launches of the matrix-vector product of a matrix through any layout (gemvRowsByChunksMat, gemvNewByChunks, gemvByChunks) agree with the interpreter bit for bit; the kernels run without bounds tests"

end NumLean.Tests.KernelLang.Host
