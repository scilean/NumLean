module

public import NumLean.Kernel.Host.GemvMat
public import NumLean.Kernel.Host.Lib
public import Tests.Kernel.Host.Util

/-!
# The matrix-vector product of a matrix through any layout, compiled, against the interpreter

`runGemvMat`, at `Float32` and at `Float64`, with the compiled kernels `Host.matCodes32`, `Host.matCodes64`:

* `Host.Ops.gemvRowsByChunksMat`, `gemvNewByChunks`, `gemvByChunks` (without and with `beta`) against `Ops.gemvRowsByChunks`, `Ops.gemvNewByChunksRef`,
  `Ops.gemvByChunksRef` through the interpreter, **every scalar bit for bit**, for matrices of `I x K` with `K` below, at
  and above the multiples of the `16` lanes and smaller than `16`, and
  * the matrix row-major, column-major (the transposed layout), and a strided sub-matrix of a larger matrix (the
    rows from `1` by `2`, the columns from `2` by `3`) stored row-major and column-major;
  * `x` row-major, contiguous from an offset, and strided; `y` row-major and strided;
* the launch of `gemvMatChunk4` and of `gemvMatChunk4Narrow` (the same kernel compiled without the build for
  AVX-512), and of `gemvMatSet4` and `gemvMatSet4Narrow` (which store `alpha * row` through the layout of `y`, into
  `y`), and for a matrix stored by columns with at least `32` rows the launch of `gemvCol 32` (the code of
  `Host.Ops.gemvNewMat` there), by **every compiled code that is valid for it** against the reference semantics
  (`check` of `Tests/Kernel/Host/Util.lean`): with 32-bit and with 64-bit integers, with and without the bounds
  tests; the test of a launch over at least one entry must choose the code without bounds tests;
* shapes that are not a matrix (rows and columns of rank 2 and 3): `Host.Ops.gemvRowsByChunksMat`, `gemvNewByChunks`, `gemvByChunks`
  against the same operations, with `x` row-major (not gathered) and column-major (gathered).

`lake test` runs it (`runGemvMat`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host

open NumLean.KernelLang NumLean NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- The four operations for one choice of layouts of a matrix, against the operations in the order of the host
through the interpreter; and the launch of the kernel by every compiled code. -/
def matOne (T : Tally) (X : PrecOps R) (M : Host.MatCodes R) (L : Host.LibCodes R) (C : Host.ChunkCodes R)
    {I K an xn yn : Nat} (amap : Layout h(I, K) h(an)) (xmap : Layout h(K) h(xn)) (ymap : Layout h(I) h(yn))
    (hy : ymap.Injective) (name : String) : IO Unit := do
  let A : R^[an] := vec an (g X 95)
  let x : R^[xn] := vec xn (g X 96)
  let y : R^[yn] := vec yn (g X 97)
  let zero : R^[I] := vec I fun _ => X.ofFloat 0
  let alpha : R := X.ofFloat 1.7
  let beta : R := X.ofFloat (-0.4)
  -- the kernel of a matrix stored by columns (`Host.Ops.colOK`), by every compiled code
  if Layout.rowStride amap == 1 && decide (32 ≤ I) then
    check T X s!"gemvCol 32 {name}" M.col
      ((I : Int), ((K : Int), (Layout.offZ amap, (Layout.colStride amap, (Layout.offZ xmap, (Layout.leafStride xmap,
        (alpha, ())))))))
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [(I + 32 - 1) / 32] zero true
      (expect := if K = 0 then none else some .i32In)
  same X s!"gemvRowsByChunksMat {name}" (Host.Ops.gemvRowsByChunksMat M L C A amap x xmap zero) (Ops.gemvRowsByChunks A amap x xmap zero)
  same X s!"gemvNewByChunks {name}" (Host.Ops.gemvNewByChunks M L C alpha A amap x xmap)
    (Ops.gemvNewByChunksRef alpha A amap x xmap zero)
  same X s!"gemvByChunks {name}, no beta" (Host.Ops.gemvByChunks M L C alpha none A amap x xmap y ymap hy)
    (Ops.gemvByChunksRef alpha none A amap x xmap y ymap hy zero)
  same X s!"gemvByChunks {name}, beta" (Host.Ops.gemvByChunks M L C alpha (some beta) A amap x xmap y ymap hy)
    (Ops.gemvByChunksRef alpha (some beta) A amap x xmap y ymap hy zero)
  T.launches.modify (· + 4)
  check T X s!"gemvMatChunk4 {name}" M.gemvMatChunk4
    ((K : Int), Env.ints (Ops.matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
      (Layout.leafStride xmap)) 5)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero true
    (expect := if I = 0 ∨ K = 0 then none else some .i32In)
  check T X s!"gemvMatChunk4Narrow {name}" M.gemvMatChunk4Narrow
    ((K : Int), Env.ints (Ops.matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
      (Layout.leafStride xmap)) 5)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero true
    (expect := if I = 0 ∨ K = 0 then none else some .i32In)
  -- the kernel that stores `alpha * row` through the layout of `y`, into `y`
  check T X s!"gemvMatSet4 {name}" M.gemvMatSet4
    (Reduce.paramsS (K : Int) (Ops.matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
      (Layout.offZ xmap) (Layout.leafStride xmap)) (Layout.offZ ymap) (Layout.leafStride ymap) alpha)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] y true
    (expect := if I = 0 ∨ K = 0 then none else some .i32In)
  check T X s!"gemvMatSet4Narrow {name}" M.gemvMatSet4Narrow
    (Reduce.paramsS (K : Int) (Ops.matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
      (Layout.offZ xmap) (Layout.leafStride xmap)) (Layout.offZ ymap) (Layout.leafStride ymap) alpha)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] y true
    (expect := if I = 0 ∨ K = 0 then none else some .i32In)

/-- A matrix of `I x K` through every layout of the matrix, of `x` and of `y` of the module documentation. -/
def matAll (T : Tally) (X : PrecOps R) (M : Host.MatCodes R) (L : Host.LibCodes R) (C : Host.ChunkCodes R)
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
    matOne T X M L C amap xrow yrow hyrow s!"{name}, A {aname}, x row-major, y row-major"
    matOne T X M L C amap xoff ystr hystr s!"{name}, A {aname}, x from 1, y strided"
    matOne T X M L C amap xstr yrow hyrow s!"{name}, A {aname}, x strided, y row-major"
    matOne T X M L C amap xstr ystr hystr s!"{name}, A {aname}, x strided, y strided"
  forA arow "row-major"
  forA acol "column-major"
  forA asubR "a sub-matrix, row-major"
  forA asubC "a sub-matrix, column-major"

/-- Shapes that are not a matrix: the compiled forms against the operations in the order of the host, with `x`
row-major (not gathered) and column-major (gathered). -/
def matOther (T : Tally) (X : PrecOps R) (M : Host.MatCodes R) (L : Host.LibCodes R) (C : Host.ChunkCodes R)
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
    same X s!"gemvRowsByChunksMat {name} {lname}" (Host.Ops.gemvRowsByChunksMat M L C A amap x xmap zero)
      (Ops.gemvRowsByChunks A amap x xmap zero)
    same X s!"gemvNewByChunks {name} {lname}" (Host.Ops.gemvNewByChunks M L C alpha A amap x xmap)
      (Ops.gemvNewByChunksRef alpha A amap x xmap zero)
    same X s!"gemvByChunks {name} {lname}, no beta" (Host.Ops.gemvByChunks M L C alpha none A amap x xmap y ymap hy)
      (Ops.gemvByChunksRef alpha none A amap x xmap y ymap hy zero)
    same X s!"gemvByChunks {name} {lname}, beta" (Host.Ops.gemvByChunks M L C alpha (some beta) A amap x xmap y ymap hy)
      (Ops.gemvByChunksRef alpha (some beta) A amap x xmap y ymap hy zero)
    T.launches.modify (· + 4)
  one arow (Layout.rowMajor cols) yrow hyrow "row/row/row"
  one acol (Layout.rowMajor cols) ycol hycol "col/row/col"
  one arow (Layout.colMajor cols) ycol hycol "row/col/col"
  one acol (Layout.colMajor cols) yrow hyrow "col/col/row"

/-- The matrix-vector product of a matrix at one precision. -/
def matPrec (T : Tally) (X : PrecOps R) (M : Host.MatCodes R) (L : Host.LibCodes R) (C : Host.ChunkCodes R) :
    IO Unit := do
  for (I, K) in [(4, 5), (1, 7), (7, 1), (1, 1), (5, 15), (5, 16), (5, 17), (2, 31), (2, 32), (2, 33), (16, 16),
      (33, 48), (3, 300), (20, 3), (0, 5), (3, 0), (32, 5), (70, 37), (64, 16), (100, 1), (45, 0), (64, 5), (130, 33), (65, 0)] do
    matAll T X M L C I K
  matOther T X M L C h(2, 3) h(3, 2) "(2, 3) x (3, 2)"
  matOther T X M L C h(5) h(2, 3, 4) "5 x (2, 3, 4)"
  matOther T X M L C h(2, 2, 2) h(17) "(2, 2, 2) x 17"

end

/-- The matrix-vector product of a matrix through any layout at both precisions. -/
def runGemvMat : IO Unit := do
  let T ← Tally.new
  matPrec T p32 Host.matCodes32 Host.codes32 Host.chunkCodes32
  matPrec T p64 Host.matCodes64 Host.codes64 Host.chunkCodes64
  IO.println s!"host backend: {← T.launches.get} compiled launches of the matrix-vector product of a matrix through any layout (gemvRowsByChunksMat, gemvNewByChunks, gemvByChunks) agree with the interpreter bit for bit; {← T.calls.get} calls of compiled code agree with the semantics; {← T.allIn.get} of the launches checked that way ran without bounds tests; {← T.fallbacks.get} ran the semantics"

end NumLean.Tests.KernelLang.Host
