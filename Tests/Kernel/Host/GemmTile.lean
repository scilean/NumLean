module

public import NumLean.Kernel.Host.GemmFast
public import NumLean.Kernel.Ops.Gemm
public import NumLean.Interface.TensorAlgebra
public import Tests.Kernel.Host.Util

/-!
# The matrix product by tiles on the host, against the interpreter

`runGemmTile`, at `Float32` and at `Float64`, with the codes `Host.tiles32`, `Host.tiles64`, and with the tiles
for 512-bit vectors and for 256-bit vectors both (the field `wide` set by hand; the build of a kernel that runs is
still chosen by the CPU):

* **the launches** of `gemmTileC tm tn` (the tiles stored into the product) and of `gemmTileCP tm tn` (the same
  tiles on the panels of `B` that the compiled `gemmPackB tn` makes) for the six compiled sizes of tile,
  each compared with the reference for every valid compiled code (32-bit and 64-bit integers, with and without
  bounds tests): extents that are multiples of the tile and that are not (overlapping end tiles), one tile
  exactly, `K = 0`. **The test of the launch must choose the code without bounds tests** (the verdict `i32In`);
* **`Host.gemmNewTile` against `Ops.gemmNewRef`** through the interpreter, every scalar bit for bit: square and
  rectangular matrices, `1 x n`, `n x 1`, sizes below a tile, sizes that are not multiples of the tile, empty
  ones, groups of axes of ranks 1 and 2, a batch; the operands through row-major layouts (not gathered) and
  through column-major layouts (transposed storage, strided: gathered), in the four combinations; with `B`
  packed into panels and without (`Host.TileCodes.packFrom` `0` and `Host.Tuning.never`), packed with the rows of
  tiles in one block and in blocks of `1` and `3` (`Host.TileCodes.rowBlock`);
* **`Host.gemmTile` against `Ops.gemmRef`** (the product into a destination layout, row-major and column-major,
  with and without `beta`), every scalar bit for bit;
* **`Host.gemmNewTile` against NumLean's generic `tensorGemmNew`** on data on which the arithmetic is exact
  (small integers), the same bits.

`lake test` runs it (`runGemmTile`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host

open NumLean.KernelLang NumLean NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [TensorRingOps Rs R]

/-- The launch of the product by the tiles `Tl` of an `I x K` and a `K x J` matrix, checked. -/
def tileLaunches (T : Tally) (X : PrecOps R) (Tl : Host.Tile R) (I J K : Nat) : IO Unit := do
  let A : R^[I * K] := vec _ (g X 71)
  let B : R^[K * J] := vec _ (g X 72)
  let init : R^[I * J] := vec _ (g X 73)
  check T X s!"gemmTileC, tiles {Tl.tm} x {Tl.tn} of ({I} x {K}) ({K} x {J})" Tl.code
    ((I : Int), ((J : Int), ((K : Int), (X.ofFloat 0.731, ()))))
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ())) [(J + Tl.tn - 1) / Tl.tn, (I + Tl.tm - 1) / Tl.tm] init true
    (expect := some .i32In)
  -- the same tiles on the panels of `B` (the panels by the compiled `gemmPackB`, checked through the products)
  let P := Host.Ops.packB Tl J K (AnyBuf.ofTensor B)
  -- the rows of tiles in blocks: one block, one row of tiles per block, and blocks of 3 (a last block that runs
  -- tiles beyond the last row)
  for mb in [0, 1, 3] do
    let (YB, MB) := Gemm.rowBlocks ((I + Tl.tm - 1) / Tl.tm) mb
    check T X s!"gemmTileCP, tiles {Tl.tm} x {Tl.tn} of ({I} x {K}) ({K} x {J}), blocks of {MB}" Tl.pcode
      ((I : Int), ((J : Int), ((K : Int), (X.ofFloat 0.731, ()))))
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor P, ())) [YB, (J + Tl.tn - 1) / Tl.tn, MB] init true
      (expect := some .i32In)

/-- `Host.gemmNewTile` over four groups of axes, through row-major and column-major layouts of the operands,
against `Ops.gemmNewRef` through the interpreter and against NumLean's `tensorGemmNew` on exact data. -/
def tileProduct (T : Tally) (X : PrecOps R) (L : Host.TileCodes R) {rb ri rj rk : Rank} (bs : Shape rb)
    (is : Shape ri) (js : Shape rj) (ks : Shape rk) (name : String) : IO Unit := do
  let an := (bs.prod (is.prod ks)).numel
  let bn := (bs.prod (ks.prod js)).numel
  let A : R^[an] := vec an (g X 65)
  let B : R^[bn] := vec bn (g X 66)
  let Ae : R^[an] := vec an fun i => X.ofFloat (Float.ofNat ((i * 7 + 3) % 13) - 6)
  let Be : R^[bn] := vec bn fun i => X.ofFloat (Float.ofNat ((i * 5 + 1) % 11) - 5)
  let alpha : R := X.ofFloat (-1.3)
  let two : R := X.ofFloat 2
  let one (amap : Layout (bs.prod (is.prod ks)) h(an)) (bmap : Layout (bs.prod (ks.prod js)) h(bn))
      (lname : String) : IO Unit := do
    for wide in [true, false] do
      for (packFrom, rowBlock) in [(0, Host.Tuning.never), (0, 1), (0, 3), (Host.Tuning.never, Host.Tuning.never)] do
        let L' : Host.TileCodes R := { L with wide := wide, packFrom := packFrom, rowBlock := rowBlock }
        let tag := s!"wide = {wide}, packed = {packFrom == 0}, row block {rowBlock}"
        same X s!"gemmNewTile {name} {lname}, {tag}" (Host.gemmNewTile L' alpha A amap B bmap)
          (Ops.gemmNewRef alpha A amap B bmap)
        same X s!"gemmNewTile {name} {lname}, {tag}, against tensorGemmNew on exact data"
          (Host.gemmNewTile L' two Ae amap Be bmap) (TensorRingOps.tensorGemmNew false false two Ae amap Be bmap)
        T.launches.modify (· + 2)
  let row {q : Rank} (s : Shape q) : Layout s h(s.numel) := Layout.rowMajor s
  let col {q : Rank} (s : Shape q) : Layout s h(s.numel) := Layout.colMajor s
  one (row _) (row _) "row/row"
  one (col _) (row _) "col/row"
  one (row _) (col _) "row/col"
  one (col _) (col _) "col/col"

/-- `Host.gemmTile` (the product into a destination layout, `beta` given or not) against `Ops.gemmRef` through
the interpreter, into a row-major and into a column-major destination. -/
def tileProductR (T : Tally) (X : PrecOps R) (L : Host.TileCodes R) {rb ri rj rk : Rank} (bs : Shape rb)
    (is : Shape ri) (js : Shape rj) (ks : Shape rk) (name : String) : IO Unit := do
  let an := (bs.prod (is.prod ks)).numel
  let bn := (bs.prod (ks.prod js)).numel
  let cn := (bs.prod (is.prod js)).numel
  let A : R^[an] := vec an (g X 67)
  let B : R^[bn] := vec bn (g X 68)
  let C : R^[cn] := vec cn (g X 69)
  let alpha : R := X.ofFloat 0.731
  let one (amap : Layout (bs.prod (is.prod ks)) h(an)) (bmap : Layout (bs.prod (ks.prod js)) h(bn))
      (cmap : Layout (bs.prod (is.prod js)) h(cn)) (hc : cmap.Injective) (lname : String) : IO Unit := do
    for beta in [none, some (X.ofFloat (-0.3))] do
      for (packFrom, rowBlock) in [(0, Host.Tuning.never), (0, 3), (Host.Tuning.never, Host.Tuning.never)] do
        let L' : Host.TileCodes R := { L with packFrom := packFrom, rowBlock := rowBlock }
        same X s!"gemmTile {name} {lname}, beta given: {beta.isSome}, packed = {packFrom == 0}, row block {rowBlock}"
          (Host.gemmTile L' alpha beta A amap B bmap C cmap hc) (Ops.gemmRef alpha beta A amap B bmap C cmap hc)
        T.launches.modify (· + 1)
  let row {q : Rank} (s : Shape q) : Layout s h(s.numel) := Layout.rowMajor s
  let col {q : Rank} (s : Shape q) : Layout s h(s.numel) := Layout.colMajor s
  one (row _) (row _) (row _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) "row/row into row"
  one (col _) (row _) (row _) (FinHTupleMap.Lemmas.injective_rowMajorMap _) "col/row into row"
  one (row _) (col _) (col _) (FinHTupleMap.Lemmas.bijective_colMajorMap _).1 "row/col into col"

/-- The tests at one precision. -/
def gemmTileAt (T : Tally) (X : PrecOps R) (L : Host.TileCodes R) : IO Unit := do
  for Tl in [L.big, L.small, L.narrow] do
    -- one tile exactly, multiples of the tile, extents that are no multiples (the end tiles overlap), `K = 0`
    tileLaunches T X Tl Tl.tm Tl.tn 5
    tileLaunches T X Tl (2 * Tl.tm) (3 * Tl.tn) 7
    tileLaunches T X Tl (Tl.tm + 1) (Tl.tn + 1) 4
    tileLaunches T X Tl (2 * Tl.tm + 3) (2 * Tl.tn + 5) 9
    tileLaunches T X Tl (3 * Tl.tm - 1) (Tl.tn + Tl.tn / 2) 1
    tileLaunches T X Tl (Tl.tm + 2) (2 * Tl.tn - 1) 0
  -- below a tile: one entry per work item
  tileProduct T X L h(1) h(3) h(5) h(4) "(3 x 4) (4 x 5)"
  tileProduct T X L h(1) h(4) h(4) h(4) "(4 x 4) (4 x 4)"
  tileProduct T X L h(1) h(1) h(1) h(1) "(1 x 1) (1 x 1)"
  -- `1 x n` and `n x 1`
  tileProduct T X L h(1) h(1) h(53) h(9) "(1 x 9) (9 x 53)"
  tileProduct T X L h(1) h(53) h(1) h(9) "(53 x 9) (9 x 1)"
  tileProduct T X L h(1) h(1) h(9) h(70) "(1 x 70) (70 x 9)"
  -- one tile of each size exactly, and one more row and column
  tileProduct T X L h(1) h(8) h(48) h(5) "(8 x 5) (5 x 48)"
  tileProduct T X L h(1) h(9) h(49) h(7) "(9 x 7) (7 x 49)"
  tileProduct T X L h(1) h(8) h(24) h(5) "(8 x 5) (5 x 24)"
  tileProduct T X L h(1) h(6) h(16) h(5) "(6 x 5) (5 x 16)"
  tileProduct T X L h(1) h(7) h(17) h(3) "(7 x 3) (3 x 17)"
  tileProduct T X L h(1) h(4) h(8) h(3) "(4 x 3) (3 x 8)"
  tileProduct T X L h(1) h(5) h(9) h(2) "(5 x 2) (2 x 9)"
  -- several tiles, no multiples; rectangular both ways
  tileProduct T X L h(1) h(16) h(16) h(16) "(16 x 16) (16 x 16)"
  tileProduct T X L h(1) h(19) h(101) h(13) "(19 x 13) (13 x 101)"
  tileProduct T X L h(1) h(67) h(23) h(11) "(67 x 11) (11 x 23)"
  tileProduct T X L h(1) h(13) h(31) h(40) "(13 x 40) (40 x 31)"
  -- no term, no row, no column
  tileProduct T X L h(1) h(9) h(50) h(0) "(9 x 0) (0 x 50)"
  tileProduct T X L h(1) h(0) h(5) h(3) "(0 x 3) (3 x 5)"
  tileProduct T X L h(1) h(5) h(0) h(3) "(5 x 3) (3 x 0)"
  -- groups of axes of rank 2
  tileProduct T X L h(1, 1) h(5, 5) h(7, 9) h(3) "(1, 1) x ((5, 5) x 3) (3 x (7, 9))"
  tileProduct T X L h(1) h(2, 3) h(4, 5) h(2, 2) "((2, 3) x (2, 2)) ((2, 2) x (4, 5))"
  -- a batch
  tileProduct T X L h(2) h(3) h(5) h(4) "2 x (3 x 4) (4 x 5)"
  tileProduct T X L h(3) h(17) h(9) h(11) "3 x (17 x 11) (11 x 9)"
  tileProduct T X L h(2, 2) h(2, 3) h(5) h(2, 2) "(2, 2) x ((2, 3) x (2, 2)) ((2, 2) x 5)"
  -- into a destination layout, `beta` given or not
  tileProductR T X L h(1) h(3) h(5) h(4) "(3 x 4) (4 x 5)"
  tileProductR T X L h(1) h(19) h(101) h(13) "(19 x 13) (13 x 101)"
  tileProductR T X L h(1) h(13) h(31) h(6) "(13 x 6) (6 x 31)"
  tileProductR T X L h(2) h(9) h(17) h(6) "2 x (9 x 6) (6 x 17)"

end

/-- **The tests of the matrix product by tiles on the host.** -/
def runGemmTile : IO Unit := do
  let T ← Tally.new
  gemmTileAt T p32 Host.tiles32
  gemmTileAt T p64 Host.tiles64
  IO.println s!"host backend: the matrix product by tiles: {← T.launches.get} launches and products ({← T.calls.get} calls of compiled code, {← T.allIn.get} launches without bounds tests) agree with the interpreter bit for bit; Host.gemmNewTile = Ops.gemmNewRef packed and not, for row-major and column-major operands, sizes that are no multiples of the tile, 1 x n, n x 1, empty, batches, both precisions, tiles for 512-bit and for 256-bit vectors; = NumLean's tensorGemmNew on exact data"

end NumLean.Tests.KernelLang.Host
