module

public import NumLean.Kernel.Host.Lib
public import NumLean.Kernel.Host.GemvMat
public import Tests.Kernel.Host.Util

/-!
# The reductions in the order of the host, compiled, against the interpreter

`runChunk`, at `Float32` and at `Float64`, with the compiled kernels `Host.chunkCodes32`, `Host.chunkCodes64`:

* `Host.Ops.sumByChunks` and `Host.Ops.dotByChunks` against `Ops.sumByChunks`, `Ops.dotByChunks` through the interpreter, **every scalar bit
  for bit**: vectors of `0`, `1`, `2`, `15`, `16`, `17`, `31`, `32`, `33`, `47`, `48`, `300` and `1000` entries
  (below, at and above the multiples of the `16` lanes), shapes of ranks 2 to 5 through the row-major layout (one
  axis with the stride `1`: the form of the kernel that reads consecutive memory) and the column-major layout
  (strided, several axes), a shape of 8 axes (more axes than the compiled members: the semantics runs), and parts
  of vectors: contiguous from an offset, and strided;
* for every one of these launches whose kernel is compiled, **every compiled code that is valid for it** against
  the reference semantics (`check` of `Tests/Kernel/Host/Util.lean`): with 32-bit and with 64-bit integers, with
  and without the bounds tests; and the test of a launch over at least one entry must choose the code without
  bounds tests (a launch over no entry loads nothing; its test may keep the bounds tests: the analysis does not
  follow a remainder by an extent that is `0`);
* the result of `sumByChunks` and of `dotByChunks` against **the sum written out in Lean** (`refSum`, `refDot`: `16` sums, the
  sum `v` of the entries `v, v + 16, …` in this order from `0`, then the halving tree): what is added to what is
  the specification, whatever the layout;
* `Host.Ops.gemvRowsByChunksMat`, `gemvNewByChunks`, `gemvByChunks` (with and without `beta`; the compiled forms of the instances) against
  the operations of
  `Ops/Reduce.lean`, for row and column shapes of ranks 1 to 3, numbers of columns around the multiples of
  `16`, row-major and column-major layouts of the matrix and of the vectors; and the launch of the rows by every
  compiled code.

`lake test` runs it (`runChunk`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host

open NumLean.KernelLang NumLean NumLean.Tensor

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- The halving tree over `16` values, in an array: the levels with the strides `8, 4, 2, 1`. -/
def refTree (a : Array R) : R := Id.run do
  let mut a := a
  for s in [8, 4, 2, 1] do
    for v in [0:s] do
      a := a.setIfInBounds v (a.getD v 0 + a.getD (v + s) 0)
  pure (a.getD 0 0)

/-- **The sum of `n` entries as `Ops.sumByChunks` adds them**: the sum `v` of `16` adds the entries `v, v + 16, …` in
this order, from `0`; then the halving tree. -/
def refSum (n : Nat) (x : Nat → R) : R :=
  refTree (Array.ofFn (n := 16) fun v => Id.run do
    let mut acc : R := 0
    for j in [0 : (n + 15 - v.val) / 16] do
      acc := acc + x (v.val + j * 16)
    pure acc)

/-- **The dot product of `n` entries as `Ops.dotByChunks` adds them**: the sum `v` of `16` adds the products of the
entries `v, v + 16, …` in this order, each by one fused multiply-add, from `0`; then the halving tree. -/
def refDot (n : Nat) (x y : Nat → R) : R :=
  refTree (Array.ofFn (n := 16) fun v => Id.run do
    let mut acc : R := 0
    for j in [0 : (n + 15 - v.val) / 16] do
      acc := ROps.fma (x (v.val + j * 16)) (y (v.val + j * 16)) acc
    pure acc)

/-- Fail unless a scalar has the bits of the reference. -/
def sameScalar (X : PrecOps R) (what : String) (got want : R) : IO Unit := do
  let u := X.bits got
  let v := X.bits want
  unless u == v || (X.isNaN u && X.isNaN v) do
    throw <| IO.userError s!"host backend test failed: {what} ({X.name}): got bits {u}, want {v}"

/-- One launch of `sumByChunks` and its launch by every compiled code. -/
def chunkSum1 (T : Tally) (X : PrecOps R) (C : Host.ChunkCodes R) {q : Rank} {shape : Shape q} {n : Nat}
    (x : R^[n]) (xmap : Layout shape h(n)) (name : String) : IO Unit := do
  let z1 : R^[1] := vec 1 fun _ => X.ofFloat 0
  let got := Host.Ops.sumByChunks C x xmap
  same X s!"sumByChunks {name}" got (Ops.sumByChunks x xmap)
  same X s!"sumByChunksDense {name}" (Host.Ops.sumByChunksDense C x xmap) (Ops.sumByChunksDense x xmap)
  -- the entries in the row-major order of the shape, added as the specification says
  let e (i : Nat) : R :=
    if h : i < shape.numel then x.atLayout xmap (IndexType.fromFin (I := FinHTuple shape) ⟨i, h⟩) else X.ofFloat 0
  sameScalar X s!"sumByChunks {name} against the sum written out" got[(0 : Fin 1)] (refSum shape.numel e)
  T.launches.modify (· + 1)
  match C.sumChunkN4 (Layout.dims1 xmap).length with
  | some c =>
    check T X s!"sumChunkN4 {name}" c ((shape.numel : Int), Env.ints (Layout.ints1 xmap) _) (AnyBuf.ofTensor x, ())
      [1] z1 true (expect := if shape.numel = 0 then none else some .i32In)
  | none => pure ()

/-- One launch of `dotByChunks` and its launch by every compiled code. -/
def chunkDot1 (T : Tally) (X : PrecOps R) (C : Host.ChunkCodes R) {q : Rank} {shape : Shape q} {n m : Nat}
    (x : R^[n]) (xmap : Layout shape h(n)) (y : R^[m]) (ymap : Layout shape h(m)) (name : String) : IO Unit := do
  let z1 : R^[1] := vec 1 fun _ => X.ofFloat 0
  let got := Host.Ops.dotByChunks C x xmap y ymap
  same X s!"dotByChunks {name}" got (Ops.dotByChunks x xmap y ymap)
  same X s!"dotByChunksDense {name}" (Host.Ops.dotByChunksDense C x xmap y ymap) (Ops.dotByChunksDense x xmap y ymap)
  let ex (i : Nat) : R :=
    if h : i < shape.numel then x.atLayout xmap (IndexType.fromFin (I := FinHTuple shape) ⟨i, h⟩) else X.ofFloat 0
  let ey (i : Nat) : R :=
    if h : i < shape.numel then y.atLayout ymap (IndexType.fromFin (I := FinHTuple shape) ⟨i, h⟩) else X.ofFloat 0
  sameScalar X s!"dotByChunks {name} against the sum written out" got[(0 : Fin 1)] (refDot shape.numel ex ey)
  T.launches.modify (· + 1)
  match C.dotChunkN4 (Layout.dims2 xmap ymap).length with
  | some c =>
    check T X s!"dotChunkN4 {name}" c ((shape.numel : Int), Env.ints (Ops.dotInts xmap ymap) _)
      (AnyBuf.ofTensor x, (AnyBuf.ofTensor y, ())) [1] z1 true
      (expect := if shape.numel = 0 then none else some .i32In)
  | none => pure ()

/-- `sumByChunks` and `dotByChunks` over a shape, through the row-major and the column-major layouts. -/
def chunkReduce (T : Tally) (X : PrecOps R) (C : Host.ChunkCodes R) {q : Rank} (shape : Shape q) (name : String) :
    IO Unit := do
  let N := shape.numel
  let row : Layout shape h(N) := Layout.rowMajor shape
  let col : Layout shape h(N) := Layout.colMajor shape
  let x : R^[N] := vec N (g X 91)
  let y : R^[N] := vec N (g X 92)
  for (xmap, lname) in [(row, "row"), (col, "col")] do
    chunkSum1 T X C x xmap s!"{name} {lname}"
    chunkDot1 T X C x xmap y row s!"{name} {lname}/row"
    chunkDot1 T X C x xmap y col s!"{name} {lname}/col"
  -- a matrix stored by columns: `sumByChunksDense`, `dotByChunksDense` reduce the storage itself, in its order
  -- (`Ops/ReduceDense.lean`)
  if shape.toList.length == 2 && 0 < N then
    let flat : Layout h(N) h(N) := Layout.rowMajor h(N)
    same X s!"sumByChunksDense {name} col = the sum of the storage" (Host.Ops.sumByChunksDense C x col)
      (Ops.sumByChunks x flat)
    same X s!"dotByChunksDense {name} col/col = the dot product of the storages"
      (Host.Ops.dotByChunksDense C x col y col) (Ops.dotByChunks x flat y flat)
    T.launches.modify (· + 2)

/-- `sumByChunks` and `dotByChunks` over `len` entries of vectors of `n`: from `off` with the stride `inc`, and against a
contiguous part of another vector. -/
def chunkStrided (T : Tally) (X : PrecOps R) (C : Host.ChunkCodes R) (n len off inc : Nat)
    (hb : off + len * inc ≤ n ∧ inc ≠ 0) (hc : 1 + len ≤ n) : IO Unit := do
  let x : R^[n] := vec n (g X 93)
  let y : R^[n] := vec n (g X 94)
  let xmap : Layout h(len) h(n) := FinHTupleMap.strided1D off inc hb
  let ymap : Layout h(len) h(n) := FinHTupleMap.contiguous1D 1 hc
  let name := s!"{len} entries of {n} from {off} by {inc}"
  chunkSum1 T X C x xmap name
  chunkSum1 T X C y ymap s!"{len} entries of {n} from 1"
  chunkDot1 T X C x xmap y ymap s!"{name}, with a contiguous part"
  chunkDot1 T X C y ymap x xmap s!"{name}, a contiguous part with it"
  chunkDot1 T X C x xmap y xmap s!"{name}, both"

/-- `gemvRowsByChunks`, `gemvNewByChunksRef` and `gemvByChunksRef` (compiled as `Host.Ops.gemvRowsByChunksMat`, `gemvNewByChunks`, `gemvByChunks`, the forms of the
instances) over a row shape and a column shape, through row-major and column-major layouts of the matrix and of
the vectors. -/
def chunkGemv (T : Tally) (X : PrecOps R) (M : Host.MatCodes R) (L : Host.LibCodes R) (C : Host.ChunkCodes R)
    {rr rc : Rank}
    (rows : Shape rr) (cols : Shape rc) (name : String) : IO Unit := do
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
    same X s!"gemvRowsByChunks {name} {lname}" (Host.Ops.gemvRowsByChunksMat M L C A amap x xmap zero) (Ops.gemvRowsByChunks A amap x xmap zero)
    same X s!"gemvNewByChunksRef {name} {lname}" (Host.Ops.gemvNewByChunks M L C alpha A amap x xmap)
      (Ops.gemvNewByChunksRef alpha A amap x xmap zero)
    same X s!"gemvByChunksRef {name} {lname}, no beta" (Host.Ops.gemvByChunks M L C alpha none A amap x xmap y ymap hy)
      (Ops.gemvByChunksRef alpha none A amap x xmap y ymap hy zero)
    same X s!"gemvByChunksRef {name} {lname}, beta" (Host.Ops.gemvByChunks M L C alpha (some beta) A amap x xmap y ymap hy)
      (Ops.gemvByChunksRef alpha (some beta) A amap x xmap y ymap hy zero)
    T.launches.modify (· + 4)
    match C.gemvChunkN4 (Layout.dims1 amap).length with
    | some c =>
      check T X s!"gemvChunkN4 {name} {lname}" c ((cols.numel : Int), Env.ints (Layout.ints1 amap) _)
        (AnyBuf.ofTensor A, (AnyBuf.ofTensor (Layout.gather x xmap), ())) [rows.numel] zero true
        (expect := if an = 0 then none else some .i32In)
    | none => pure ()
  one arow (Layout.rowMajor cols) yrow hyrow "row/row/row"
  one acol (Layout.rowMajor cols) ycol hycol "col/row/col"
  one arow (Layout.colMajor cols) ycol hycol "row/col/col"
  one acol (Layout.colMajor cols) yrow hyrow "col/col/row"

/-- The reductions in the order of the host at one precision. -/
def chunkAll (T : Tally) (X : PrecOps R) (M : Host.MatCodes R) (L : Host.LibCodes R) (C : Host.ChunkCodes R) : IO Unit := do
  chunkReduce T X C h(0) "h(0)"
  chunkReduce T X C h(1) "h(1)"
  chunkReduce T X C h(2) "h(2)"
  chunkReduce T X C h(15) "h(15)"
  chunkReduce T X C h(16) "h(16)"
  chunkReduce T X C h(17) "h(17)"
  chunkReduce T X C h(31) "h(31)"
  chunkReduce T X C h(32) "h(32)"
  chunkReduce T X C h(33) "h(33)"
  chunkReduce T X C h(47) "h(47)"
  chunkReduce T X C h(48) "h(48)"
  chunkReduce T X C h(300) "h(300)"
  chunkReduce T X C h(1000) "h(1000)"
  chunkReduce T X C h(3, 5) "h(3, 5)"
  chunkReduce T X C h(4, 4) "h(4, 4)"
  chunkReduce T X C h(3, 0) "h(3, 0)"
  chunkReduce T X C h(17, 3) "h(17, 3)"
  chunkReduce T X C h(250, 4) "h(250, 4)"
  chunkReduce T X C h(1, 7) "h(1, 7)"
  chunkReduce T X C h(7, 1) "h(7, 1)"
  chunkReduce T X C h(5, 3, 4) "h(5, 3, 4)"
  chunkReduce T X C h(2, 1, 3, 1, 4) "h(2, 1, 3, 1, 4)"
  chunkReduce T X C h(3, 2, 2, 3, 2) "h(3, 2, 2, 3, 2)"
  -- eight axes: the column-major layout has more axes than the compiled members
  chunkReduce T X C h(2, 3, 2, 2, 3, 2, 2, 2) "h(2, 3, 2, 2, 3, 2, 2, 2)"
  chunkStrided T X C 100 17 5 1 (by decide) (by decide)
  chunkStrided T X C 100 33 0 3 (by decide) (by decide)
  chunkStrided T X C 100 16 4 6 (by decide) (by decide)
  chunkStrided T X C 100 1 99 1 (by decide) (by decide)
  chunkStrided T X C 100 0 7 2 (by decide) (by decide)
  chunkStrided T X C 2000 640 3 3 (by decide) (by decide)
  chunkGemv T X M L C h(4) h(5) "4 x 5"
  chunkGemv T X M L C h(1) h(7) "1 x 7"
  chunkGemv T X M L C h(5) h(15) "5 x 15"
  chunkGemv T X M L C h(5) h(16) "5 x 16"
  chunkGemv T X M L C h(5) h(17) "5 x 17"
  chunkGemv T X M L C h(2) h(33) "2 x 33"
  chunkGemv T X M L C h(3) h(300) "3 x 300"
  chunkGemv T X M L C h(7) h(1) "7 x 1"
  chunkGemv T X M L C h(0) h(5) "0 x 5"
  chunkGemv T X M L C h(3) h(0) "3 x 0"
  chunkGemv T X M L C h(2, 3) h(3, 2) "(2, 3) x (3, 2)"
  chunkGemv T X M L C h(5) h(2, 3, 4) "5 x (2, 3, 4)"

end

/-- The reductions in the order of the host at both precisions. -/
def runChunk : IO Unit := do
  let T ← Tally.new
  chunkAll T p32 Host.matCodes32 Host.codes32 Host.chunkCodes32
  chunkAll T p64 Host.matCodes64 Host.codes64 Host.chunkCodes64
  IO.println s!"host backend: {← T.launches.get} compiled launches of the reductions in the order of the host (sumByChunks, dotByChunks, sumByChunksDense, dotByChunksDense; gemvRowsByChunksMat, gemvNewByChunks, gemvByChunks on all shapes) agree with the interpreter bit for bit, and sumByChunks and dotByChunks with the sum written out; {← T.calls.get} calls of compiled code agree with the semantics; {← T.allIn.get} of the launches checked that way ran without bounds tests"

end NumLean.Tests.KernelLang.Host
