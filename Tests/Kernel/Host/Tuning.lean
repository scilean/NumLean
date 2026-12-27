/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import Benchmarks.Kernel.Host.TableLayouts
meta import NumLean.Kernel.Host.Tuning.Built

/-!
# The tuning tables of the host

* **The default tables make the decisions of the measured thresholds**: `Host.Choice.ofTable` of
  `Host.Tuning.Tables.default` against a copy of the decisions before the tables (`old.choice`, the rules of
  `Choice.ofThresholds` of `Host/Auto.lean` before the tuning tables, with the numbers measured then), method by
  method, on shapes of one and two axes, contiguous, strided and column-major layouts, matrices and matrix products
  with and without a batch, and sizes around every threshold;
* the keys of the data movement and of the real action (`scatterAdd`, `copySlice`, `realScal`, `realAxpy`): their
  defaults are the thresholds measured before;
* the default tables of the complex scalars make the decisions of the cutoffs measured before the tables
  (`Host.Choice.ofFloors` against `old.sizeChoice`, the rules of `Host.Cx.choose`), and a line of a file changes
  the cutoff of its method;
* the text format: the default tables read back from their text are the same tables; a file of one line changes
  one entry and keeps the others; the errors of a file; the schedules of the format 2 (`par` lines, the default
  schedules, the team words of `ParMax`, the line `machine`) and the files of the format 1;
* **the tables of the build are a literal constant**: `Host.Tuning.current` is a definition whose value is made of
  constructors and numerals only (no read of a file or of the environment, no parser), and it is the tables of the
  built file (`Host.Tuning.builtText`) read over the default ones, also in the compiled program (`run`);
  `Tuning.builtSections`, `Tuning.parseBuilt`; `Tuning.loadFile` and `Tuning.fileIn` (the files of the tuner);
* that a new setting rebuilds the table and its importers, so that two modules of two settings cannot be imported
  together: `Tests/Kernel/Host/tuning-build.sh` (Lake, in a subprocess).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.TuningTest

open NumLean NumLean.Tensor NumLean.KernelLang NumLean.KernelLang.Host
open NumLean.Benchmarks.Host.Table

/-! ### The decisions before the tuning tables -/

namespace old

@[inline] def vecSmall {r : Rank} (shape : Shape r) (one strided many : Nat) (stridedOK : Bool) (rm : Unit → Bool) :
    Bool :=
  match shape with
  | .leaf e =>
    if e < one then true
    else if rm () then false
    else if stridedOK then decide (e < strided) else true
  | s =>
    if s.numel < one then true
    else if rm () then decide (s.numel < many) else true

@[inline] def matSmall {rr rc : Rank} (rows : Shape rr) (cols : Shape rc) (one many byColsFrom longFrom : Nat)
    (byCols rm rmA : Unit → Bool) : Bool :=
  match rows, cols with
  | .leaf I, .leaf J =>
    if byCols () then decide (I * J < byColsFrom)
    else if I != 0 && decide (longFrom ≤ J) && rm () then false
    else if I * J < one then true
    else if rm () then false else decide (I * J < many)
  | rows, cols =>
    if rows.numel * cols.numel < one then true
    else if rmA () then decide (rows.numel * cols.numel < many) else true

/-- The matrix product: the thresholds on the work of one matrix, a batch of matrices with room for a tile
(`tile`) decided as each of its matrices, a batch of matrices without room for a tile the generic loop. -/
@[inline] def mulSmall {rb ri rj rk : Rank} (tile : Nat → Nat → Bool) (bs : Shape rb) (is : Shape ri) (js : Shape rj)
    (ks : Shape rk) (one many : Nat) (plain : Unit → Bool) : Bool :=
  let w := is.numel * js.numel * ks.numel
  if bs.numel != 1 && !tile is.numel js.numel then true
  else if w < one then true
  else if plain () then false
  else decide (w < many)

/-- The decisions of the thresholds. The sum and the dot product count a matrix stored by columns as consecutive
memory (`Layout.isColDense`, `Ops/ReduceDense.lean`: they read it as the contiguous range), as `Host.Choice.ofTable`
does. -/
def choice (tile : Nat → Nat → Bool) (one strided many : Tuning.Op → Nat) : Choice where
  sum {_ _ shape} xmap :=
    vecSmall shape (one .sum) (strided .sum) (many .sum) false fun _ => Layout.isRowMajor xmap || Layout.isColDense xmap
  axpy {_ _ _ shape} xmap ymap :=
    vecSmall shape (one .axpy) (strided .axpy) (many .axpy) true fun _ => Layout.isRowMajor xmap && Layout.isRowMajor ymap
  axpySelf {_ _ shape} src dst :=
    vecSmall shape (one .axpySelf) (strided .axpySelf) (many .axpySelf) true fun _ => Layout.isRowMajor src && Layout.isRowMajor dst
  scal {_ _ shape} xmap := vecSmall shape (one .scal) (strided .scal) (many .scal) true fun _ => Layout.isRowMajor xmap
  dot {_ _ _ shape} xmap ymap :=
    vecSmall shape (one .dot) (strided .dot) (many .dot) false fun _ =>
      (Layout.isRowMajor xmap && Layout.isRowMajor ymap) || (Layout.isColDense xmap && Layout.isColDense ymap)
  mul {_ _ _ shape} xmap ymap :=
    vecSmall shape (one .mul) (strided .mul) (many .mul) false fun _ => Layout.isRowMajor xmap && Layout.isRowMajor ymap
  gemv {_ _ _ _ _ rows cols} amap xmap _ :=
    matSmall rows cols (one .gemv) (many .gemv) (one .gemvByCols) (one .dot) (fun _ => Ops.byCols amap)
      (fun _ => Layout.isRowMajor amap && Layout.isRowMajor xmap) fun _ => Layout.isRowMajor amap
  ger {_ _ _ _ _ rows cols} _ _ _ :=
    match rows, cols with
    | .leaf I, .leaf J => decide (I * J < (one .ger))
    | _, _ => true
  gemm {_ _ _ _ _ _ _ bs is js ks} amap bmap cmap :=
    mulSmall tile bs is js ks (one .gemm) (many .gemm) fun _ => Layout.plain amap && Layout.plain bmap && Layout.plain cmap
  gemvNew {_ _ _ _ rows cols} amap xmap :=
    matSmall rows cols (one .gemvNew) (many .gemvNew) (one .gemvByCols) (one .dot) (fun _ => Ops.byCols amap)
      (fun _ => Layout.isRowMajor amap && Layout.isRowMajor xmap) fun _ => Layout.isRowMajor amap
  gemmNew {_ _ _ _ _ _ bs is js ks} amap bmap :=
    mulSmall tile bs is js ks (one .gemmNew) (many .gemmNew) fun _ => Layout.plain amap && Layout.plain bmap

/-- The decisions of the complex scalars before the tuning tables (`Host.Cx.choose` of the cutoffs `c`): the first
structure below the cutoff of the method, by the size of the call only. -/
def sizeChoice (c : Tuning.Op → Nat) : Choice where
  sum {_ _ shape} _ := decide (shape.numel < c .sum)
  axpy {_ _ _ shape} _ _ := decide (shape.numel < c .axpy)
  axpySelf {_ _ shape} _ _ := decide (shape.numel < c .axpySelf)
  scal {_ _ shape} _ := decide (shape.numel < c .scal)
  dot {_ _ _ shape} _ _ := decide (shape.numel < c .dot)
  mul {_ _ _ shape} _ _ := decide (shape.numel < c .mul)
  gemv {_ _ _ _ _ rows cols} _ _ _ := decide (rows.numel * cols.numel < c .gemv ∨ rows.numel < c .gemvRows)
  ger {_ _ _ _ _ rows cols} _ _ _ := decide (rows.numel * cols.numel < c .ger)
  gemm {_ _ _ _ _ _ _ bs is js ks} _ _ _ :=
    decide (bs.numel * is.numel * js.numel * ks.numel < c .gemm ∨ js.numel < c .gemmCols)
  gemvNew {_ _ _ _ rows cols} _ _ := decide (rows.numel * cols.numel < c .gemvNew ∨ rows.numel < c .gemvRows)
  gemmNew {_ _ _ _ _ _ bs is js ks} _ _ :=
    decide (bs.numel * is.numel * js.numel * ks.numel < c .gemmNew ∨ js.numel < c .gemmCols)

/-- The cutoffs of the complex scalars measured before the tables (`2 ^ 63`: never the compiled kernel). -/
def complexCutoffs : Tuning.Op → Nat
  | .dot | .axpy | .scal | .mul => 512
  | .gemv | .gemm | .gemvNew => 2048
  | .gemmNew => 1024
  | .gemmCols | .gemvRows => 0
  | _ => 2 ^ 63

end old

/-! ### The comparison -/

/-- The sizes of the vectors: around every threshold. -/
def vecNs : List Nat :=
  [0, 1, 3, 4, 100, 127, 128, 129, 159, 160, 161, 255, 256, 257, 319, 320, 321, 383, 384, 385, 511, 512, 513,
    1999, 2000, 2001, 3999, 4000, 4001, 6999, 7000, 7001, 100000]

/-- The sizes `n` of the matrices `n x n`: around every threshold of `rows * cols` and of `n ^ 3`. -/
def matNs : List Nat := [0, 1, 2, 9, 10, 11, 15, 16, 17, 18, 19, 39, 40, 70, 71, 99, 100, 101, 386, 387, 388, 400]

/-- The decisions of the vector methods of two choices agree at `n` entries through the layout `L` of `shape`. -/
def vecSame (a b : Choice) {r : Rank} {shape : Shape r} {N : Nat} (L : Layout shape h(N)) : Bool :=
  a.sum L == b.sum L && a.axpy L L == b.axpy L L && a.axpySelf L L == b.axpySelf L L && a.scal L == b.scal L &&
    a.dot L L == b.dot L L && a.mul L L == b.mul L L

/-- The vector methods at every size of `vecNs`, through the four kinds of layouts. -/
def vecAll (a b : Choice) : Bool :=
  vecNs.all fun n =>
    vecSame a b (Layout.rowMajor h(n)) && vecSame a b (stride2 n) &&
      vecSame a b (Layout.rowMajor (colShape (4 * n))) && vecSame a b (Layout.colMajor (colShape (4 * n)))

/-- The matrix methods of two choices agree on the matrix `amap` (and the vectors `xmap`, `ymap`). -/
def matSame (a b : Choice) {rr rc : Rank} {rows : Shape rr} {cols : Shape rc} {AN XN YN : Nat}
    (amap : Layout (.prod rows cols) h(AN)) (xmap : Layout cols h(XN)) (ymap : Layout rows h(YN)) : Bool :=
  a.gemv amap xmap ymap == b.gemv amap xmap ymap && a.gemvNew amap xmap == b.gemvNew amap xmap &&
    a.ger ymap xmap amap == b.ger ymap xmap amap

/-- The matrix products of two choices agree on the operands `amap`, `bmap` and the destination `cmap`. -/
def mulSame (a b : Choice) {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}
    {AN BN CN : Nat} (amap : Layout (.prod bs (.prod is ks)) h(AN)) (bmap : Layout (.prod bs (.prod ks js)) h(BN))
    (cmap : Layout (.prod bs (.prod is js)) h(CN)) : Bool :=
  a.gemm amap bmap cmap == b.gemm amap bmap cmap && a.gemmNew amap bmap == b.gemmNew amap bmap

/-- The matrix methods at every size of `matNs`: row-major, sub-matrix and column-major matrices, rows of two axes,
products with and without a batch. -/
def matAll (a b : Choice) : Bool :=
  matNs.all fun n =>
    matSame a b (Layout.rowMajor (h(n).prod h(n))) (Layout.rowMajor h(n)) (Layout.rowMajor h(n)) &&
    matSame a b (subMatrix n) (stride2 n) (stride2 n) &&
    matSame a b (Layout.colMajor (h(n).prod h(n))) (Layout.rowMajor h(n)) (Layout.rowMajor h(n)) &&
    matSame a b (Layout.rowMajor ((colShape (4 * n)).prod h(n))) (Layout.rowMajor h(n))
      (Layout.rowMajor (colShape (4 * n))) &&
    matSame a b (Layout.colMajor ((colShape (4 * n)).prod h(n))) (Layout.rowMajor h(n))
      (Layout.rowMajor (colShape (4 * n))) &&
    mulSame a b (Layout.rowMajor (h(n).prod h(n))).unitBatch (Layout.rowMajor (h(n).prod h(n))).unitBatch
      (Layout.rowMajor (h(n).prod h(n))).unitBatch &&
    mulSame a b (subMatrix n).unitBatch (subMatrix n).unitBatch (subMatrix n).unitBatch &&
    mulSame a b (Layout.rowMajor (h(2).prod (h(n).prod h(n)))) (Layout.rowMajor (h(2).prod (h(n).prod h(n))))
      (Layout.rowMajor (h(2).prod (h(n).prod h(n)))) &&
    mulSame a b (Layout.rowMajor (h(2).prod (h(n).prod h(n)))) (Layout.rowMajor (h(2).prod (h(n).prod h(4))))
      (Layout.rowMajor (h(2).prod (h(n).prod h(4)))) &&
    mulSame a b (Layout.rowMajor (h(2).prod (h(4).prod h(n)))) (Layout.rowMajor (h(2).prod (h(n).prod h(n))))
      (Layout.rowMajor (h(2).prod (h(4).prod h(n))))

/-- The thresholds measured before the tables, for the class `fast` (both precisions), and the one of a matrix stored by columns. -/
def oldOne : Tuning.Op → Nat
  | .sum => 320 | .axpy => 128 | .axpySelf => 128 | .scal => 160 | .dot => 384 | .mul => 256 | .gemv => 10000
  | .ger => 256 | .gemm => 6000 | .gemvNew => 5000 | .gemmNew => 1000
  | .gemvByCols => 256 | _ => 0

/-- The thresholds measured before the tables, for the updates through a strided layout of one axis. -/
def oldStrided : Tuning.Op → Nat
  | .axpy => 512 | .axpySelf => 512 | .scal => 384 | _ => 0

/-- The thresholds measured before the tables, for the other calls a compiled kernel serves. -/
def oldMany : Tuning.Op → Nat
  | .sum => 4000 | .axpy => 2000 | .axpySelf => 2000 | .scal => 2000 | .dot => 7000 | .mul => 2000
  | .gemv => 150000 | .gemm => 16000 | .gemvNew => 150000 | .gemmNew => 8000 | _ => 0

/-- Room for a tile of the matrix product at `Float32` (`Ops.GemmTune.room`), as `Host.choice32` asks. -/
def tile32 (I J : Nat) : Bool := Host.gemmTune32.room I J

/-- Room for a tile of the matrix product at `Float64`, as `Host.choice64` asks. -/
def tile64 (I J : Nat) : Bool := Host.gemmTune64.room I J

/-- **A batch of matrices without room for a tile runs the generic loop**, whatever its work, in the decisions of
the build (`Host.choice64`): a batch of `8` products `(64 x 64) (64 x J)` with `J = 1, 4` and `(4 x 64) (64 x 64)`;
the same products alone (the rank-0 batch) and a batch of `8` products `64 x 64 x 64` run the compiled kernels. -/
def narrowBatchOK : Bool :=
  let c := choice64
  let r3 (b i j : Nat) := Layout.rowMajor (h(b).prod (h(i).prod h(j)))
  let r2 (i j : Nat) := (Layout.rowMajor (h(i).prod h(j))).unitBatch
  c.gemmNew (r3 8 64 64) (r3 8 64 1) == true && c.gemmNew (r3 8 64 64) (r3 8 64 4) == true &&
    c.gemmNew (r3 8 4 64) (r3 8 64 64) == true &&
    c.gemm (r3 8 64 64) (r3 8 64 4) (r3 8 64 4) == true &&
    c.gemmNew (r2 64 64) (r2 64 4) == false && c.gemmNew (r2 4 64) (r2 64 64) == false &&
    c.gemmNew (r3 8 64 64) (r3 8 64 64) == false && c.gemm (r3 8 64 64) (r3 8 64 64) (r3 8 64 64) == false

/-- **A matrix stored by columns with at least `32` rows runs the compiled kernel from the floor of `gemvByCols` on**, in both products and
for every number of columns; one with fewer rows does not. -/
def byColsOK : Bool :=
  [choice32, choice64].all fun c =>
    let new (i k : Nat) := c.gemvNew (Layout.colMajor h(i, k)) (Layout.rowMajor h(k))
    let upd (i k : Nat) := c.gemv (Layout.colMajor h(i, k)) (Layout.rowMajor h(k)) (Layout.rowMajor h(i))
    [new, upd].all fun f =>
      f 1000 1 == false && f 64 4 == false && f 64 3 == true && f 32 8 == false && f 31 9 == true && f 32 1 == true

/-- **A matrix of consecutive memory whose rows are as long as the compiled dot product asks for runs the compiled kernel**, from one row
on; one with shorter rows waits for the floor of the method. -/
def longRowsOK : Bool :=
  [choice32, choice64].all fun c =>
    let new (i k : Nat) := c.gemvNew (Layout.rowMajor h(i, k)) (Layout.rowMajor h(k))
    let upd (i k : Nat) := c.gemv (Layout.rowMajor h(i, k)) (Layout.rowMajor h(k)) (Layout.rowMajor h(i))
    [new, upd].all fun f => f 1 384 == false && f 4 1000 == false && f 1 383 == true && f 5 383 == true && f 0 1000 == true

/-- The default table of `Float32` makes the decisions of the thresholds measured before the tables, on one
thread: the schedule of the element-wise kernels serial (with it, a call that may be worth several threads takes the
compiled kernel whatever the thresholds, `Host.parWorth`). -/
def default32_same : Bool :=
  let a := Choice.ofTable (Tuning.Tables.default.f32.setSched .axpy .fast .serial) tile32
  let b := old.choice tile32 oldOne oldStrided oldMany
  vecAll a b && matAll a b

/-- The default table of `Float64` makes the decisions of the thresholds measured before the tables, on one
thread: the schedule of the element-wise kernels serial (with it, a call that may be worth several threads takes the
compiled kernel whatever the thresholds, `Host.parWorth`). -/
def default64_same : Bool :=
  let a := Choice.ofTable (Tuning.Tables.default.f64.setSched .axpy .fast .serial) tile64
  let b := old.choice tile64 oldOne oldStrided oldMany
  vecAll a b && matAll a b

/-- The default tables of the complex scalars make the decisions of the cutoffs measured before the tables. -/
def complex_same : Bool :=
  let b := old.sizeChoice old.complexCutoffs
  let c32 := Choice.ofFloors Tuning.Tables.default.c32.floors
  let c64 := Choice.ofFloors Tuning.Tables.default.c64.floors
  vecAll c32 b && matAll c32 b && vecAll c64 b && matAll c64 b


/-! ### The text format -/

/-- The default tables read back from their text. -/
def roundTrip : Bool :=
  match Tuning.Tables.default.parse Tuning.Tables.default.toText with
  | .ok ts => ts.toText == Tuning.Tables.default.toText
  | .error _ => false


/-- A file of one line over the default tables. -/
def oneLine : Except String Tuning.Tables :=
  Tuning.Tables.default.parse "# a comment\nnumlean-tuning 1\n\nf64 sum strided 64:0 1000:1\n"

/-- The line changes its entry and the floor of `sum`; the others keep their value. -/
def oneLineOK : Bool :=
  match oneLine with
  | .ok ts =>
    ts.f64.get .sum .strided == #[(64, 0), (1000, 1)] && ts.f64.get .sum .fast == #[(320, 1)] &&
      ts.f64.floor .sum == 320 && ts.f32.get .sum .strided == #[] &&
      ts.f64.variant .sum .strided 999 == 0 && ts.f64.variant .sum .strided 1000 == 1
  | .error _ => false

/-- The floor of a method follows a new first breakpoint below the others, and the class `other` of `dot` then
runs the compiled kernel. -/
def floorOK : Bool :=
  match Tuning.Tables.default.parse "numlean-tuning 1\nf32 dot other 50:1\n" with
  | .ok ts =>
    ts.f32.floor .dot == 50 &&
      (Choice.ofTable ts.f32 tile32).dot (Layout.colMajor h(4, 4, 4)) (Layout.colMajor h(4, 4, 4)) == false
  | .error _ => false

/-- The lines of the element-wise maps, which older files have and no launch reads, are skipped; an unknown method is refused. -/
def unreadOK : Bool :=
  (match Tuning.Tables.default.parse "numlean-tuning 1\nf64 map fast 64:1\nf32 zip fast 64:1\nf64 mapMax fast\n" with
    | .ok ts => ts.toText == Tuning.Tables.default.toText
    | .error _ => false) &&
  match Tuning.Tables.default.parse "numlean-tuning 1\nf64 mapp fast 64:1\n" with
  | .ok _ => false
  | .error _ => true

/-- A line without breakpoints: always the generic loop. -/
def emptyOK : Bool :=
  match Tuning.Tables.default.parse "numlean-tuning 1\nf64 axpy fast\n" with
  | .ok ts => ts.f64.get .axpy .fast == #[] && ts.f64.variant .axpy .fast 1000000 == 0
  | .error _ => false

/-- **The data movement and the real action**: the default thresholds of the scatter-add and of `copySlice` are
those measured before the tuning tables (`256` and `512` at both precisions), those of the real action on
`Complex64` (`20`, `16` in the table `c64`, none in `c32`), only the class `fast` has an entry, and a line of a
file moves the threshold of one precision. -/
def movementOK : Bool :=
  let d := Tuning.Tables.default
  let one (t : Tuning.Table) (op : Tuning.Op) (thr : Nat) : Bool :=
    t.get op .fast == #[(thr, 1)] && t.get op .strided == #[] && t.get op .many == #[] && t.get op .other == #[] &&
      t.floor op == thr
  one d.f32 .scatterAdd 256 && one d.f64 .scatterAdd 256 && one d.f32 .copySlice 512 && one d.f64 .copySlice 512 &&
    one d.c64 .realScal 20 && one d.c64 .realAxpy 16 && d.c32.floor .realScal == Tuning.never &&
    d.f64.floor .realScal == Tuning.never &&
    match d.parse "numlean-tuning 1\nf64 scatterAdd fast 4096:1\nf32 copySlice fast\nc64 realScal fast 64:1\n" with
    | .ok ts =>
      ts.f64.floor .scatterAdd == 4096 && ts.f32.floor .scatterAdd == 256 &&
        ts.f32.floor .copySlice == Tuning.never && ts.f64.floor .copySlice == 512 && ts.c64.floor .realScal == 64 &&
        ts.c64.floor .realAxpy == 16
    | .error _ => false

/-- Fails with the name of a check that is `false`. -/
def check (name : String) (b : Bool) : IO Unit :=
  unless b do throw <| IO.userError s!"Tuning: the check {name} failed"

/-- Whether a file is refused. -/
def refused (text : String) : Bool :=
  match Tuning.Tables.default.parse text with
  | .ok _ => false
  | .error _ => true


/-! ### The tables of the build -/

/-- **The tables of the built file**: those of its one section over the default tables, the default tables without
a section. -/
def fromBuilt : Option Tuning.Tables :=
  match Tuning.parseBuilt Host.Tuning.spec Host.Tuning.builtText with
  | .ok [] => some Tuning.Tables.default
  | .ok [(_, t)] => some t
  | _ => none

/-- The constants a literal of the tables may use: the constructors, the numerals and the array literals. -/
def literalConsts : List Lean.Name :=
  [``Tuning.Tables.mk, ``Tuning.Table.mk, ``List.toArray, ``Array, ``Prod, ``Nat, ``List.cons, ``Prod.mk,
    ``OfNat.ofNat, ``instOfNatNat, ``List.nil, ``Tuning.Sched, ``Tuning.Sched.mk, ``Tuning.ParPoint.mk,
    ``Tuning.ParMax.count, ``Tuning.ParMax.cores, ``Tuning.ParMax.l3, ``Tuning.ParMax.all, ``Tuning.ParMax.perL3]

-- `Host.Tuning.current` is a definition (not an opaque constant read when a program starts) whose value is a
-- literal of the tables.
open Lean Meta in
#eval show MetaM Unit from do
  let some (.defnInfo d) := (← getEnv).find? ``Host.Tuning.current
    | throwError "Host.Tuning.current is not a definition"
  for c in d.value.getUsedConstants do
    unless literalConsts.contains c do
      throwError "Host.Tuning.current is not a literal: it uses {c}"

-- The constant of the build is the table of its built file (under the interpreter).
#guard fromBuilt.map (·.toText) == some Host.Tuning.current.toText

-- The sections of a built file: comments before the first, the device of each, the lines of each.
#guard Tuning.builtSections "# c\n@device *\nnumlean-tuning 1\n" == [("*", "numlean-tuning 1\n\n")]
#guard Tuning.builtSections "# only comments\n" == []
#guard (Tuning.builtSections "@device a b\nx\n@device c\ny").map (·.1) == ["a b", "c"]
#guard (Tuning.parseBuilt Host.Tuning.spec "@device d\nnumlean-tuning 1\nf64 dot fast 7:1\n").toOption.map
  (·.map fun (d, t) => (d, t.f64.floor .dot, t.f32.floor .dot)) == some [("d", 7, 384)]
#guard (Tuning.parseBuilt Host.Tuning.spec "@device d\nnumlean-tuning 3\n").toOption.isNone

/-! ### The schedules (format 2) -/

-- the default schedules: the product on the performance cores from 2097152 multiply-adds, the element-wise
-- updates 32768 entries per thread at `Float64`, 65536 at `Float32` (stage 2), everything else serial
#guard Tuning.Tables.default.f64.schedOf .gemm .fast == { compute := ⟨2097152, .cores⟩ }
#guard Tuning.Tables.default.f32.schedOf .axpy .fast == { memory := ⟨65536, .cores⟩ }
#guard Tuning.Tables.default.f64.schedOf .axpy .fast == { memory := ⟨32768, .cores⟩ }
#guard Tuning.Tables.default.f32.schedOf .dot .fast == .serial
#guard Tuning.Tables.default.c64.schedOf .gemm .fast == .serial
-- the team words of `c/numlean_par.h`
#guard [Tuning.ParMax.count 7, .cores, .l3, .all, .perL3 2].map (·.word) == [7, 0x10000, 0x10001, 0x10002, 0x20002]
#guard ["7", "cores", "l3", "all", "2xl3", "x", "xl3"].map Tuning.ParMax.ofText? ==
  [some (.count 7), some .cores, some .l3, some .all, some (.perL3 2), none, none]
#guard (Tuning.ParPoint.team ⟨100, .cores⟩ 99, Tuning.ParPoint.team ⟨100, .cores⟩ 100,
  Tuning.ParPoint.team ⟨0, .cores⟩ 1000) == (1, 0x10000, 1)
-- a line `par` sets one end point or both; the machine line is kept; a file of version 1 is read
#guard (match Tuning.Tables.default.parse
    "numlean-tuning 2\nmachine model=X cores=4\nf32 gemv fast par memory=5000:2xl3\nf64 gemm fast par compute=0:1\n" with
  | .ok ts => ts.f32.schedOf .gemv .fast == { memory := ⟨5000, .perL3 2⟩ } && ts.f64.schedOf .gemm .fast == .serial &&
      ts.f32.schedOf .gemm .fast == { compute := ⟨2097152, .cores⟩ } && ts.machine == "model=X cores=4"
  | .error _ => false)
#guard (Tuning.Tables.default.parse "numlean-tuning 1\nf64 dot fast 7:1\n").toOption.map
  (fun ts => (ts.f64.floor .dot, ts.f64.schedOf .gemm .fast)) == some (7, { compute := ⟨2097152, .cores⟩ })
#guard (Tuning.Tables.default.parse "numlean-tuning 2\nf64 gemm fast par compute=1:many\n").toOption.isNone
#guard (Tuning.Tables.default.parse "numlean-tuning 2\nf64 gemm fast par speed=1:2\n").toOption.isNone
-- the text of tables with schedules and a machine reads back to the same tables
#guard (match Tuning.Tables.default.parse
    "numlean-tuning 2\nmachine m\nf32 gemv fast par memory=5000:3\nf64 gemm fast par compute=0:1\n" with
  | .ok ts => (Tuning.Tables.default.parse ts.toText).toOption.map (·.toText) == some ts.toText
  | .error _ => false)

-- the regimes of the matrix product (stage 3): the entries of the parallel regime, packing from one time the L3 cache
-- of a domain, blocks of 64 rows of tiles; the serial ones as before
#guard [Tuning.Tables.default.f32, Tuning.Tables.default.f64].all fun t =>
  t.floor .gemmPackPar == 100 && t.floor .gemmRowBlockPar == 64 && t.floor .gemmPack == 4194304 &&
    t.floor .gemmRowBlock == 32
-- a file of the parallel phase of the tuner (stage 3) is read and reads back to the same tables
#guard (match Tuning.Tables.default.parse
    ("numlean-tuning 2\nmachine m l3_min=33554432\nf32 gemm fast par compute=1000000:cores memory=0:1\n" ++
      "f32 gemmPack fast par compute=0:1 memory=262144:4\nf32 gemmRowBlockPar fast\nf32 gemmPackPar fast 200:1\n" ++
      "f64 gemmRowBlockPar fast 128:1\n") with
  | .ok ts => ts.f32.floor .gemmPackPar == 200 && ts.f32.floor .gemmRowBlockPar == Tuning.never &&
      ts.f64.floor .gemmRowBlockPar == 128 && ts.f64.floor .gemmPackPar == 100 &&
      ts.f32.schedOf .gemm .fast == { compute := ⟨1000000, .cores⟩ } &&
      (Tuning.Tables.default.parse ts.toText).toOption.map (·.toText) == some ts.toText
  | .error _ => false)
-- a file of format 2 written by the tuner of stage 1 (no lines of the parallel regime, a machine line without
-- `l3_min`) is read: the regime entries keep their defaults
#guard (match Tuning.Tables.default.parse
    ("numlean-tuning 2\nmachine model=AMD_Ryzen cpus=32 cores=16 l3=100663296 team=16 sysfs=1\n" ++
      "f32 gemmPack fast\nf32 gemmRowBlock fast 64:1\nf64 gemmPack fast 134217728:1\n" ++
      "f32 gemm fast par compute=2097152:cores memory=0:1\nf32 gemmPack fast par compute=0:1 memory=262144:4\n") with
  | .ok ts => ts.f32.floor .gemmPack == Tuning.never && ts.f32.floor .gemmRowBlock == 64 &&
      ts.f64.floor .gemmPack == 134217728 && ts.f32.floor .gemmPackPar == 100 && ts.f64.floor .gemmRowBlockPar == 64
  | .error _ => false)

/-! ### Files and directories, and the test -/

/-- **The test**: the checks above, and a file written and read back through `Tuning.loadFile` (a missing file
and a broken file give the default tables). -/
def run : IO Unit := do
  -- the default tables of the complex scalars make the decisions of the cutoffs measured before the tables
  check "complex_same" complex_same
  check "complexFile" (match Tuning.Tables.default.parse "numlean-tuning 1\nc64 dot fast 100:1\nc64 gemmCols fast 8:1\n" with
    | .ok ts => ts.c64.floor .dot == 100 && ts.c64.floor .gemmCols == 8 && ts.c32.floor .dot == 512 &&
        (Choice.ofFloors ts.c64.floors).dot (Layout.rowMajor h(100)) (Layout.rowMajor h(100)) == false &&
        (Choice.ofFloors ts.c64.floors).dot (Layout.rowMajor h(99)) (Layout.rowMajor h(99)) == true
    | .error _ => false)
  check "default32_same" default32_same
  check "default64_same" default64_same
  check "narrowBatch" narrowBatchOK
  check "byCols" byColsOK
  check "longRows" longRowsOK
  check "roundTrip" roundTrip
  check "oneLine" oneLineOK
  check "floor" floorOK
  check "unread" unreadOK
  check "empty" emptyOK
  check "movement" movementOK
  check "refused 0" (refused "")
  check "refused 1" (refused "numlean-tuning 3\n")
  check "refused 2" (refused "numlean-tuning 1\nf16 sum fast 1:1\n")
  check "refused 3" (refused "numlean-tuning 1\nf64 summ fast 1:1\n")
  check "refused 4" (refused "numlean-tuning 1\nf64 sum fastest 1:1\n")
  check "refused 5" (refused "numlean-tuning 1\nf64 sum fast 1:2\n")
  check "refused 6" (refused "numlean-tuning 1\nf64 sum fast 10:1 5:0\n")
  check "refused 7" (refused "numlean-tuning 1\nf64 sum fast 10\n")
  check "refused 8" (refused "numlean-tuning 1\nf64 sum\n")
  check "files 0" (Tuning.sanitize "AMD Ryzen 9 9950X3D 16-Core Processor" == "AMD_Ryzen_9_9950X3D_16-Core_Processor")
  check "files 1" (Tuning.sanitize "  " == "unknown")
  check "files 2" (Tuning.envName "host" == "NUMLEAN_TUNING_HOST")
  check "files 3" ((Tuning.fileIn Host.Tuning.spec "/c" "My CPU").toString == "/c/host/My_CPU/tuning-v2.txt")
  let dir : System.FilePath := ".lake/build/tuning-test"
  IO.FS.createDirAll dir
  let f := dir / "t.txt"
  IO.FS.writeFile f "numlean-tuning 1\nf32 gemm fast 77:1\n"
  let ts ← Tuning.loadFile Host.Tuning.spec f
  unless ts.f32.get .gemm .fast == #[(77, 1)] do throw <| IO.userError "Tuning: the file was not read"
  IO.FS.writeFile f "numlean-tuning 1\nf32 gemm fast x\n"
  let ts ← Tuning.loadFile Host.Tuning.spec f
  unless ts.toText == Tuning.Tables.default.toText do throw <| IO.userError "Tuning: a broken file was used"
  let ts ← Tuning.loadFile Host.Tuning.spec (dir / "missing.txt")
  unless ts.toText == Tuning.Tables.default.toText do throw <| IO.userError "Tuning: a missing file was used"
  -- the compiled program has the tables of the build, as the interpreter has
  unless fromBuilt.map (·.toText) == some Host.Tuning.current.toText do
    throw <| IO.userError "Tuning: the tables of the program are not those of the built file"
  IO.println "Tuning: ok"

end NumLean.Tests.KernelLang.Host.TuningTest
