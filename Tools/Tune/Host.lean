module

public import NumLean
public import Benchmarks.Kernel.Host.Common
public import Benchmarks.Kernel.Host.TableLayouts

/-!
# The tuner of the host

`Host.Tuning.tuner`: measures, on this machine, **NumLean's generic loops** (`instTensorRingOpsOfArrayType`) and
**the compiled kernels** (`Host.tensorRingOps32`, `Host.tensorRingOps64`) for every method of `TensorRingOps`, and
the exact dispatches of the scatter-add and of `copySlice` against NumLean's loops (`moveOps`, class `fast`), at
both precisions, through layouts of the classes of `Host.Tuning.Cls`, at sizes that grow by factors of `1.5` and
`4/3`, and writes the breakpoints of a tuning file (`Host/Tuning.lean`). The entry `gemmPack` compares two
compiled variants instead: the matrix product with `B` read in place and with `B` packed into panels first
(`measurePack`; its "generic" column is the unpacked product). The entry `gemmRowBlock` is the size of the
blocks of rows of tiles of the packed product, the fastest of `rowBlockSizes` at `rowBlockN` (`rowBlockRows`; its raw
lines: the size, the time of one block, the time of the size).

**The breakpoint of a method and a class** is the measured work (or none: always the generic loop) of least loss:
the sum over the measured sizes of the log of the slowdown of the chosen implementation against the faster one
(`breaks`). The generic loops and the compiled kernels are measured at each size one after the other
(`measureWith`). `NUMLEAN_TUNE_RAW=<file>` writes every measurement to that file (`rawLines`), for the tuning data
of `Benchmarks/Tuning/`. The layouts (from `Benchmarks/Kernel/Host/TableLayouts.lean`):

| class | vectors | matrices | matrix products |
|---|---|---|---|
| `fast` | `Layout.rowMajor h(n)` | `Layout.rowMajor h(n, n)` | row-major, no batch |
| `strided` | `stride2 n` | `subMatrix n`, the vectors by `stride2 n` | `subMatrix n`, no batch |
| `many` | `Layout.rowMajor (colShape n)` | – | – |
| `other` | `Layout.colMajor h(n/4, 2, 2)` (three axes) | – | – |

**The complex scalars** (`Complex32`, `Complex64`): the same methods of `TensorRingOps` through the contiguous
layouts (the class `fast`; the complex dispatch reads only the floor of every method, `Host.Choice.ofFloors`),
NumLean's generic loops against `Host.Cx.tensorRingOps32`, `Host.Cx.tensorRingOps64`; the lines `c32 …`, `c64 …`.
`gemmCols`, `gemvRows` and the real action (`realScal`, `realAxpy`) are not measured.

The entries that are not measured (`many` and `other` of the matrix methods, a batch of products, `strided` of
`ger`) are not in the file and keep their default value. One thread; the time of a call is the best of three loops
of at least a millisecond. The whole run takes about a minute.
-/

@[expose] public section

namespace NumLean.Tools.Tune.Host

open NumLean NumLean.Tensor NumLean.KernelLang NumLean.KernelLang.Host
open NumLean.Benchmarks.Host NumLean.Benchmarks.Host.Table

/-- **The time of one call of `f`** in nanoseconds: the number of calls is doubled until a loop takes a
millisecond, then the best of three loops (`Benchmarks.Host.timeCall`). The state goes through every call. -/
@[specialize] def time {α : Type} (init : α) (f : α → α) (sink : α → Float) : IO Float := do
  let (best, x, _) ← timeCall 3 init f (calib := 1e6) (budget := 0)
  -- keeps the result alive
  if sink x == 1.2345e300 then IO.eprintln "."
  return best

/-- One measurement: the method, the class, the work, the time. -/
abbrev Row := Tuning.Op × Tuning.Cls × Nat × Float

section

-- the methods of `TensorRingOps` need only a ring with a conjugation: the same code measures the complex scalars
variable {R Rs : Type} [RingOps R] [Star R] [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [inst : TensorRingOps Rs R]

/-- **The methods on vectors at `n` entries of the class `cls`**, through the layout `L` of every operand, and from
`src` to `dst` for `tensorAxpySelf`. -/
@[inline] def vecOps (ofFloat : Float → R) (toFloat : R → Float) (cls : Tuning.Cls) (n : Nat)
    {r : Rank} (shape : Shape r) {N M : Nat} (L : Layout shape h(N)) (hL : L.Injective)
    (src dst : Layout shape h(M)) (hdst : dst.Injective) (hdis : Disjoint src.range dst.range) : IO (List Row) := do
  let a : R := ofFloat 0.001
  let one : R := ofFloat (1.0 + (← IO.rand 0 0).toFloat)
  let x : R^[N] := mk ofFloat N 1
  let y : R^[N] := mk ofFloat N 2
  let ones : R^[N] := Tensor.ofFn fun _ => one
  let tSum ← time (0 : Float) (fun acc => acc + toFloat (TensorRingOps.tensorSum x L)) id
  let tDot ← time (0 : Float) (fun acc => acc + toFloat (TensorRingOps.tensorDot x L y L)) id
  let tAxpy ← time (mk ofFloat N 2) (fun y => TensorRingOps.tensorAxpy a x L y L hL) (first toFloat)
  let tSelf ← time (mk ofFloat M 5) (fun d => TensorRingOps.tensorAxpySelf a d src dst hdst hdis) (first toFloat)
  let tScal ← time (mk ofFloat N 2) (fun y => TensorRingOps.tensorScal one y L hL) (first toFloat)
  let tMul ← time (mk ofFloat N 2) (fun y => TensorRingOps.tensorMul ones L y L hL) (first toFloat)
  return [(.sum, cls, n, tSum), (.dot, cls, n, tDot), (.axpy, cls, n, tAxpy), (.axpySelf, cls, n, tSelf),
    (.scal, cls, n, tScal), (.mul, cls, n, tMul)]

/-- The methods on vectors at `n` entries (a multiple of `4`) for every class. -/
@[specialize] def vecAll (ofFloat : Float → R) (toFloat : R → Float) (n0 : Nat) : IO (List Row) := do
  let n := n0 + (← IO.rand 0 0)
  let fast ← vecOps ofFloat toFloat .fast n0 h(n) (Layout.rowMajor h(n))
    (FinHTupleMap.Lemmas.injective_rowMajorMap h(n))
    (Layout.contiguous1D (len := n) (n := 2 * n) 0 (by omega)) (Layout.contiguous1D n (by omega))
    (FinHTupleMap.Lemmas.injective_contiguous1D n (by omega)) (halves_disjoint n)
  let strided ← vecOps ofFloat toFloat .strided n0 h(n) (stride2 n) (stride2_injective n) (stride2Lo n)
    (stride2Hi n) (stride2Hi_injective n) (stride2_disjoint n)
  let shape := colShape n
  let Lr : Layout shape h(shape.numel) := Layout.rowMajor shape
  let many ← vecOps ofFloat toFloat .many n0 shape Lr (FinHTupleMap.Lemmas.injective_rowMajorMap shape)
    (halfLo Lr) (halfHi Lr) (halfHi_injective (FinHTupleMap.Lemmas.injective_rowMajorMap shape)) (half_disjoint Lr)
  -- the class `other`: a column-major layout of three axes (a matrix stored by columns, two axes, is consecutive
  -- memory for the sums and dot products, `Layout.isColDense`, so it is not of this class)
  let shape3 : Shape (.prod .leaf (.prod .leaf .leaf)) := if n < 4 then h(n, 1, 1) else h(n / 4, 2, 2)
  let Lc : Layout shape3 h(shape3.numel) := Layout.colMajor shape3
  let other ← vecOps ofFloat toFloat .other n0 shape3 Lc (colMajor_injective shape3) (halfLo Lc) (halfHi Lc)
    (halfHi_injective (colMajor_injective shape3)) (half_disjoint Lc)
  return fast ++ strided ++ many ++ other

/-- **The matrix methods on `n x n` matrices of the class `cls`**: every matrix through `amap`, every vector
through `vmap`; the products without a batch. `ger` only for the class `fast` (every matrix is of that class for
it). -/
@[inline] def matOps (ofFloat : Float → R) (toFloat : R → Float) (cls : Tuning.Cls) (n0 n : Nat) (products : Bool)
    {AN XN : Nat} (amap : Layout (h(n).prod h(n)) h(AN)) (hamap : amap.Injective)
    (vmap : Layout h(n) h(XN)) (hvmap : vmap.Injective) : IO (List Row) := do
  let a : R := ofFloat 0.001
  let half : R := ofFloat 0.5
  let A : R^[AN] := mk ofFloat AN 3
  let B : R^[AN] := mk ofFloat AN 4
  let x : R^[XN] := mk ofFloat XN 1
  let y : R^[XN] := mk ofFloat XN 2
  let w := n0 * n0
  let mut rows : List Row := []
  let tGemv ← time (mk ofFloat XN 2)
    (fun y => TensorRingOps.tensorGemv false a (some half) A amap x vmap y vmap hvmap) (first toFloat)
  let tNew ← time (0 : Float)
    (fun acc => acc + first toFloat (TensorRingOps.tensorGemvNew false a A amap x vmap)) id
  rows := rows ++ [(.gemv, cls, w, tGemv), (.gemvNew, cls, w, tNew)]
  if cls == .fast then
    let tGer ← time (mk ofFloat AN 3) (fun A => TensorRingOps.tensorGer a x vmap y vmap A amap hamap) (first toFloat)
    rows := rows ++ [(.ger, cls, w, tGer)]
  if products then
    let pmap := amap.unitBatch
    have hpmap : pmap.Injective := FinHTupleMap.Lemmas.injective_unitBatch hamap
    let tGemm ← time (mk ofFloat AN 6)
      (fun C => TensorRingOps.tensorGemm false false a (some half) A pmap B pmap C pmap hpmap) (first toFloat)
    let tGemmNew ← time (0 : Float)
      (fun acc => acc + first toFloat (TensorRingOps.tensorGemmNew false false a A pmap B pmap)) id
    rows := rows ++ [(.gemm, cls, w * n0, tGemm), (.gemmNew, cls, w * n0, tGemmNew)]
  return rows

/-- The matrix methods on `n x n` matrices, of the classes `fast` and `strided`. -/
@[specialize] def matAll (ofFloat : Float → R) (toFloat : R → Float) (n0 : Nat) (products : Bool) :
    IO (List Row) := do
  let n := n0 + (← IO.rand 0 0)
  let fast ← matOps ofFloat toFloat .fast n0 n products (Layout.rowMajor (h(n).prod h(n)))
    (FinHTupleMap.Lemmas.injective_rowMajorMap _) (Layout.rowMajor h(n)) (FinHTupleMap.Lemmas.injective_rowMajorMap h(n))
  let strided ← matOps ofFloat toFloat .strided n0 n products (subMatrix n) (subMatrix_injective n) (stride2 n)
    (stride2_injective n)
  return fast ++ strided

end

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- **The data movement at `n0` entries** (a multiple of `4`), the class `fast` of the keys `scatterAdd` and
`copySlice`: the scatter-add of the sums of the rows of a row-major `n0/4 x 4` matrix (`dst[i] += src[i, j]`), and
`copySlice` of a column-major `n0/4 x 4` matrix into a row-major one (a transpose); both are calls that the
compiled launches serve. `compiled`: the dispatches of the host from the threshold `0` (`Host.scatterAddAuto`,
`Host.copySliceAuto`, through the compiled members `Fs`, `Fc`); otherwise NumLean's loops. -/
@[specialize] def moveOps (ofFloat : Float → R) (toFloat : R → Float)
    (Fs : Host.Family (fun p => (scatterRedN p).toKernel) R) (Fc : Host.Family (fun r => (updN .set r).toKernel) R)
    (compiled : Bool) (n0 : Nat) : IO (List Row) := do
  let a := n0 / 4 + (← IO.rand 0 0)
  let src : R^[(h(a, 4)).numel] := mk ofFloat _ 3
  let rm : Layout h(a, 4) h((h(a, 4)).numel) := FinHTupleMap.rowMajorMap h(a, 4)
  let cm : Layout h(a, 4) h((h(a, 4)).numel) := FinHTupleMap.colMajorMap h(a, 4)
  have hrm : rm.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap _
  let rows := FinHTupleMap.fstMap h(a) h(4)
  let tScatter ←
    if compiled then time (mk ofFloat a 5) (fun d => Host.scatterAddAuto Fs 0 src rm d rows) (first toFloat)
    else time (mk ofFloat a 5) (fun d => ArrayType.tensorScatterAdd src rm d rows) (first toFloat)
  let tCopy ←
    if compiled then time (mk ofFloat _ 6) (fun d => Host.copySliceAuto Fc 0 src cm d rm hrm) (first toFloat)
    else time (mk ofFloat _ 6) (fun d => ArrayType.copySlice src cm d rm hrm) (first toFloat)
  return [(.scatterAdd, .fast, n0, tScatter), (.copySlice, .fast, n0, tCopy)]

end

/-- The sizes of the vectors (multiples of `4`). -/
def vecSizes : List Nat :=
  [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
    12288, 16384, 24576, 32768, 65536, 131072]

/-- The sizes `n` of the matrices `n x n`; the products up to `128`. -/
def matSizes : List Nat := [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]

/-- The loss of a breakpoint on measurements `(work, generic, compiled)`: the sum over the measured works of
`log (chosen / best)`, where `chosen` is the compiled kernel from the work `b` on (`some b`) and the generic loop
below it (everywhere for `none`). `0` when the breakpoint chooses the faster one at every work. -/
def breakLoss (ms : Array (Nat × Float × Float)) (b : Option Nat) : Float :=
  ms.foldl (init := 0) fun acc (w, g, c) =>
    let t := match b with
      | some b => if w ≥ b then c else g
      | none => g
    acc + Float.log (t / min g c)

/-- **The breakpoint of one method and class** from its measurements, `(work, generic, compiled)`: of the measured
works and "never", the one of **least loss** (`breakLoss`: the summed log of the slowdown against the faster
implementation at every measured work). On a tie the larger breakpoint (the generic loop longer) wins.

Not "the smallest work from which the compiled kernel wins at every larger work" (the rule before 2026-11-22):
where both are bound by memory they are within the noise of each other, and one large size at which the compiled
kernel lost by a percent moved that breakpoint far up or removed it (on an i7-9750H `f32 axpySelf strided` came
out `24576` although the compiled kernel is 1.7 times faster from `1000` on; `Benchmarks/Tuning/README.md`). -/
def breaks (ms : List (Nat × Float × Float)) : Tuning.Breaks :=
  let ms := ms.toArray.qsort (fun a b => a.1 < b.1)
  -- candidates from "never" down to the smallest work; a candidate replaces the best only when clearly better
  let cands : List (Option Nat) := ms.toList.reverse.map fun (w, _, _) => some w
  let best := cands.foldl (init := ((none : Option Nat), breakLoss ms none)) fun (bb, bl) b =>
    let l := breakLoss ms b
    if l < bl - 1e-3 then (b, l) else (bb, bl)
  match best.1 with
  | some w => #[(w, 1)]
  | none => #[]

/-- The sizes `n` of the products `n x n x n` at which the packing of `B` is measured (`packRows`). -/
def packSizes : List Nat := [24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512]

/-- **The packing of `B` in the matrix product** at `n x n x n` (row-major operands, no batch): `Host.gemmNewTile`
with `B` read in place (`packFrom := never`, the variant `0` of the entry `gemmPack`) and with `B` packed into
panels (`packFrom := 0`, the variant `1`), one right after the other. The same bits either way
(`Host.Ops.Lemmas.getElem_tiledAuto`). -/
@[specialize] def packRows {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R] (L : Host.TileCodes R) (ofFloat : Float → R)
    (toFloat : R → Float) (n0 : Nat) : IO (Row × Row) := do
  let n := n0 + (← IO.rand 0 0)
  let A : R^[(h(n).prod h(n)).numel] := mk ofFloat _ 3
  let B : R^[(h(n).prod h(n)).numel] := mk ofFloat _ 4
  let a : R := ofFloat 0.001
  let pmap := (Layout.rowMajor (h(n).prod h(n))).unitBatch
  let plain : Host.TileCodes R := { L with packFrom := Host.Tuning.never }
  let packed : Host.TileCodes R := { L with packFrom := 0 }
  let tPlain ← time (0 : Float) (fun acc => acc + first toFloat (Host.gemmNewTile plain a A pmap B pmap)) id
  let tPacked ← time (0 : Float) (fun acc => acc + first toFloat (Host.gemmNewTile packed a A pmap B pmap)) id
  let w := n0 * n0 * n0
  return ((.gemmPack, .fast, w, tPlain), (.gemmPack, .fast, w, tPacked))

/-- The packing of `B` at every size of `packSizes`, at `Float32` (`f32`) or `Float64`: the rows of the variant
`0` (unpacked) and `1` (packed). -/
def measurePack (f32 : Bool) : IO (List Row × List Row) := do
  let mut g : List Row := []
  let mut c : List Row := []
  for n in packSizes do
    let (p, q) ← if f32 then packRows Host.tiles32 Float.toFloat32 Float32.toFloat n else packRows Host.tiles64 id id n
    g := g ++ [p]
    c := c ++ [q]
  return (g, c)

/-- The rows of tiles per block (`gemmRowBlock`) that the tuner tries, besides one block (`never`). -/
def rowBlockSizes : List Nat := [8, 16, 32, 64]

/-- The size `n` of the product `n x n x n` at which the blocks of rows are measured: large enough that the rows
of `A` do not stay in the cache from one panel of `B` to the next (one block: all of `A` read once per panel). -/
def rowBlockN : Nat := 1536

/-- **The blocks of rows of the packed matrix product** (`gemmRowBlock`): `Host.gemmNewTile` at
`rowBlockN x rowBlockN x rowBlockN` (row-major operands, `B` packed) with one block of every row of tiles and with
the blocks of `rowBlockSizes`, one right after the other. The same bits for every size of block
(`Gemm.Lemmas.getElem_tiledCP`). The rows: work the size of block (`never` for one block), the time of one block,
the time of the size. -/
@[specialize] def rowBlockRows {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R] (L : Host.TileCodes R) (ofFloat : Float → R)
    (toFloat : R → Float) : IO (List (Nat × Float)) := do
  let n := rowBlockN
  let A : R^[(h(n).prod h(n)).numel] := mk ofFloat _ 3
  let B : R^[(h(n).prod h(n)).numel] := mk ofFloat _ 4
  let a : R := ofFloat 0.001
  let pmap := (Layout.rowMajor (h(n).prod h(n))).unitBatch
  let mut out : List (Nat × Float) := []
  for mb in Host.Tuning.never :: rowBlockSizes do
    let L' : Host.TileCodes R := { L with packFrom := 0, rowBlock := mb }
    let t ← time (0 : Float) (fun acc => acc + first toFloat (Host.gemmNewTile L' a A pmap B pmap)) id
    out := out ++ [(mb, t)]
  return out

/-- **The line of `gemmRowBlock`** from the times of `rowBlockRows`: the fastest size of block, if it is more than
3% faster than one block (else no line: the default, one block), and the raw lines. -/
def rowBlockLine (prec : String) (ts : List (Nat × Float)) : String × String :=
  let t0 := (ts.head?.map (·.2)).getD 0
  let best := ts.foldl (init := (Host.Tuning.never, t0)) fun (b, tb) (mb, t) => if t < tb then (mb, t) else (b, tb)
  let line := if best.1 != Host.Tuning.never && best.2 < 0.97 * t0 then
      s!"{prec} gemmRowBlock fast {best.1}:1\n" else ""
  let raw := String.join (ts.map fun (mb, t) => s!"{prec} gemmRowBlock fast {mb} {t0} {t}\n")
  (line, raw)

/-- One implementation's three families of measurements: vectors, matrices, data movement. -/
structure Impl where
  vec : Nat → IO (List Row)
  mat : Nat → Bool → IO (List Row)
  move : Nat → IO (List Row)

/-- **The measurements of the generic loops and of the compiled kernels, interleaved**: at every size first the
one and then the other, so that both see the same state of the machine (the clock of a laptop drifts with its
temperature over the minutes of a run; measuring one implementation after the other biased the comparison). -/
def measureWith (gen comp : Impl) : IO (List Row × List Row) := do
  let mut g : List Row := []
  let mut c : List Row := []
  for n in vecSizes do
    g := g ++ (← gen.vec n) ++ (← gen.move n)
    c := c ++ (← comp.vec n) ++ (← comp.move n)
  for n in matSizes do
    g := g ++ (← gen.mat n (decide (n ≤ 128)))
    c := c ++ (← comp.mat n (decide (n ≤ 128)))
  return (g, c)

/-- The measurements of one precision (`f32` or not): the generic loops and the compiled kernels. -/
def measureAll (f32 : Bool) : IO (List Row × List Row) :=
  if f32 then
    measureWith
      { vec := vecAll (R := Float32) (inst := instTensorRingOpsOfArrayType) Float.toFloat32 Float32.toFloat
        mat := matAll (R := Float32) (inst := instTensorRingOpsOfArrayType) Float.toFloat32 Float32.toFloat
        move := moveOps (Rs := Buffer Float32) Float.toFloat32 Float32.toFloat scatterRedN.host32 updN.set.host32 false }
      { vec := vecAll (inst := Host.tensorRingOps32) Float.toFloat32 Float32.toFloat
        mat := matAll (inst := Host.tensorRingOps32) Float.toFloat32 Float32.toFloat
        move := moveOps (Rs := Buffer Float32) Float.toFloat32 Float32.toFloat scatterRedN.host32 updN.set.host32 true }
  else
    measureWith
      { vec := vecAll (R := Float64) (inst := instTensorRingOpsOfArrayType) id id
        mat := matAll (R := Float64) (inst := instTensorRingOpsOfArrayType) id id
        move := moveOps (Rs := Buffer Float64) id id scatterRedN.host64 updN.set.host64 false }
      { vec := vecAll (inst := Host.tensorRingOps64) id id
        mat := matAll (inst := Host.tensorRingOps64) id id
        move := moveOps (Rs := Buffer Float64) id id scatterRedN.host64 updN.set.host64 true }

/-- A complex number from a float: the float, and half of it as the imaginary part. -/
def c32 (x : Float) : Complex32 := ⟨x.toFloat32, (0.5 * x).toFloat32⟩

/-- A complex number from a float (see `c32`). -/
def c64 (x : Float) : Complex64 := ⟨x, 0.5 * x⟩

/-- The measurements of a complex scalar (`c32` or not) by NumLean's generic loops and by the compiled kernels
(`Host.Cx.tensorRingOps32`, `Host.Cx.tensorRingOps64`), interleaved: the methods of `TensorRingOps` only. -/
def measureComplex (is32 : Bool) : IO (List Row × List Row) :=
  let none3 : Nat → IO (List Row) := fun _ => pure []
  if is32 then
    measureWith
      { vec := vecAll (R := Complex32) (inst := instTensorRingOpsOfArrayType) c32 (·.re.toFloat)
        mat := matAll (R := Complex32) (inst := instTensorRingOpsOfArrayType) c32 (·.re.toFloat), move := none3 }
      { vec := vecAll (inst := Host.Cx.tensorRingOps32) c32 (·.re.toFloat)
        mat := matAll (inst := Host.Cx.tensorRingOps32) c32 (·.re.toFloat), move := none3 }
  else
    measureWith
      { vec := vecAll (R := Complex64) (inst := instTensorRingOpsOfArrayType) c64 (·.re)
        mat := matAll (R := Complex64) (inst := instTensorRingOpsOfArrayType) c64 (·.re), move := none3 }
      { vec := vecAll (inst := Host.Cx.tensorRingOps64) c64 (·.re)
        mat := matAll (inst := Host.Cx.tensorRingOps64) c64 (·.re), move := none3 }

/-- The raw measurements of one scalar as lines `prec op class work generic_ns compiled_ns`, for the file that
`NUMLEAN_TUNE_RAW` names (`Benchmarks/Tuning/`: the breakpoint rule can be judged again on them offline). -/
def rawLines (prec : String) (gen comp : List Row) : String := Id.run do
  let mut out := ""
  for (op, cls, w, tg) in gen do
    if let some (_, _, _, tc) := comp.find? fun (o, c, w', _) => o == op && c == cls && w' == w then
      out := out ++ s!"{prec} {op.name} {cls.name} {w} {tg} {tc}\n"
  return out

/-- The lines of one scalar `prec` of a tuning file from its measurements by the generic loops and by the compiled
kernels: every measured method and class of `classes`. -/
def lines (prec : String) (classes : List Tuning.Cls) (gen comp : List Row) : String := Id.run do
  let mut out := ""
  for op in Tuning.Op.all do
    for cls in classes do
      let g := gen.filter fun (o, c, _, _) => o == op && c == cls
      if g.isEmpty then continue
      let ms := g.filterMap fun (_, _, w, tg) =>
        (comp.find? fun (o, c, w', _) => o == op && c == cls && w' == w).map fun (_, _, _, tc) => (w, tg, tc)
      let b := breaks ms
      out := out ++ s!"{prec} {op.name} {cls.name}" ++ (if b.isEmpty then "" else " " ++ b.toText) ++ "\n"
  return out

/-- **The text of the tuning file of this machine**: the header, and a line for every measured method and class
of the real scalars, and for every measured method (class `fast`) of the complex scalars. -/
def tune (_device : String) : IO String := do
  let mut out := Tuning.header ++ "\n"
  let mut raw := ""
  for (prec, f32) in [("f32", true), ("f64", false)] do
    IO.eprintln s!"numleanTune: host {prec}: the generic loops and the compiled kernels"
    let (gen, comp) ← measureAll f32
    IO.eprintln s!"numleanTune: host {prec}: the matrix product with B packed and not"
    let (pgen, pcomp) ← measurePack f32
    out := out ++ lines prec Tuning.Cls.all (gen ++ pgen) (comp ++ pcomp)
    raw := raw ++ rawLines prec (gen ++ pgen) (comp ++ pcomp)
    IO.eprintln s!"numleanTune: host {prec}: the blocks of rows of the packed matrix product"
    let ts ← if f32 then rowBlockRows Host.tiles32 Float.toFloat32 Float32.toFloat else rowBlockRows Host.tiles64 id id
    let (l, r) := rowBlockLine prec ts
    out := out ++ l
    raw := raw ++ r
  -- the complex scalars choose by size only: the class `fast` (contiguous operands); `gemmCols` and `gemvRows`
  -- are not measured and keep their defaults
  for (prec, is32) in [("c32", true), ("c64", false)] do
    IO.eprintln s!"numleanTune: host {prec}: the generic loops and the compiled kernels"
    let (gen, comp) ← measureComplex is32
    out := out ++ lines prec [.fast] gen comp
    raw := raw ++ rawLines prec gen comp
  if let some f ← IO.getEnv "NUMLEAN_TUNE_RAW" then
    if f ≠ "" then
      IO.FS.writeFile f ("# prec op class work generic_ns compiled_ns\n" ++ raw)
      IO.eprintln s!"numleanTune: wrote the raw measurements to {f}"
  return out

/-- **The tuner of the host**: one device, this CPU (`Host.Tuning.device`). -/
def tuner : Tuning.Tuner where
  T := Host.Tuning.Tables
  spec := Host.Tuning.spec
  devices := do return [← Host.Tuning.device]
  tune := tune

end NumLean.Tools.Tune.Host
