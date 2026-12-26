/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.TuningFiles

/-!
# Tuning: the table that chooses between the generic loops and the compiled kernels

The tensor algebra of `Float32` and `Float64` (`Host.tensorRingOpsAuto32`, `Host.tensorRingOpsAuto64`,
`Host/Auto.lean`) runs every call either through NumLean's generic loops or through a compiled kernel. **Which
one is a tuning table**, like a compiler flag: chosen when NumLean is built and a constant of the library. The
same table holds the threshold of the ordered scatter-add (`Host.tensorScatterAddOpsAuto32`, `…64`, and of the
complex scalars, which run the real dispatch on their parts), of `copySlice` (`Host.tensorTypeAuto32`, `…64`) and
of the real action on `Complex64` tensors (`Complex64.realScalCode`, `realAxpyCode`).

* `Host.Tuning.Op`: the methods of `TensorRingOps`, and `scatterAdd`, `copySlice`, `realScal`, `realAxpy` (the
  exact dispatches of `TensorScatterAddOps`, of `TensorType.copySlice` and of the real action,
  `Host/ScatterAdd.lean`, `Host/CopyAuto.lean`, `Host/Complex/RealAction.lean`);
  `Host.Tuning.Cls`: **the class of the layouts of a call** (`fast`, `strided`, `many`, `other`; what each means
  for each method is in `Cls`);
* `Host.Tuning.Breaks`: for one method and one class, **the variant as a function of the work** of the call
  (piecewise constant: a sorted list of `work:variant` breakpoints). The variants are `0`, the generic loop,
  and `1`, the compiled kernel; the unit of work is that of `Host.Tuning.Table.ofThresholds`;
* `Host.Tuning.Table`: the breakpoints of every method and class, and for every method a **floor**, the work
  below which every class runs the generic loop, so that a small call is decided by one comparison without a
  look at its layouts;
* `Host.Tuning.Tables`: a table for `Float32`, `Float64`, `Complex32` and `Complex64` (`f32`, `f64`, `c32`,
  `c64`); `Host.Tuning.Tables.default`: **the default tables**, from the measured thresholds
  (`Host.Tuning.thresholdsOne`, …, `Host.Tuning.complexCutoffs32`; the crossover table is in
  `docs/performance/host.md`). The complex scalars choose by the size of a call only
  (`Host.Choice.ofFloors`, `Host/Dispatch.lean`): their tables give the floor of every method, and the choice
  changes no bit;
* `Host.Tuning.Sched`: **the schedule of a method and a class**, how many threads its launches may use: two end
  points (`ParPoint`), one for compute-bound and one for memory-bound work, each a floor of work and a team
  (`ParMax`) that is **relative to the machine** (`cores`, `l3`, `all`, `<k>xl3`, or a count), capped at run time
  by `NUMLEAN_THREADS`, the allowed CPUs and the free threads (`Host/Par.lean`). The matrix product uses the
  compute-bound end point. The two end points are there so that a later dispatch can choose between them, or
  interpolate, by the arithmetic intensity of a kernel (operations per byte, counted from its IR), and a tuner can
  measure both per machine, without a change of the format. **A schedule never changes a bit** (the launches it
  applies to are independent, `Host.Jit.launchWith`): a table made on another machine costs speed at worst;
* a text format (`Host.Tuning.Tables.toText`, `Host.Tuning.Tables.parse`), version 2: a header line, a line
  `machine …` (the machine the table was tuned on: CPU, vector features, topology), then one line per scalar,
  method and class, such as `f64 axpy strided 512:1`, and the schedules, such as
  `f64 gemm fast par compute=2097152:cores memory=0:1`. Lines that a file does not have keep their value in the
  tables the file is read over (the default tables); a file of version 1 is read as well (it has no schedule);
* `Host.Tuning.spec`: the tables as the tuning of the backend `host` (`Kernel/TuningFiles.lean`), and
  `Host.Tuning.device`: the device of the host, the model of its CPU;
* **`Host.Tuning.current`: the tables of this build** (`Kernel/Host/Tuning/Built.lean`), a literal constant made when
  NumLean is built from the setting `NUMLEAN_TUNING_HOST`, else `NUMLEAN_TUNING` (`default`, `native` or a path; see
  `Kernel/TuningFiles.lean`), which Lake reads. The tuner of the host (`Tools/Tune/Host.lean`, run by `numleanTune host`)
  measures the generic loops and the compiled kernels of this machine and writes its file; a build with the setting
  `native` (or the path of the file) bakes it in.

**Determinism.** `Host.Tuning.current` has one value per build of NumLean: every module that imports it and every
run of a program sees that value, and a new setting rebuilds NumLean's modules that import it. Two builds, or two
machines, may compute different bits: the generic loops and the compiled kernels round differently. Both satisfy
the rounding laws, and the dispatch is lawful for **every** decision
(`Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`), so nothing is proved about the value of the tables and a file
cannot make a result wrong, only change its last bits within the bounds. No machine is promised the bits of
another, also not with the default tables (the elementary functions of the C library, `exp`, `sin`, …, differ
between machines).
-/

@[expose] public section

namespace NumLean.KernelLang.Host

namespace Tuning

/-! ### Keys -/

/-- **The methods of `TensorRingOps`, and the exact data movement of the host** (`scatterAdd`: the method of
`TensorScatterAddOps`, `Host.scatterAddAuto`; `copySlice`: the method of `TensorType`, `Host.copySliceAuto`), the
first part of the key of a tuning entry. The dispatches of `scatterAdd` and `copySlice` are **equal** to NumLean's
loops (`Host.Lemmas.scatterAddAuto_eq`, `Host.Lemmas.copySliceAuto_eq`), so their entries change the speed only,
never a bit; they read only the floor of their method (`Table.floor`): from it on, the plan of the launch
decides. `gemmCols` and `gemvRows` are read by the complex tables only (`Host.Choice.ofFloors`): the columns
(`js.numel`) a matrix product and the rows (`rows.numel`) a matrix-vector product need for the compiled kernel,
besides their work. `realScal` and `realAxpy` are read by the table `c64` only: the number of complex elements
from which the real action on `Complex64` tensors (`Complex64.realScal`, `realAxpy`) runs its compiled kernel
(`Host/Complex/RealAction.lean`; equal to NumLean's loop, so speed only). `gemvByCols` is read by the tables `f32` and `f64` only: the work
(`rows * cols`) from which `gemv` and `gemvNew` run the compiled kernel for a matrix stored by columns with at least `32` rows (`Ops.colOK`),
whatever their own entries. `gemmPack` is read by the tables `f32` and `f64` only: the work (`i * j * k`) from which
the tiles of the matrix product read `B` from packed panels (`Ops.GemmTune.packFrom`, `Gemm.tiledCP`; the same
bits, so speed only). `gemmRowBlock` is read by the tables `f32` and `f64` only, and its floor is not a work:
the rows of tiles that the packed product multiplies by every panel of `B` before the next block of rows
(`Ops.GemmTune.rowBlock`, `Gemm.rowBlocks`; `never`: one block of every row; the same bits, so speed only).
`gemmPack` and `gemmRowBlock` are **the serial regime**: a product below the floor of the schedule `gemm fast`, or with
`NUMLEAN_THREADS=1`. `gemmPackPar` and `gemmRowBlockPar` are the same two decisions in **the parallel regime**, from that floor on in
a process with several threads, read by the tables `f32` and `f64` only:
the floor of `gemmPackPar` is not a work but **the footprint of `B` in percent of the L3 cache of a domain** of the
machine that runs (`Host.Par.l3Bytes`, the smallest L3 domain of the CPUs this process may use): `B` is packed
from `K * J * bytes * 100 ≥ floor * l3` on (`Ops.GemmTune.packParPct`); the floor of `gemmRowBlockPar` is the rows
of tiles per block of a parallel packed product (`Ops.GemmTune.rowBlockPar`). Both change the speed only. The regime says how `B`
is read, not how many threads run the tiles: their launches get a team by their work as all others do (`Host.Jit.launchTeam`), so a
product of the serial regime may run on several threads too. -/
inductive Op where
  | sum | axpy | axpySelf | scal | dot | mul | gemv | ger | gemm | gemvNew | gemmNew | scatterAdd | copySlice
  | gemmCols | gemvRows | realScal | realAxpy | gemmPack | gemmRowBlock
  | gemmPackPar | gemmRowBlockPar | gemvByCols
  deriving Repr, DecidableEq, Inhabited

/-- The position of a method in a table. -/
@[inline] def Op.idx : Op → Nat
  | .sum => 0 | .axpy => 1 | .axpySelf => 2 | .scal => 3 | .dot => 4 | .mul => 5 | .gemv => 6 | .ger => 7
  | .gemm => 8 | .gemvNew => 9 | .gemmNew => 10 | .scatterAdd => 11 | .copySlice => 12 | .gemmCols => 13
  | .gemvRows => 14 | .realScal => 15 | .realAxpy => 16 | .gemmPack => 17
  | .gemmRowBlock => 18 | .gemmPackPar => 19 | .gemmRowBlockPar => 20 | .gemvByCols => 21

/-- The number of methods. -/
def Op.count : Nat := 22

/-- Every method, in the order of `Op.idx`. -/
def Op.all : List Op :=
  [.sum, .axpy, .axpySelf, .scal, .dot, .mul, .gemv, .ger, .gemm, .gemvNew, .gemmNew, .scatterAdd, .copySlice,
    .gemmCols, .gemvRows, .realScal, .realAxpy, .gemmPack, .gemmRowBlock, .gemmPackPar,
    .gemmRowBlockPar, .gemvByCols]

/-- The name of a method in a tuning file: the name of the method of `TensorRingOps` (or `TensorScatterAddOps`)
without `tensor`; `copySlice` for the method of `TensorType`; `realScal`, `realAxpy` for the real action. -/
def Op.name : Op → String
  | .sum => "sum" | .axpy => "axpy" | .axpySelf => "axpySelf" | .scal => "scal" | .dot => "dot" | .mul => "mul"
  | .gemv => "gemv" | .ger => "ger" | .gemm => "gemm" | .gemvNew => "gemvNew" | .gemmNew => "gemmNew"
  | .scatterAdd => "scatterAdd" | .copySlice => "copySlice" | .gemmCols => "gemmCols" | .gemvRows => "gemvRows"
  | .realScal => "realScal" | .realAxpy => "realAxpy"
  | .gemmPack => "gemmPack" | .gemmRowBlock => "gemmRowBlock" | .gemmPackPar => "gemmPackPar"
  | .gemmRowBlockPar => "gemmRowBlockPar" | .gemvByCols => "gemvByCols"

/-- The method of a name. -/
def Op.ofName? (s : String) : Option Op := Op.all.find? (·.name == s)

/-- **The class of the layouts of a call**, the second part of the key of a tuning entry. What a class is depends
on the method (`Host.Choice.ofTable`, `Host/Auto.lean`):

| method | `fast` | `strided` | `many` | `other` |
|---|---|---|---|---|
| `sum`, `dot`, `axpy`, `axpySelf`, `scal`, `mul` | one axis, every operand consecutive memory | one axis, an operand through strides | several axes, every operand consecutive memory | several axes, an operand not consecutive |
| `gemv`, `gemvNew` | a matrix (one axis of rows, one of columns), the matrix and the vector consecutive | a matrix, otherwise (stored by columns: `gemvByCols`) | rows or columns of several axes, the matrix consecutive | rows or columns of several axes, otherwise |
| `ger` | a matrix | – | – | rows or columns of several axes |
| `gemm`, `gemmNew` | every operand row-major from position `0` | otherwise | – | – |
| `scatterAdd`, `copySlice`, `realScal`, `realAxpy`, `gemvByCols` | every call (only the floor is read) | – | – | – |
| complex tables (`c32`, `c64`): every method, `gemmCols`, `gemvRows` | every call (only the floor is read) | – | – | – |

"Consecutive memory" is `Layout.isRowMajor`: row-major strides from any offset. A matrix-vector product of the class `fast` whose rows have
as many entries as the floor of `dot` runs the compiled kernel below its own floor too (`Host.matSmall`). -/
inductive Cls where
  | fast | strided | many | other
  deriving Repr, DecidableEq, Inhabited

/-- The position of a class in the entries of a method. -/
@[inline] def Cls.idx : Cls → Nat
  | .fast => 0 | .strided => 1 | .many => 2 | .other => 3

/-- Every class, in the order of `Cls.idx`. -/
def Cls.all : List Cls := [.fast, .strided, .many, .other]

/-- The name of a class in a tuning file. -/
def Cls.name : Cls → String
  | .fast => "fast" | .strided => "strided" | .many => "many" | .other => "other"

/-- The class of a name. -/
def Cls.ofName? (s : String) : Option Cls := Cls.all.find? (·.name == s)

/-! ### Entries and tables -/

/-- The number of variants: `0` is NumLean's generic loop, `1` the compiled kernel. -/
def variants : Nat := 2

/-- **The variant as a function of the work of a call**: breakpoints `(w, v)`, sorted by `w` and without a
repeated `w`; a call of work `work` runs the variant of the last breakpoint with `w ≤ work`, and the variant `0`
(the generic loop) below the first. No breakpoint: always the generic loop. -/
abbrev Breaks := Array (Nat × Nat)

/-- The variant of the breakpoints from the position `i` on, `v` the variant before them. A loop of its own,
not a `for`: the dispatch must not allocate a closure. -/
def Breaks.variantFrom (b : Breaks) (work i v : Nat) : Nat :=
  if h : i < b.size then
    let (w, x) := b[i]
    if w ≤ work then b.variantFrom work (i + 1) x else v
  else v
termination_by b.size - i

/-- The variant of a call of work `work` (see `Breaks`). -/
@[inline] def Breaks.variant (b : Breaks) (work : Nat) : Nat := b.variantFrom work 0 0

/-- The smallest work at which the variant is not `0`, or `none`. -/
def Breaks.floor? (b : Breaks) : Option Nat :=
  (b.find? fun (_, v) => v != 0).map (·.1)

/-- A floor larger than every work (the number of entries of a storage is below `2 ^ 62`): the method always runs
the generic loop. -/
def never : Nat := 2 ^ 62

/-! ### The schedule: how many threads a launch may use -/

/-- **At most how many threads a launch may use**, relative to the machine that runs, never an absolute number
measured elsewhere (`c/numlean_par.h`): a table made on a 32-thread machine is then sensible on a 4-core box and on
a 192-core server. The pool caps it further at run time by `NUMLEAN_THREADS` (or its default), the allowed CPUs and
the threads that are free. In a tuning file: `n`, `cores`, `l3`, `all`, `<k>xl3`. -/
inductive ParMax where
  /-- At most `n` threads (`n ≥ 2`; `1` or `0`: the calling thread alone). -/
  | count (n : Nat)
  /-- The performance cores this process may run on (all cores on a machine that is not hybrid). -/
  | cores
  /-- The cores of the largest L3 domain (a CCD of AMD, the whole chip of most Intel parts). -/
  | l3
  /-- Every logical CPU this process may run on (with the SMT siblings). -/
  | all
  /-- `k` threads per L3 domain. -/
  | perL3 (k : Nat)
  deriving Repr, DecidableEq, Inhabited

/-- **The team word of `ParMax`**, the argument of the C (`Host.Call`, `numlean_par_for`): a count below `2 ^ 16`,
the symbolic values from `2 ^ 16` on (`NUMLEAN_PAR_CORES`, …, `NUMLEAN_PAR_PER_L3 + k` of `c/numlean_par.h`). -/
def ParMax.word : ParMax → Nat
  | .count n => min n 65535
  | .cores => 0x10000
  | .l3 => 0x10001
  | .all => 0x10002
  | .perL3 k => 0x20000 + min k 65535

/-- `ParMax` in a tuning file. -/
def ParMax.toText : ParMax → String
  | .count n => toString n
  | .cores => "cores"
  | .l3 => "l3"
  | .all => "all"
  | .perL3 k => s!"{k}xl3"

/-- `ParMax` of its text. -/
def ParMax.ofText? (s : String) : Option ParMax :=
  match s with
  | "cores" => some .cores
  | "l3" => some .l3
  | "all" => some .all
  | _ =>
    if s.endsWith "xl3" then ((s.dropEnd 3).toString.toNat?).map .perL3
    else s.toNat?.map .count

/-- **One end point of a schedule**: from the work `floor` on (`0`: never) a launch may use the threads of `max`;
below it, the calling thread alone. The unit of work is that of the method (`Table.ofThresholds`: multiply-adds
for the matrix products, entries for the operations on vectors). `floor` is meant as some multiple of the cost of a
launch of the pool (≈ 1 to 6 µs on the machine the defaults were measured on) in the serial time of that work, so
that a tuner can compute it again on a machine whose cores and launches have other speeds. -/
structure ParPoint where
  /-- The work from which the launch may use several threads; `0`: never. -/
  floor : Nat
  /-- At most how many threads. -/
  max : ParMax
  deriving Repr, DecidableEq, Inhabited

/-- Never several threads. -/
def ParPoint.serial : ParPoint := ⟨0, .count 1⟩

/-- **The team word of a launch of work `work`** at this end point: `max.word` from the floor on, else `1`. -/
@[inline] def ParPoint.team (p : ParPoint) (work : Nat) : Nat :=
  if p.floor != 0 && p.floor ≤ work then p.max.word else 1

/-- `floor:max` in a tuning file. -/
def ParPoint.toText (p : ParPoint) : String := s!"{p.floor}:{p.max.toText}"

/-- **The schedule of a method and a class: two end points**, one for compute-bound work (many operations per byte
of memory: the tiles of a matrix product) and one for memory-bound work (an update of a vector, a copy, a
packing), whose threads scale very differently between machines (a desktop saturates its memory with a few cores,
a server with many). A launch uses the end point of its kind; a later dispatch may interpolate between the two by
the arithmetic intensity of a kernel (operations per byte, counted from its IR), without a change of the format.
**A schedule never changes a bit**: the launches it applies to are independent (`Host.Jit.launchWith`), so a wrong value costs speed
only.

Who reads them: the JIT takes the team of every launch from `axpy fast`, memory-bound (`Host.Jit.launchTeam`), and the matrix product
its regime from the floor of `gemm fast`, compute-bound (`Host.gemmTuneOf`); the team of that line is not read (the most threads of
`axpy fast` bound every launch). Every other schedule of a file is kept and not read. -/
structure Sched where
  /-- The end point of compute-bound work. -/
  compute : ParPoint := .serial
  /-- The end point of memory-bound work. -/
  memory : ParPoint := .serial
  deriving Repr, DecidableEq, Inhabited

/-- The schedule that never uses several threads. -/
def Sched.serial : Sched := {}

/-- **A tuning table**: the breakpoints of every method and class (`entries`, at the position
`op.idx * 4 + cls.idx`), for every method the work below which every class runs the generic loop
(`floors`), and the schedule of every method and class (`sched`, at the same positions as `entries`). Made by
`Table.ofEntries`, which computes the floors. -/
structure Table where
  /-- The breakpoints, `Op.count * 4` of them. -/
  entries : Array Breaks
  /-- The floors, one per method: the smallest work at which some class does not run the generic loop. -/
  floors : Array Nat
  /-- The schedules, `Op.count * 4` of them (missing ones: serial). -/
  sched : Array Sched := #[]
  deriving Inhabited, Repr

/-- The table of the given entries (`Op.count * 4` of them, at `op.idx * 4 + cls.idx`), with its floors. -/
def Table.ofEntries (entries : Array Breaks) (sched : Array Sched := #[]) : Table where
  entries
  floors := Op.all.toArray.map fun op =>
    Cls.all.foldl (init := never) fun acc cls =>
      match (entries.getD (op.idx * 4 + cls.idx) #[]).floor? with
      | some w => min acc w
      | none => acc
  sched

/-- The breakpoints of a method and a class. -/
@[inline] def Table.get (t : Table) (op : Op) (cls : Cls) : Breaks :=
  t.entries.getD (op.idx * 4 + cls.idx) #[]

/-- The table with the breakpoints of one method and class replaced. -/
def Table.set (t : Table) (op : Op) (cls : Cls) (b : Breaks) : Table :=
  Table.ofEntries (t.entries.set! (op.idx * 4 + cls.idx) b) t.sched

/-- **The schedule of a method and a class** (serial when the table has none). -/
def Table.schedOf (t : Table) (op : Op) (cls : Cls) : Sched := t.sched.getD (op.idx * 4 + cls.idx) .serial

/-- The table with the schedule of one method and class replaced. -/
def Table.setSched (t : Table) (op : Op) (cls : Cls) (sc : Sched) : Table :=
  let i := op.idx * 4 + cls.idx
  let full := if t.sched.size < Op.count * 4 then t.sched ++ Array.replicate (Op.count * 4 - t.sched.size) Sched.serial
    else t.sched
  { t with sched := full.set! i sc }

/-- **The floor of a method**: below this work every class runs the generic loop. Not inlined, and the table is
borrowed (`@&`), so that a dispatch does not count the references of the table (its value is shared by every
thread, and its counts are atomic). The dispatches that compare the work with one number (`scatterAdd`,
`copySlice`) read it directly. -/
@[noinline] def Table.floor (t : @& Table) (op : Op) : Nat := t.floors.getD op.idx never

/-- **The variant of a call** of the method `op`, of the class `cls` and of the work `work`. -/
@[inline] def Table.variant (t : Table) (op : Op) (cls : Cls) (work : Nat) : Nat :=
  (t.get op cls).variant work

/-- **Whether a call of the method `op` and of the work `work` is below the floor** of the method: the first
question of a dispatch: `work < t.floor op` (the lookup written out, so that the dispatch is one call). Not
inlined, the table borrowed (see `Table.floor`). -/
@[noinline] def Table.below (t : @& Table) (op : Op) (work : @& Nat) : Bool := work < t.floors.getD op.idx never

/-- **Whether the work `work` is below the floor of `op` in the floors `fs`** of a table (`Table.floors`), inlined:
the decision of a dispatch that reads the floors only, from an array computed once (`Host.Choice.ofFloors`). -/
@[inline] def belowFloor (fs : Array Nat) (op : Op) (work : Nat) : Bool := work < fs.getD op.idx never

/-- **Whether a call runs the generic loop**: its variant is `0`. Not inlined, the table borrowed (see
`Table.below`). -/
@[noinline] def Table.generic (t : @& Table) (op : Op) (cls : Cls) (work : @& Nat) : Bool :=
  t.variant op cls work == 0

/-- One breakpoint from `w` on to the compiled kernel. -/
def Breaks.from (w : Nat) : Breaks := #[(w, 1)]

/-- **The table of three sets of thresholds**, the form in which the defaults were measured: for every method the
work below which the generic loop runs (`0` sends every call to the compiled kernels). `one` is for the class
`fast`, `strided` for the class `strided` of the updates on vectors (`tensorAxpy`, `tensorAxpySelf`,
`tensorScal`), `many` for the class `many` and for the class `strided` of the matrix-vector and matrix products;
`scatterAdd` and `copySlice` read `one` (class `fast`, the only one they read). A class with no threshold always
runs the generic loop. Every threshold other than `one` is applied from `max one t` on: no call below `one` looks
at its layouts. The unit of work: the entries of the shape for the operations on vectors, `rows * cols` for
`tensorGemv`, `tensorGemvNew` and `tensorGer`, `i * j * k`, the number of multiply-adds, for `tensorGemm` and
`tensorGemmNew`, the indices or entries for `scatterAdd` and `copySlice`. -/
def Table.ofThresholds (one strided many : Op → Nat) : Table :=
  let vec (op : Op) (stridedOK : Bool) : List Breaks :=
    [.from (one op), if stridedOK then .from (max (one op) (strided op)) else #[], .from (max (one op) (many op)),
      #[]]
  let mat (op : Op) : List Breaks :=
    [.from (one op), .from (max (one op) (many op)), .from (max (one op) (many op)), #[]]
  let mul (op : Op) : List Breaks := [.from (one op), .from (max (one op) (many op)), #[], #[]]
  let per : Op → List Breaks
    | .sum => vec .sum false
    | .axpy => vec .axpy true
    | .axpySelf => vec .axpySelf true
    | .scal => vec .scal true
    | .dot => vec .dot false
    | .mul => vec .mul false
    | .gemv => mat .gemv
    | .ger => [.from (one .ger), #[], #[], #[]]
    | .gemm => mul .gemm
    | .gemvNew => mat .gemvNew
    | .gemmNew => mul .gemmNew
    | .scatterAdd => [.from (one .scatterAdd), #[], #[], #[]]
    | .copySlice => [.from (one .copySlice), #[], #[], #[]]
    | .gemmPack => [.from (one .gemmPack), #[], #[], #[]]
    | .gemmRowBlock => [.from (one .gemmRowBlock), #[], #[], #[]]
    | .gemmPackPar => [.from (one .gemmPackPar), #[], #[], #[]]
    | .gemmRowBlockPar => [.from (one .gemmRowBlockPar), #[], #[], #[]]
    | .gemvByCols => [.from (one .gemvByCols), #[], #[], #[]]
    | .gemmCols | .gemvRows | .realScal | .realAxpy => [#[], #[], #[], #[]]
  Table.ofEntries (Op.all.toArray.flatMap fun op => (per op).toArray)

/-- **The thresholds of the real scalars for the calls that the launches on the operands serve** (a shape of one
axis, a matrix of consecutive memory), and of `scatterAdd` and `copySlice`: the measured work below which the
generic loop is faster than the compiled kernel, with a margin (`docs/performance/host.md` has the
crossover table and how it was read). Measured at `Float32` and at `Float64`, with the same result. -/
def thresholdsOne : Op → Nat
  | .sum => 320 | .axpy => 128 | .axpySelf => 128 | .scal => 160 | .dot => 384 | .mul => 256 | .gemv => 10000
  | .ger => 256 | .gemm => 6000 | .gemvNew => 5000 | .gemmNew => 1000 | .scatterAdd => 256 | .copySlice => 512
  | .gemmPack => 4194304 | .gemmRowBlock => 32
  | .gemmPackPar => 100 | .gemmRowBlockPar => 64
  | .gemvByCols => 256
  | _ => 0

/-- **The thresholds of the real scalars for the updates through a strided layout of one axis** (`tensorAxpy`,
`tensorAxpySelf`, `tensorScal`; the other methods are not read). -/
def thresholdsStrided : Op → Nat
  | .axpy => 512 | .axpySelf => 512 | .scal => 384
  | _ => 0

/-- **The thresholds of the real scalars for the other calls that a compiled kernel serves** (consecutive memory
through a shape of several axes; a matrix through strides): these launches normalise the axes of their layouts,
gather an operand or walk it by strides. -/
def thresholdsMany : Op → Nat
  | .sum => 4000 | .axpy => 2000 | .axpySelf => 2000 | .scal => 2000 | .dot => 7000 | .mul => 2000
  | .gemv => 150000 | .ger => 0 | .gemm => 16000 | .gemvNew => 150000 | .gemmNew => 8000
  | _ => 0

/-- **The tables of the float scalars**: of the real scalars, and of the complex ones. -/
structure Tables where
  /-- `Float32` on `Buffer Float32`. -/
  f32 : Table
  /-- `Float64` on `Buffer Float64`. -/
  f64 : Table
  /-- `Complex32` on `Buffer Complex32` (`Host.Choice.ofFloors`: the floor of every method). -/
  c32 : Table
  /-- `Complex64` on `Buffer Complex64`. -/
  c64 : Table
  /-- **The machine the tables were tuned on**: the line `machine …` of the file (the model of the CPU, its
  vector features and the topology of the machine, `Host.Par.describeMachine`), empty for the default tables. Read by
  people and tools only (`numleanTune` reports a table of another machine); nothing dispatches on it. -/
  machine : String := ""
  deriving Inhabited, Repr

/-- **The table of the cutoffs of a complex scalar**: for each method the size from which a call runs the compiled
kernel (class `fast`), no breakpoint where it never does. The form in which `Host.Choice.ofFloors` reads it. -/
def Table.ofCutoffs (cs : List (Op × Nat)) : Table :=
  Table.ofEntries (Op.all.toArray.flatMap fun op =>
    #[match cs.lookup op with | some n => .from n | none => #[], #[], #[], #[]])

/-- **The cutoffs of `Complex32` on the host**, measured against NumLean's generic loops
(`Benchmarks/Kernel/Host/ComplexBench.lean`, on a CPU with AVX-512; times of the compiled kernel and of the loops):

* `dot`: 0.49 us against 0.60 to 0.76 us at `n = 1000`, 0.12 us against 0.05 us at `n = 64`;
* `axpy`, `scal`, `mul`: 0.58 to 0.77 us against 0.73 to 0.83 us at `n = 1000`, 0.23 us against 0.05 us at
  `n = 64`;
* `gemv`, `gemvNew` (by strips from 8 rows on): 1.9 us and 1.5 us against 2.6 us for `64 x 64`, 1.1 us and 0.7 us
  against 0.25 us for `16 x 16`;
* `gemm`, `gemmNew` (by strips from 16 columns on): 2.7 us and 1.9 us against 4 to 6 us for `16 x 16 x 16`;
* `sum`, `axpySelf`, `ger`: the compiled kernels were not faster at any size (`sum` is the same serial fold;
  `axpySelf` gathers its source; `ger` computes the outer product into a buffer of its own first): not listed,
  they always run the loops;
* `gemmCols`, `gemvRows`: `0`, no condition besides the size.

`Complex64` has the same (`docs/performance/host.md`, the section on the complex scalars). -/
def complexCutoffs32 : List (Op × Nat) :=
  [(.dot, 512), (.axpy, 512), (.scal, 512), (.mul, 512), (.gemv, 2048), (.gemm, 2048), (.gemvNew, 2048),
    (.gemmNew, 1024), (.gemmCols, 0), (.gemvRows, 0)]

/-- The cutoffs of `Complex64` on the host: those of `Complex32` (see `Host.Tuning.complexCutoffs32`), and the
real action (`Complex64.realScal`, `realAxpy`, `Host/Complex/RealAction.lean`): its compiled kernels were measured faster
than NumLean's loop from 20 and from 16 complex elements on. -/
def complexCutoffs64 : List (Op × Nat) := complexCutoffs32 ++ [(.realScal, 20), (.realAxpy, 16)]

/-- **The default schedules of the real scalars** (`Sched`); every other method and class runs on the calling
thread. Which numbers were measured, and where:

* `gemm fast`, compute-bound end point, whose floor alone is read (the regime of the product, `Sched`): from `2097152` multiply-adds (`n = 128` for a square product) on **all
  the performance cores** (`cores`). Measured on an AMD Ryzen 9 9950X3D (16 cores, two L3 domains,
  `Benchmarks/Kernel/Host/ParBench.lean`): the parallel tiles break even at about `n = 64` to `100` (`0.3` to `1`
  million multiply-adds; at `n = 64` they are 1.3 to 1.6 times slower, at `n = 100` 1.4 to 1.7 times faster) and
  gain 1.8 to 2.5 times at `n = 128`, 2.9 to 3.8 times at `n = 160`, 5 to 10 times from `n = 288` on. The floor is
  about four times the measured break-even, a margin for a machine whose launches cost more (the pool's launch
  costs 1 to 6 µs here). The team `cores` is relative: on another machine it is its own performance cores.
* `axpy fast`, memory-bound end point, read as **the work per thread of every launch** (`Host.teamPer`, `Host.Jit.launchTeam`; the work
  of a launch is its operations, `Kernel.work`, divided by those of an entry of an update, `Work.entryOps`): `Float64` 32768 entries per thread,
  `Float32` 65536 (the same bytes), at most all the performance cores. Measured on the AMD Ryzen 9 9950X3D (an update of `double`s
  over the pool, `docs/performance/host.md`, stage 2): the best team had 32 to 64 thousand entries per thread at every size; at
  `Float32` 32768 made contiguous `axpy` and `scal` of `10^5` entries 18 to 33 percent slower than one thread, 65536 keeps them on
  one thread.
* The other end points: serial.

**The regimes of the matrix product** (`Ops.GemmTune.packs`; the entries, not the schedules, of `gemmPack`,
`gemmRowBlock`, `gemmPackPar`, `gemmRowBlockPar`): a product whose tiles may use several threads packs `B` when its
footprint is at least `gemmPackPar` percent of the L3 cache of a domain (default `100`: the cache of one domain),
in blocks of `gemmRowBlockPar` rows of tiles (default `64`); a serial product packs from the work `gemmPack`
(default `4194304`, `161^3`, as before) in blocks of `gemmRowBlock` (default `32`). Measured on the AMD Ryzen 9
9950X3D (16 threads, L3 domains of 96 and 32 MB, `docs/performance/host.md`): packed panels lose in
parallel while `B` fits the caches (`f32` `n = 1000`: 2150 against 3090 GFLOP/s, `f64` `2000`, 32 MB: 1580 against
1600) and win once it does not (`f32` `4000`, 64 MB: 3390 against 3060; `f64` `4000`, 128 MB: 1440 against 850),
the crossover between one and two times the smaller domain (32 MB). The default `100` packs from one time on: on
a machine whose L3 is small the panels pay early (on an i7-9750H, L3 12 MB, they halved the time of a single thread
at `f32` `2000`, `Benchmarks/Tuning/README.md`), so the default errs towards packing, which costs a few percent where it is not needed, and never packs where
the footprint is below the cache. The blocks of `64` rows were the fastest at `3000` and `4000` at both
precisions (one block: 2910 and 860 GFLOP/s at `4000`). The tuner measures all four per machine. -/
def defaultSched (t : Table) (elemPer : Nat) : Table :=
  (t.setSched .gemm .fast { compute := ⟨2097152, .cores⟩ }).setSched .axpy .fast { memory := ⟨elemPer, .cores⟩ }

/-- **The default tables**: the measured thresholds of the real scalars (`Host.Tuning.thresholdsOne`,
`thresholdsStrided`, `thresholdsMany`) and the cutoffs of the complex scalars (`Host.Tuning.complexCutoffs32`,
`complexCutoffs64`). -/
def Tables.default : Tables where
  f32 := defaultSched (Table.ofThresholds thresholdsOne thresholdsStrided thresholdsMany) 65536
  f64 := defaultSched (Table.ofThresholds thresholdsOne thresholdsStrided thresholdsMany) 32768
  c32 := Table.ofCutoffs complexCutoffs32
  c64 := Table.ofCutoffs complexCutoffs64

/-- The table of a scalar by its name in a tuning file (`f32`, `f64`, `c32`, `c64`). -/
def Tables.get? (ts : Tables) : String → Option Table
  | "f32" => some ts.f32
  | "f64" => some ts.f64
  | "c32" => some ts.c32
  | "c64" => some ts.c64
  | _ => none

/-- The tables with the table of a scalar replaced. -/
def Tables.set? (ts : Tables) (prec : String) (t : Table) : Option Tables :=
  match prec with
  | "f32" => some { ts with f32 := t }
  | "f64" => some { ts with f64 := t }
  | "c32" => some { ts with c32 := t }
  | "c64" => some { ts with c64 := t }
  | _ => none

/-! ### The text format -/

/-- The first line of a tuning file: the name and the version of the format. Version 2 added the lines `par` and
`machine`; a file of version 1 (`numlean-tuning 1`, without them) is read as well. -/
def header : String := "numlean-tuning 2"

/-- The first line of a file of the format 1, which version 2 reads. -/
def header1 : String := "numlean-tuning 1"

/-- The breakpoints as text: `w:v w:v …`. -/
def Breaks.toText (b : Breaks) : String :=
  " ".intercalate (b.toList.map fun (w, v) => s!"{w}:{v}")

/-- The line of a schedule: `<prec> <op> <cls> par compute=<floor>:<max> memory=<floor>:<max>`. -/
def Sched.toLine (prec : String) (op : Op) (cls : Cls) (sc : Sched) : String :=
  s!"{prec} {op.name} {cls.name} par compute={sc.compute.toText} memory={sc.memory.toText}"

/-- **The tables as a tuning file**: the header, the line `machine …` when the tables have one, then one line per
scalar, method and class, and a line `par` for every schedule that is not serial here or in the default tables (so
that the file, read over the default tables, gives these tables). -/
def Tables.toText (ts : Tables) : String := Id.run do
  let mut out := header ++ "\n"
  unless ts.machine.isEmpty do out := out ++ s!"machine {ts.machine}\n"
  for (prec, t) in [("f32", ts.f32), ("f64", ts.f64), ("c32", ts.c32), ("c64", ts.c64)] do
    let d := (Tables.default.get? prec).getD t
    for op in Op.all do
      for cls in Cls.all do
        let b := t.get op cls
        out := out ++ s!"{prec} {op.name} {cls.name}" ++ (if b.isEmpty then "" else " " ++ b.toText) ++ "\n"
        let sc := t.schedOf op cls
        if sc != .serial || d.schedOf op cls != .serial then out := out ++ Sched.toLine prec op cls sc ++ "\n"
  return out

/-- An end point `<floor>:<max>` of a line `par`. -/
def parsePoint (s : String) : Except String ParPoint :=
  match s.splitOn ":" with
  | [f, m] =>
    match f.toNat?, ParMax.ofText? m with
    | some f, some m => .ok ⟨f, m⟩
    | _, _ => .error s!"not an end point `floor:max` (max: a number, `cores`, `l3`, `all` or `<k>xl3`): {s}"
  | _ => .error s!"not an end point `floor:max`: {s}"

/-- One breakpoint `w:v`. -/
def parseBreak (s : String) : Except String (Nat × Nat) :=
  match s.splitOn ":" with
  | [w, v] =>
    match w.toNat?, v.toNat? with
    | some w, some v =>
      if v < variants then .ok (w, v) else .error s!"the variant {v} does not exist (there are {variants})"
    | _, _ => .error s!"not a breakpoint `work:variant`: {s}"
  | _ => .error s!"not a breakpoint `work:variant`: {s}"

/-- The words of a line, without empty ones. -/
def words (line : String) : List String :=
  (line.split (fun c => c == ' ' || c == '\t' || c == '\r')).toList.map (·.toString) |>.filter (· ≠ "")

/-- The methods that a tuning file of the format `2` may have and that no launch reads: the element-wise maps, whose Lean loop runs
below `KernelOps.loopBelow`. -/
def unreadOps : List String := ["map", "zip", "mapMax"]

/-- **A tuning file read over the tables `base`**: the lines of the file replace their entries, the others keep
their value. Empty lines, lines that start with `#` and lines of a method that no launch reads (`unreadOps`) are skipped. An
error names the line. -/
def Tables.parse (base : Tables) (text : String) : Except String Tables := do
  let lines := (text.splitOn "\n").map words |>.filter fun ws => !ws.isEmpty && !(ws.head!.startsWith "#")
  match lines with
  | [] => throw "an empty file (no header)"
  | hd :: rest =>
    unless " ".intercalate hd == header || " ".intercalate hd == header1 do
      throw s!"the first line is not `{header}` (or `{header1}`)"
    let mut ts := base
    for ws in rest.filter fun ws => !unreadOps.contains (ws.getD 1 "") do
      let line := " ".intercalate ws
      match ws with
      | "machine" :: m => ts := { ts with machine := " ".intercalate m }
      | prec :: op :: cls :: "par" :: pts =>
        let some t := ts.get? prec | throw s!"unknown scalar `{prec}` in `{line}`"
        let some op' := Op.ofName? op | throw s!"unknown method `{op}` in `{line}`"
        let some cls' := Cls.ofName? cls | throw s!"unknown class `{cls}` in `{line}`"
        let mut sc := t.schedOf op' cls'
        for w in pts do
          match w.splitOn "=" with
          | ["compute", v] =>
            match parsePoint v with
            | .ok q => sc := { sc with compute := q }
            | .error e => throw s!"{e} in `{line}`"
          | ["memory", v] =>
            match parsePoint v with
            | .ok q => sc := { sc with memory := q }
            | .error e => throw s!"{e} in `{line}`"
          | _ => throw s!"a schedule is `compute=floor:max memory=floor:max`, not `{w}`, in `{line}`"
        let some ts' := ts.set? prec (t.setSched op' cls' sc) | throw s!"unknown scalar `{prec}`"
        ts := ts'
      | prec :: op :: cls :: bs =>
        let some t := ts.get? prec | throw s!"unknown scalar `{prec}` in `{line}`"
        let some op' := Op.ofName? op | throw s!"unknown method `{op}` in `{line}`"
        let some cls' := Cls.ofName? cls | throw s!"unknown class `{cls}` in `{line}`"
        let mut b : Breaks := #[]
        for s in bs do
          match parseBreak s with
          | .ok p =>
            if b.any (·.1 ≥ p.1) then throw s!"the breakpoints are not increasing in `{line}`"
            b := b.push p
          | .error e => throw s!"{e} in `{line}`"
        let some ts' := ts.set? prec (t.set op' cls' b) | throw s!"unknown scalar `{prec}`"
        ts := ts'
      | _ => throw s!"a line needs a scalar, a method and a class: `{line}`"
    return ts

/-! ### The tables as the tuning of a backend -/

/-- **The tables of the host as the tuning of a backend**: the backend `host`, the format `2`
(`Host.Tuning.header`; its files are `tuning-v2.txt`), the default tables. -/
def spec : Tuning.Spec Tables where
  backend := "host"
  version := 2
  default := Tables.default
  parse := Tables.parse

/-- **The device of the host**: the model of the CPU (`model name` of `/proc/cpuinfo`), else `cpu`. The tuner names
its file by it; the build reads the file of the CPU of the machine that builds (`lakefile.lean`, the same rule). -/
def device : IO String := do
  try
    let text ← IO.FS.readFile "/proc/cpuinfo"
    for line in text.splitOn "\n" do
      if line.startsWith "model name" then
        match line.splitOn ":" with
        | _ :: rest => return (":".intercalate rest).trimAscii.toString
        | [] => pure ()
    return "cpu"
  catch _ => return "cpu"

end Tuning

end NumLean.KernelLang.Host
