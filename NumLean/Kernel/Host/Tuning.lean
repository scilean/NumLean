module

public import NumLean.Kernel.Tuning

/-!
# Tuning: the table that chooses between the generic loops and the compiled kernels

The tensor algebra of `Float32` and `Float64` (`Host.tensorRingOpsAuto32`, `Host.tensorRingOpsAuto64`,
`Host/Auto.lean`) runs every call either through NumLean's generic loops or through a compiled kernel. **Which
one is a tuning table**, like a compiler flag: chosen when the program starts and fixed for the whole run. The
same table holds the threshold of the ordered scatter-add (`Host.tensorScatterAddOpsAuto32`, `…64`, and of the
complex scalars, which run the real dispatch on their parts), of `copySlice` (`Host.tensorTypeAuto32`, `…64`) and
of the real action on `Complex64` tensors (`Complex64.realScalCode`, `realAxpyCode`).

* `Host.Tuning.Op`: the methods of `TensorRingOps`, and `scatterAdd`, `copySlice`, `realScal`, `realAxpy` (the
  exact dispatches of `TensorScatterAddOps`, of `TensorType.copySlice` and of the real action,
  `Host/ScatterAdd.lean`, `Host/Copy.lean`, `Host/RealAction.lean`);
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
  `ai/notes/kernel_host_benchmarks.md`). The complex scalars choose by the size of a call only
  (`Host.Choice.ofFloors`, `Host/Dispatch.lean`): their tables give the floor of every method, and the choice
  changes no bit;
* a text format (`Host.Tuning.Tables.toText`, `Host.Tuning.Tables.parse`): a header line, then one line per
  scalar, method and class, such as `f64 axpy strided 512:1`. Lines that a file does not have keep their value
  in the tables the file is read over (the default tables);
* `Host.Tuning.spec`: the tables as the tuning of the backend `host` (`Kernel/Tuning.lean`), and
  `Host.Tuning.device`: the device of the host, the model of its CPU;
* **`Host.Tuning.current`: the tables of this run**, read once when the program starts (an `initialize`) by
  `Tuning.load`: the setting is `NUMLEAN_TUNING_HOST`, else `NUMLEAN_TUNING` (`default`, `native` or a path; see
  `Kernel/Tuning.lean`). The tuner of the host (`Tools/Tune/Host.lean`, run by `numleanTune host`) measures the
  generic loops and the compiled kernels of this machine and writes its file.

**Determinism.** `Host.Tuning.current` has one value in a run, and the value is a function of the environment
variable and of the file: the same machine with the same setting computes the same bits in every run. Two
machines, or two settings, may compute different bits: the generic loops and the compiled kernels round
differently. Both satisfy the rounding laws, and the dispatch is lawful for **every** decision
(`Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`), so nothing is proved about the value of the tables and a
file cannot make a result wrong, only change its last bits within the bounds. For the logic,
`Host.Tuning.current` is an opaque constant. No machine is promised the bits of another, also not with the
default tables (the elementary functions of the C library, `exp`, `sin`, …, differ between machines).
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
(`Host/RealAction.lean`; equal to NumLean's loop, so speed only). `gemmPack` is read by the tables `f32` and
`f64` only: the work (`i * j * k`) from which the tiles of the matrix product read `B` from packed panels
(`Host.TileCodes.packFrom`, `Gemm.tiledCP`; the same bits, so speed only). `gemmRowBlock` is read by the tables
`f32` and `f64` only, and its floor is not a work: the rows of tiles that the packed product multiplies by every
panel of `B` before the next block of rows (`Host.TileCodes.rowBlock`, `Gemm.rowBlocks`; `never`: one block of
every row; the same bits, so speed only). -/
inductive Op where
  | sum | axpy | axpySelf | scal | dot | mul | gemv | ger | gemm | gemvNew | gemmNew | scatterAdd | copySlice
  | gemmCols | gemvRows | realScal | realAxpy | gemmPack | gemmRowBlock
  deriving Repr, DecidableEq, Inhabited

/-- The position of a method in a table. -/
@[inline] def Op.idx : Op → Nat
  | .sum => 0 | .axpy => 1 | .axpySelf => 2 | .scal => 3 | .dot => 4 | .mul => 5 | .gemv => 6 | .ger => 7
  | .gemm => 8 | .gemvNew => 9 | .gemmNew => 10 | .scatterAdd => 11 | .copySlice => 12 | .gemmCols => 13
  | .gemvRows => 14 | .realScal => 15 | .realAxpy => 16 | .gemmPack => 17 | .gemmRowBlock => 18

/-- The number of methods. -/
def Op.count : Nat := 19

/-- Every method, in the order of `Op.idx`. -/
def Op.all : List Op :=
  [.sum, .axpy, .axpySelf, .scal, .dot, .mul, .gemv, .ger, .gemm, .gemvNew, .gemmNew, .scatterAdd, .copySlice,
    .gemmCols, .gemvRows, .realScal, .realAxpy, .gemmPack, .gemmRowBlock]

/-- The name of a method in a tuning file: the name of the method of `TensorRingOps` (or `TensorScatterAddOps`)
without `tensor`; `copySlice` for the method of `TensorType`; `realScal`, `realAxpy` for the real action. -/
def Op.name : Op → String
  | .sum => "sum" | .axpy => "axpy" | .axpySelf => "axpySelf" | .scal => "scal" | .dot => "dot" | .mul => "mul"
  | .gemv => "gemv" | .ger => "ger" | .gemm => "gemm" | .gemvNew => "gemvNew" | .gemmNew => "gemmNew"
  | .scatterAdd => "scatterAdd" | .copySlice => "copySlice" | .gemmCols => "gemmCols" | .gemvRows => "gemvRows"
  | .realScal => "realScal" | .realAxpy => "realAxpy" | .gemmPack => "gemmPack"
  | .gemmRowBlock => "gemmRowBlock"

/-- The method of a name. -/
def Op.ofName? (s : String) : Option Op := Op.all.find? (·.name == s)

/-- **The class of the layouts of a call**, the second part of the key of a tuning entry. What a class is depends
on the method (`Host.Choice.ofTable`, `Host/Auto.lean`):

| method | `fast` | `strided` | `many` | `other` |
|---|---|---|---|---|
| `sum`, `dot`, `axpy`, `axpySelf`, `scal`, `mul` | one axis, every operand consecutive memory | one axis, an operand through strides | several axes, every operand consecutive memory | several axes, an operand not consecutive |
| `gemv`, `gemvNew` | a matrix (one axis of rows, one of columns), the matrix and the vector consecutive | a matrix, otherwise | rows or columns of several axes, the matrix consecutive | rows or columns of several axes, otherwise |
| `ger` | a matrix | – | – | rows or columns of several axes |
| `gemm`, `gemmNew` | no batch, every operand row-major from position `0` | no batch, otherwise | – | a batch |
| `scatterAdd`, `copySlice`, `realScal`, `realAxpy` | every call (only the floor is read) | – | – | – |
| complex tables (`c32`, `c64`): every method, `gemmCols`, `gemvRows` | every call (only the floor is read) | – | – | – |

"Consecutive memory" is `Layout.isRowMajor`: row-major strides from any offset. -/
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

/-- **A tuning table**: the breakpoints of every method and class (`entries`, at the position
`op.idx * 4 + cls.idx`), and for every method the work below which every class runs the generic loop
(`floors`). Made by `Table.ofEntries`, which computes the floors. -/
structure Table where
  /-- The breakpoints, `Op.count * 4` of them. -/
  entries : Array Breaks
  /-- The floors, one per method: the smallest work at which some class does not run the generic loop. -/
  floors : Array Nat
  deriving Inhabited, Repr

/-- The table of the given entries (`Op.count * 4` of them, at `op.idx * 4 + cls.idx`), with its floors. -/
def Table.ofEntries (entries : Array Breaks) : Table where
  entries
  floors := Op.all.toArray.map fun op =>
    Cls.all.foldl (init := never) fun acc cls =>
      match (entries.getD (op.idx * 4 + cls.idx) #[]).floor? with
      | some w => min acc w
      | none => acc

/-- The breakpoints of a method and a class. -/
@[inline] def Table.get (t : Table) (op : Op) (cls : Cls) : Breaks :=
  t.entries.getD (op.idx * 4 + cls.idx) #[]

/-- The table with the breakpoints of one method and class replaced. -/
def Table.set (t : Table) (op : Op) (cls : Cls) (b : Breaks) : Table :=
  Table.ofEntries (t.entries.set! (op.idx * 4 + cls.idx) b)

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
    | .gemmCols | .gemvRows | .realScal | .realAxpy => [#[], #[], #[], #[]]
  Table.ofEntries (Op.all.toArray.flatMap fun op => (per op).toArray)

/-- **The thresholds of the real scalars for the calls that the launches on the operands serve** (a shape of one
axis, a matrix of consecutive memory), and of `scatterAdd` and `copySlice`: the measured work below which the
generic loop is faster than the compiled kernel, with a margin (`ai/notes/kernel_host_benchmarks.md` has the
crossover table and how it was read). Measured at `Float32` and at `Float64`, with the same result. -/
def thresholdsOne : Op → Nat
  | .sum => 320 | .axpy => 128 | .axpySelf => 128 | .scal => 160 | .dot => 384 | .mul => 256 | .gemv => 10000
  | .ger => 256 | .gemm => 6000 | .gemvNew => 5000 | .gemmNew => 1000 | .scatterAdd => 256 | .copySlice => 512
  | .gemmPack => 4194304 | .gemmRowBlock => 32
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
  | .gemv => 150000 | .ger => 0 | .gemm => 60000 | .gemvNew => 150000 | .gemmNew => 60000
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
  deriving Inhabited, Repr

/-- **The table of the cutoffs of a complex scalar**: for each method the size from which a call runs the compiled
kernel (class `fast`), no breakpoint where it never does. The form in which `Host.Choice.ofFloors` reads it. -/
def Table.ofCutoffs (cs : List (Op × Nat)) : Table :=
  Table.ofEntries (Op.all.toArray.flatMap fun op =>
    #[match cs.lookup op with | some n => .from n | none => #[], #[], #[], #[]])

/-- **The cutoffs of `Complex32` on the host**, measured against NumLean's generic loops
(`Tests/Kernel/Host/ComplexBench.lean`, on a CPU with AVX-512; times of the compiled kernel and of the loops):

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

`Complex64` has the same (`ai/notes/kernel_host_benchmarks.md`, the section on the complex scalars). -/
def complexCutoffs32 : List (Op × Nat) :=
  [(.dot, 512), (.axpy, 512), (.scal, 512), (.mul, 512), (.gemv, 2048), (.gemm, 2048), (.gemvNew, 2048),
    (.gemmNew, 1024), (.gemmCols, 0), (.gemvRows, 0)]

/-- The cutoffs of `Complex64` on the host: those of `Complex32` (see `Host.Tuning.complexCutoffs32`), and the
real action (`Complex64.realScal`, `realAxpy`, `Host/RealAction.lean`): its compiled kernels were measured faster
than NumLean's loop from 20 and from 16 complex elements on. -/
def complexCutoffs64 : List (Op × Nat) := complexCutoffs32 ++ [(.realScal, 20), (.realAxpy, 16)]

/-- **The default tables**: the measured thresholds of the real scalars (`Host.Tuning.thresholdsOne`,
`thresholdsStrided`, `thresholdsMany`) and the cutoffs of the complex scalars (`Host.Tuning.complexCutoffs32`,
`complexCutoffs64`). -/
def Tables.default : Tables where
  f32 := Table.ofThresholds thresholdsOne thresholdsStrided thresholdsMany
  f64 := Table.ofThresholds thresholdsOne thresholdsStrided thresholdsMany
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

/-- The first line of a tuning file: the name and the version of the format. -/
def header : String := "numlean-tuning 1"

/-- The breakpoints as text: `w:v w:v …`. -/
def Breaks.toText (b : Breaks) : String :=
  " ".intercalate (b.toList.map fun (w, v) => s!"{w}:{v}")

/-- **The tables as a tuning file**: the header, then one line per scalar, method and class. -/
def Tables.toText (ts : Tables) : String := Id.run do
  let mut out := header ++ "\n"
  for (prec, t) in [("f32", ts.f32), ("f64", ts.f64), ("c32", ts.c32), ("c64", ts.c64)] do
    for op in Op.all do
      for cls in Cls.all do
        let b := t.get op cls
        out := out ++ s!"{prec} {op.name} {cls.name}" ++ (if b.isEmpty then "" else " " ++ b.toText) ++ "\n"
  return out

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

/-- **A tuning file read over the tables `base`**: the lines of the file replace their entries, the others keep
their value. Empty lines and lines that start with `#` are skipped. An error names the line. -/
def Tables.parse (base : Tables) (text : String) : Except String Tables := do
  let lines := (text.splitOn "\n").map words |>.filter fun ws => !ws.isEmpty && !(ws.head!.startsWith "#")
  match lines with
  | [] => throw "an empty file (no header)"
  | hd :: rest =>
    unless " ".intercalate hd == header do
      throw s!"the first line is not `{header}`"
    let mut ts := base
    for ws in rest do
      let line := " ".intercalate ws
      match ws with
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

/-! ### The tables of this run -/

/-- **The tables of the host as the tuning of a backend**: the backend `host`, the format `1`
(`Host.Tuning.header`), the default tables. -/
def spec : Tuning.Spec Tables where
  backend := "host"
  version := 1
  default := Tables.default
  parse := Tables.parse

/-- **The device of the host**: the model of the CPU (`model name` of `/proc/cpuinfo`), else `cpu`. -/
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

/-- **The tuning tables of this run**: `Tuning.load Host.Tuning.spec` on this device, run once when the program
starts (the module documentation has the settings). For the logic an opaque constant: nothing is proved about its
value, and every definition that reads it is lawful for every value. -/
initialize current : Tables ← do Tuning.load spec (← device)

end Tuning

end NumLean.KernelLang.Host
