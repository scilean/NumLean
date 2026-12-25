/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.System
public import NumLean.Kernel.Host.Team
public import NumLean.Kernel.Machine.OpCount
public import NumLean.Kernel.Run.Launch
public import NumLean.Kernel.Run.Memo
public import NumLean.Storage.HostScalar
public import NumLean.Storage.Uninit

/-!
# The launch of a kernel through its entry

**A prepared kernel** `Host.Jit.Prepared k`: the kernel, what a launch must know of it (`Facts`, computed at the
first launch), a name for the messages, and a cell (`Host.Jit.Cell`): the entry of each precision (`Host/Jit/Entry.lean`),
found at the first launch of that precision by the text of the kernel and read with one load afterwards. Every field
is computed from the kernel or proved to be: the cell is `Cell.new name k` (`Prepared.cell_eq`), so a prepared
kernel of `k` cannot hold the cell of another kernel. `Prepared.ofKernelMemo k` is the prepared kernel of the kernel
object `k`, made once per object (by the memo of the runtime, `memoForImpl`).

**Where an entry comes from** (`Prepared.resolveCell`): the table of the process under the digest of the text for each target that the
CPU runs (`cpuTargets`), the best first (a kernel that a module registered, `Host/Jit/Register.lean`: found before the
disk and the compiler, also with `NUMLEAN_JIT=off`), then the JIT (`Host.Jit.resolve`).

**The scalar.** A launch takes the certificate of its host scalar, `hs : HostScalar R Rs` (`Storage/HostScalar.lean`):
its precision chooses the text, and the entry reads the storages `Rs` and the values `R` as the certificate says. Safe
Lean has no value of it but NumLean's at `Float32` and `Float64`.

**The launch**: `launchWith` (outputs as declared) and `launchNewWith` (fresh outputs), the launches of `KernelOps` at
an optional host scalar. Logically both are the interpreter (`dfltLaunch`, `dfltLaunchNew`). They are the only safe
functions here that run compiled code, and they ask for every proof that the code relies on: the independence of the
stores (a team runs the groups in any order), the updates in place, the coverage of outputs without contents, and the
preconditions of the primitives. What is trusted is said at `launchWith`.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

open NumLean.Tensor

/-! ### Cells -/

/-- The type of the cells. -/
opaque CellPointed : NonemptyType

/-- **A cell**: the code of a kernel by precision, `0` until resolved (an external object of `c/numlean_jit.c`):
slots `0`, `1` the entries of `f32`, `f64`; `2`, `3` the mark `noCode` of a precision whose resolution found no
code; `4` to `7` what a launch reads of the facts of the kernel (`Prepared.flags`); `8` the number of its launches that
ran with bounds tests (`testedLaunches`); `9` the number of its launches with a kernel object made for them (`rebuiltLaunches`). A prepared
kernel holds the cell `Cell.new name k` of its kernel (`Prepared.cell_eq`). -/
def Cell : Type := CellPointed.type

instance : Nonempty Cell := CellPointed.property

/-- A new cell for the kernel `k`, named `tag` (for the messages). The kernel is an argument so that the cell is a
function of it: the compiler makes a closed term of `Cell.new tag k` into one constant, which two cells of different
kernels with the same name (two kernels made at run time) would share otherwise; two equal kernels may share a
cell, which holds the code of their (one) text. -/
@[extern "numlean_jit_cell_new"] opaque Cell.new (tag : @& String) (k : @& Kernel) : Cell

/-- The slot `i`, `0` when not resolved: one load. -/
@[extern "numlean_jit_cell_peek"] unsafe opaque Cell.peek (c : @& Cell) (i : USize) : USize

/-- Set the slot `i` of a cell. `unsafe`: code that is not the code of the text of the kernel of the cell would be
run by its launches; only `Prepared.resolveCell` sets a slot. -/
@[extern "numlean_jit_cell_set"] unsafe opaque Cell.set (c : @& Cell) (i code : USize) : BaseIO Unit

/-- Count a launch of the kernel of the cell that runs with bounds tests (slot `8`); the count before. Safe: the slot
decides nothing of a launch but whether a fast path of C leaves a launch to the general way (`c/numlean_jit.c`,
`tested_fast`), which computes the same; a count added by another caller only changes what `testedLaunches` reports. -/
@[extern "numlean_jit_cell_tested_add"] opaque Cell.testedAdd (c : @& Cell) : BaseIO USize

/-- Count a launch of the kernel of the cell with a kernel object that does not last (slot `9`); the count before. Safe: only
`rebuiltLaunches` reads the slot. -/
@[extern "numlean_jit_cell_rebuilt_add"] opaque Cell.rebuiltAdd (c : @& Cell) : BaseIO USize

/-! ### Prepared kernels -/

/-- **What a launch must know of a kernel**, besides its code. -/
structure Facts where
  /-- The kernel calls a primitive with a precondition (`Kernel.hasPre`). -/
  pre : Bool
  /-- The words of the context of a launch (`Host.Jit.ctxWords`). -/
  words : USize
  /-- The components of the parameters that are small arrays (`Host.Jit.smallSlots`). -/
  small : List (Bool × Nat × Nat)

/-- The facts of a kernel. -/
def Facts.of (k : Kernel) : Facts where
  pre := k.hasPre
  words := (ctxWords k).toUSize
  small := smallSlots k

/-- **A kernel prepared for the JIT** (see the module documentation). -/
structure Prepared (k : Kernel) where
  /-- The kernel itself, kept: the code of a launch reads it from here, never from `k` (the caller of a launch may
  compute `k` again at each launch, as `(updN .axpy r).toKernel` from `r`). -/
  kern : Kernel
  /-- It is the kernel. -/
  kern_eq : kern = k
  /-- The facts of the kernel, computed at the first launch and kept. -/
  facts : Thunk Facts
  /-- They are those of the kernel. -/
  facts_eq : facts.get = Facts.of k
  /-- The name of the kernel, for the messages; `""` for a kernel object that a launch was given (`describe`). -/
  name : String
  /-- The code by precision. -/
  cell : Cell
  /-- **It is the cell of the kernel**: the only cell a prepared kernel of `k` can hold is `Cell.new name k` (`Cell.new`
  is opaque, so no other cell is provably equal to it), and its code is resolved from the text of `kern`, which
  is `k`. -/
  cell_eq : cell = Cell.new name k

/-- **The kernel prepared at run time**: nothing is computed before its first launch. -/
@[inline] def Prepared.ofKernel (k : Kernel) (name : String) : Prepared k where
  kern := k
  kern_eq := rfl
  facts := Thunk.mk fun _ => Facts.of k
  facts_eq := rfl
  name := name
  cell := Cell.new name k
  cell_eq := rfl

/-- The run-time body of `Host.Jit.Prepared.ofKernelMemo`: `Prepared.ofKernel` kept in the memo of the runtime under
the object `k` and the tag `0` (no other caller of `memoForImpl` has it). The maker captures nothing, so a launch allocates no
closure. -/
@[inline] unsafe def Prepared.ofKernelMemoImpl (k : Kernel) : Prepared k :=
  memoForImpl k 0 fun k' => unsafeCast (Prepared.ofKernel k' "")

/-- **The prepared kernel of the kernel object `k`**: logically `Prepared.ofKernel k`; at run time made once per
object (`ofKernelMemoImpl`): the facts and the cell are made at the first launch of the object, or of an object
of the same structure, and kept. Trusted: an object of the same structure as `k` is a kernel equal to `k` (the memo
compares the object graphs), so the value kept is `Prepared.ofKernel` of an equal kernel. -/
@[implemented_by Prepared.ofKernelMemoImpl]
def Prepared.ofKernelMemo (k : Kernel) : Prepared k :=
  Prepared.ofKernel k ""

/-- The precision of the text of a host scalar. -/
def precOf : HostPrec → Prec
  | .f32 => .f32
  | .f64 => .f64

/-- The word kept in the slot of the mark of a precision of a cell (`precSlot p + 2`) whose resolution found no code:
the cell is not resolved again (a failing compiler is not run at every launch). A slot of its own, apart from the code:
a resolution that fails beside one that succeeds (two threads) leaves the code, and the mark is read only where the
entry is `0`. -/
def noCode : USize := 1

/-- The name of the kernel `k` in the program: `name`, or the one of `Kernel.memo`; `""` when nothing names it. `unsafe` as
`Kernel.memoNameOf`. -/
@[inline] unsafe def givenName (k : Kernel) (name : String) : String := if name.isEmpty then k.memoNameOf else name

/-- **The entry that the table of the process holds for a kernel** under its key `key` (`textKey`) for the first of
the targets `ts` that has one, `0` when none has; `body`, `entry` the pieces of the text with their holes bound. -/
def findAt (body entry key : String) : (ts : List String) → BaseIO USize
  | [] => return 0
  | t :: ts => do
    let e ← find (tableKey key t) (textOfBound body entry t)
    if e != 0 then return e else findAt body entry key ts

/-- **The entry of the kernel `k` at the precision `p`**, `ts` the targets of the CPU, the widest first (`cpuTargets`): the
one in the table of the process for the widest target that has one, so that code which a module registered for any of them is
used before the compiler is asked; else that of the JIT for the first target (compiled, or loaded from the disk). `0` when
there is none: `NUMLEAN_JIT=off`, no compiler, a failed compilation, or a kernel with `Kernel.codegenIssues` (a step that reads its
neighbour's entry of a shared array it stores to, a primitive of a user, …), for which no code is looked up either: the
interpreter runs it. `Host.textIssues`, which `kernel_precompile` asks, also refuses a `#` in the text: only the texts of the
library's primitives could bring one, and none does. -/
unsafe def findEntry (k : Kernel) (name : String) (p : Prec) (ts : List String) : BaseIO USize := do
  unless k.codegenIssues.isEmpty do return 0
  -- the pieces are the same for all targets; the bounds analysis runs once for both
  let c := k.guardedConds
  let body := bindHoles (bodyText k p .i64 [] (.pure c))
  let entry := bindHoles (entryPiece k (Plan.of k c) p bodyName)
  let key := textKey body entry
  let e ← findAt body entry key ts
  if e != 0 then return e
  let t := ts.headD ""
  match ← (resolveKeyed name p t (textOfBound body entry t) key).toBaseIO with
  | .ok e => return e
  | .error _ => return 0

/-- **Resolve the code of the precision `p` of a prepared kernel** and keep it in its cell: the entry (`findEntry` of
the kernel). That there is none is kept too (`noCode` in the slot of the mark), and reported once under
`NUMLEAN_JIT=warn`. `unsafe`: it sets the slots of the cell (`Cell.set`). -/
@[noinline] unsafe def Prepared.resolveCell {k : Kernel} (c : Prepared k) (p : Prec) : BaseIO USize := do
  let given := givenName c.kern c.name
  let name := if given.isEmpty then "(a kernel without a name)" else given
  let e ← findEntry c.kern name p (← cpuTargets)
  if e != 0 then
    c.cell.set (precSlot p) e
  else
    c.cell.set (precSlot p + 2) noCode
    note s!"NumLean JIT: no compiled code for `{name}` at {precName p}: its launches run without the JIT"
  return e

/-- **The entry of the precision `p` of a prepared kernel**: one load once resolved (`Prepared.resolveCell` at the
first call). `0` when there is none: two loads once the resolution found none (`noCode`). -/
@[inline] unsafe def Prepared.entry {k : Kernel} (c : Prepared k) (p : Prec) : USize :=
  let e := c.cell.peek (precSlot p)
  if e != 0 then e else
  if c.cell.peek (precSlot p + 2) == noCode then 0 else unsafeBaseIO (c.resolveCell p)

/-! ### The team -/

/-- **The team word of a launch** of `ops` operations (the word of the context that the entry writes, `Kernel.work`) in a process
with `cap` threads: that of an element-wise launch with as many operations (`Host.teamPer` with the memory-bound end point of the
schedule `axpy fast` of the tuning table, which counts entries: `Work.entryOps` operations each, the least that `Kernel.work`
counts for one, so an element-wise launch that the dispatch takes for its threads (`Host.teamWorth`) has them). The launch has the
proof that its groups are independent, so every team gives the same result; this decides the speed only. -/
def launchTeam (p : HostPrec) (cap ops : Nat) : Nat :=
  let point := match p with
    | .f32 => (Tuning.current.f32.schedOf .axpy .fast).memory
    | .f64 => (Tuning.current.f64.schedOf .axpy .fast).memory
  teamPer point.floor point.max.word cap (ops / Work.entryOps)

/-- The least number of operations for which `launchTeam` may be more than `1`: twice the work of a thread (`Host.teamPer`); the
greatest word when there is none. -/
def teamFloor (p : HostPrec) : USize :=
  let per := match p with
    | .f32 => (Tuning.current.f32.schedOf .axpy .fast).memory.floor
    | .f64 => (Tuning.current.f64.schedOf .axpy .fast).memory.floor
  if per == 0 || USize.size ≤ 2 * per * Work.entryOps then (0 : USize) - 1 else (2 * per * Work.entryOps).toUSize

/-! ### The facts of a kernel, as words

A launch reads them from the cell. The prepared kernel is shared between the threads, so each object that a launch takes out
of it costs two atomic operations (about 10 ns); a word of the cell costs a load. -/

/-- The flags of a kernel (`Prepared.flags`): the kernel calls a primitive with a precondition. -/
def flagPre : USize := 1

/-- The flags of a kernel: a parameter is a small array. -/
def flagSmall : USize := 2

/-- The flags of a kernel: they are set. -/
def flagSet : USize := 4

/-- Put the facts of the kernel of `c` into its cell: the words of a context (slot `4`), `teamFloor` by precision (`6`, `7`)
and the flags (`5`, written last, so that who sees them sees the others). `unsafe` as `Cell.set`. -/
@[noinline] unsafe def Prepared.setFacts {k : Kernel} (c : Prepared k) : BaseIO USize := do
  let f := c.facts.get
  c.cell.set 4 f.words
  c.cell.set 6 (teamFloor .f32)
  c.cell.set 7 (teamFloor .f64)
  let fl := flagSet ||| (if f.pre then flagPre else 0) ||| (if f.small.isEmpty then 0 else flagSmall)
  c.cell.set 5 fl
  return fl

/-- **The flags of a prepared kernel**, from its cell; computed at the first call, with the other facts. -/
@[inline] unsafe def Prepared.flags {k : Kernel} (c : Prepared k) : USize :=
  let fl := c.cell.peek 5
  if fl != 0 then fl else unsafeBaseIO c.setFacts

/-- `launchTeam` with the threads of this process (`NUMLEAN_THREADS`), for a launch of `teamFloor` operations or more. `unsafe`: the
answer differs between processes. -/
@[noinline] unsafe def teamAbove (p : HostPrec) (ops : USize) : USize :=
  (launchTeam p (unsafeBaseIO Par.threads).toNat ops.toNat).toUSize

/-- `launchTeam` of a launch of `ops` operations by a prepared kernel: the calling thread alone, without any object, below
`teamFloor`. -/
@[inline] unsafe def Prepared.team {k : Kernel} (c : Prepared k) (p : HostPrec) (ops : USize) : USize :=
  if ops < c.cell.peek (precSlot (precOf p) + 6) then 1 else teamAbove p ops

/-! ### The calls of an entry (`c/numlean_jit.c`) -/

/-- **The context of a launch**, `words` words: the entry `entry` reads the parameters, the inputs, the grid and the
sizes of the outputs, tests the launch, and writes the arguments of the body (phase `0` of `Host.Jit.entryPiece`).
`small`: the words of the small arrays among the parameters (`smallWords`). Only the context is written. -/
@[extern "numlean_jit_prepare"] unsafe opaque prepare {α β γ : Type} (entry words : USize) (params : @& α)
  (ins : @& β) (gdims : @& List Nat) (outs : @& γ) (small : @& ByteArray) : ByteArray

/-- A word of the head of a context: `0` the number of groups, `1` the verdict (`0`: the launch is not run by this
code), `3` the operations of the launch, a guess (`Entry.writeWork`). -/
@[extern "numlean_jit_ctx_word"] unsafe opaque ctxWord (ctx : @& ByteArray) (i : USize) : USize

/-- **The run of a launch** whose verdict is not `0`, on `team` threads: the outputs `outs`, whose storages hold their
initial contents, each the storage of the input `shared[j] - 1` or its own (`shared[j] = 0`). The result is `outs`; a
storage that someone else holds is copied first. -/
@[extern "numlean_jit_finish"] unsafe def finish {β γ : Type} (_ctx : @& ByteArray) (_ins : β) (outs : γ)
    (_shared : @& List Nat) (_team : USize) : γ := outs

/-- An array of `n` bytes without contents. From 1 MB on its contents start at an offset modulo 64 KB that cycles over
32 values, so that the output of a launch does not share the offset modulo 2 MB of its input on huge pages
(`jit_alloc_bytes` in `c/numlean_jit.c`). Trusted: that Lean's runtime frees such a block, which mimalloc
allocates aligned, as it frees any other large array (`mi_free`); that it has the header of an array which Lean allocates
is tested (`Tests/Kernel/Host/OutputOffsets.lean`). -/
@[extern "numlean_jit_new_bytes"] unsafe opaque newBytes (n : USize) : ByteArray

/-- The context of a launch without code: the verdict `0`. -/
unsafe def noCtx : ByteArray := ByteArray.mk (Array.replicate (8 * Entry.ctxHead) 0)

/-! ### The launch -/

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- Eight bytes of `x`, little-endian, after `b`. Its compiled code is `numlean_jit_push64` (`c/numlean_jit.c`: the
eight bytes written at once, in place when `b` is not shared; a little-endian host). -/
@[extern "numlean_jit_push64"]
def push64 (b : ByteArray) (x : UInt64) : ByteArray :=
  (List.range 8).foldl (fun b i => b.push (x >>> (8 * i).toUInt64).toUInt8) b

/-- The component `c` of the small array of reals that the parameter `i` is (`0` for another parameter). -/
def paramReal : (ts : List Ty) → Env R ts → (i c : Nat) → R
  | [], _, _, _ => 0
  | .arr s :: _, ρ, 0, c => if h : c < s.numel then SmallTensor.getFlat (ρ.1 : SmallTensor R s) ⟨c, h⟩ else 0
  | _ :: _, _, 0, _ => 0
  | _ :: ts, ρ, i + 1, c => paramReal ts ρ.2 i c

/-- The component `c` of the small array of integers that the parameter `i` is, as a 64-bit integer (the test of a launch checks
that it fits; `0` for another parameter). -/
def paramInt : (ts : List Ty) → Env R ts → (i c : Nat) → Int64
  | [], _, _, _ => 0
  | .iarr s :: _, ρ, 0, c =>
    if h : c < s.numel then Int64.ofInt (SmallTensor.getFlat (ρ.1 : SmallTensor Int s) ⟨c, h⟩) else 0
  | _ :: _, _, 0, _ => 0
  | _ :: ts, ρ, i + 1, c => paramInt ts ρ.2 i c

/-- **The components of the small arrays among the parameters** (`slots`, `Host.Jit.smallSlots`), eight bytes each; `bits`
the bits of a scalar (`HostScalar.bits`). How a small array is stored is the choice of the scalar's `SmallTensor`, so Lean
reads it; the entry reads every other parameter itself. -/
def smallWords (bits : R → UInt64) (ps : List Ty) (slots : List (Bool × Nat × Nat)) (params : Env R ps) : ByteArray :=
  slots.foldl (fun b (real, i, c) =>
    push64 b (if real then bits (paramReal ps params i c) else (paramInt ps params i c).toUInt64))
    (ByteArray.emptyWithCapacity (8 * slots.length))

-- the interpreter, which the JIT falls back to
set_option linter.numlean.jitSites false in
/-- The launch of the interpreter (`instKernelOpsDefault`). -/
@[reducible] def dfltLaunch (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) : Outs R (OutDecl.sizes ins ds) :=
  KernelOps.launch (self := instKernelOpsDefault) k params ins gdims ds inits h hs

-- the interpreter, which the JIT falls back to
set_option linter.numlean.jitSites false in
/-- The launch into fresh outputs of the interpreter (`instKernelOpsDefault`). -/
@[reducible] def dfltLaunchNew (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) : Outs R ms :=
  KernelOps.launchNew (self := instKernelOpsDefault) k params ins gdims ms covered h hc

/-- Why a launch at a host scalar does not run compiled code; `coded`: the kernel has an entry. -/
@[noinline, nospecialize] def whyRefused (k : Kernel) (coded : Bool) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims ms : List Nat) (proved : Bool) : String :=
  let issues := k.codegenIssues
  (if !issues.isEmpty then s!"it has no compiled code, because the code generator does not print {"; ".intercalate issues}"
    else if !coded then "it has no compiled code: no module of the program registered it, and NUMLEAN_JIT=off, no C " ++
      "compiler, or its compilation failed"
    else whySemantics k params ins gdims ms proved)

/-- The number of texts that `describeText` built in this process (for a test: once per kernel object, not per launch). -/
initialize describedRef : IO.Ref Nat ← IO.mkRef 0

/-- **How many kernels were described by their C** in this process (`describe`): a test asserts that the text of a kernel
that runs the interpreter many times is built once. -/
def describedCount : BaseIO Nat := describedRef.get

/-- The description of a kernel object that nothing names: the end of its C, where the formula and the stores are, and a
hash of the whole C, so that two kernels with one end are two descriptions. It prints the C of the kernel, as costly as
an interpreted launch: `describe` keeps it per kernel object. Counted in `describedCount`; the value is the result of the
action, so that the compiler keeps the count. -/
@[noinline, nospecialize] unsafe def describeText (k : Kernel) : String := unsafeBaseIO do
  describedRef.modify (· + 1)
  let full := k.toHostCRange .f64 .i64 []
  let words := (full.split Char.isWhitespace).toStringList.filter (!·.isEmpty)
  let c := " ".intercalate words
  return s!"with {k.sig.bufs.length} buffers, {k.sig.params.length} parameters and the C `" ++
    (if c.length > 400 then "… " else "") ++ s!"{c.takeEnd 400}` (hash {hash full})"

/-- **The kernel `k` in a message**: the name it has in the program (`name`, or the one of `Kernel.memo`), or else, for a
kernel object that nothing names, `describeText`, computed once per kernel object (the memo of the runtime, tag `3`: by
the address of a lasting object, else by its structure), so that the count of an interpreted launch
(`interpretedLaunches`), which asks it at every launch, does not print the C each time. `unsafe`: it reads
`Kernel.memoNameOf` and the memo. -/
@[noinline, nospecialize] unsafe def describe (k : Kernel) (name : String) : String :=
  let given := givenName k name
  if !given.isEmpty then s!"`{given}`"
  else memoForImpl k 3 describeText

-- the default `KernelOps` names a kernel as the host does (`setKernelLabel`), from the start of a program that has the JIT
initialize setKernelLabel (unsafe fun k => describe k "")

/-- **The launch that does not run compiled code**, from the contents `outs` of the outputs: the interpreter, which
stops the program above `semanticsSmall` work items and is counted below (`runSemanticsLarge`), naming the kernel and the
reason. -/
@[noinline, nospecialize] unsafe def Prepared.refused {k : Kernel} (c : Prepared k) (hs : HostScalar R Rs)
    (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) {ms : List Nat}
    (outs : Outs R ms) (proved : Bool) : Outs R ms :=
  let params : Env R c.kern.sig.params := unsafeCast params
  let ins : Ins R c.kern.sig.bufs := unsafeCast ins
  runSemanticsLarge (axesSize gdims * c.kern.groupSize) (fun _ => s!"the kernel {describe c.kern c.name} (host)")
    (fun _ => whyRefused c.kern (c.entry (precOf hs.prec) != 0) params ins gdims ms proved)
    fun _ => c.kern.evalAll params ins gdims outs

/-- `Prepared.begin_`, with the words of the small arrays. It borrows everything and has no instance arguments. -/
@[noinline, nospecialize] unsafe def Prepared.beginWith {k : Kernel} {α β γ : Type} (c : @& Prepared k) (p : Prec)
    (proved : Bool) (params : @& α) (ins : @& β) (gdims : @& List Nat) (outs : @& γ) (small : @& ByteArray) : ByteArray :=
  if c.flags &&& flagPre != 0 && !proved then noCtx else
  let e := c.entry p
  if e == 0 then noCtx else prepare e (c.cell.peek 4) params ins gdims outs small

/-- The words of the small arrays among the parameters of a launch. Not specialized: the values of `R` are
objects in the tuple. -/
@[noinline, nospecialize] unsafe def Prepared.smallOf {k : Kernel} (c : Prepared k) (hs : HostScalar R Rs)
    (params : Env R c.kern.sig.params) : ByteArray :=
  smallWords hs.bits c.kern.sig.params c.facts.get.small params

/-- **The test of a launch**: the context that the entry filled, or `noCtx`. -/
@[inline] unsafe def Prepared.begin_ {k : Kernel} (c : Prepared k) (hs : HostScalar R Rs)
    (params : Env R c.kern.sig.params) (ins : Ins R c.kern.sig.bufs) (gdims : List Nat) {γ : Type}
    (outs : γ) (proved : Bool) : ByteArray :=
  c.beginWith (precOf hs.prec) proved params ins gdims outs
    (if c.flags &&& flagSmall == 0 then ByteArray.empty else c.smallOf hs params)

/-- **The kernels whose launches ran with bounds tests**: the cell of each, and its description (`describe`, in the form of
`Prepared.refused`), in the order of their first such launch. The cells stay alive while the process runs: one entry per
kernel object that ever ran with bounds tests, as the table of prepared kernels keeps them anyway for constant kernels. -/
initialize testedRef : IO.Ref (Array (Cell × String)) ← IO.mkRef #[]

/-- Count a launch of `c` that runs with bounds tests (verdict `1`); at the first one of the cell, register the kernel and
report it under `NUMLEAN_JIT=warn` (`note`). The fast paths of `c/numlean_jit.c` count the later ones. -/
@[noinline, nospecialize] unsafe def Prepared.noteTested {k : Kernel} (c : Prepared k) : BaseIO Unit := do
  if (← c.cell.testedAdd) == 0 then
    let d := s!"the kernel {describe c.kern c.name} (host)"
    testedRef.modify (·.push (c.cell, d))
    note s!"NumLean: {d} runs with bounds tests: the conditions under which its loads and stores are in bounds \
      (`Kernel.boundsWhen`) fail at this launch; counted in `Host.Jit.testedLaunches`"

/-- `x ()`, after `Prepared.noteTested`: the value is the result of the action, so that the compiler keeps the action. -/
@[noinline, nospecialize] unsafe def Prepared.testedThen {k : Kernel} {α : Type} (c : Prepared k) (x : Unit → α) : α :=
  unsafeBaseIO do
    c.noteTested
    return x ()

/-- The run-time body of `testedLaunches`. -/
unsafe def testedLaunchesImpl : BaseIO (List (String × Nat)) := do
  return (← testedRef.get).toList.map fun (cell, d) => (d, (cell.peek 8).toNat)

/-- **The launches of compiled kernels that ran with bounds tests** since the start of the process, because the conditions
of their bounds (`Kernel.boundsWhen`) failed at their numbers (the verdict `Host.Verdict.i64`): each kernel by its
description, with the number of its launches, in the order of the first. A test or a benchmark asserts it empty after a run
of kernels meant to run without bounds tests. An action: the counts are a state of the process. -/
@[implemented_by testedLaunchesImpl]
opaque testedLaunches : BaseIO (List (String × Nat))

/-- **A launch through the entry of the kernel** from the contents `outs` of the outputs (`finish`), `refused` when it
has none or the test refuses the launch. `unsafe`: nothing here asks for what the code relies on (`launchWith`).
Every use of the kernel is of the one kept in `c`, so that a caller that computes `k` at each launch does not; and
nothing is taken out of `c`, which is shared between the threads, on the path of the compiled code. -/
@[inline] unsafe def Prepared.launchOuts {k : Kernel} (c : Prepared k) (hs : HostScalar R Rs)
    (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) {ms : List Nat} (outs : Outs R ms)
    (shared : List Nat) (proved : Bool) : Outs R ms :=
  let ctx := c.begin_ hs (unsafeCast params) (unsafeCast ins) gdims outs proved
  if ctxWord ctx 1 == 0 then c.refused hs params ins gdims outs proved
  else if ctxWord ctx 1 == 1 then c.testedThen fun _ => finish ctx ins outs shared (c.team hs.prec (ctxWord ctx 3))
  else finish ctx ins outs shared (c.team hs.prec (ctxWord ctx 3))

/-- Per declared output, the number of the input whose storage it is plus one, or `0` (`finish`). -/
def aliases {Γ : List Ty} : List (OutDecl Γ) → List Nat
  | [] => []
  | .fresh _ :: ds => 0 :: aliases ds
  | .buf v :: ds => (v.idx + 1) :: aliases ds
  | .bufArr v :: ds => (v.idx + 1) :: aliases ds

/-- Outputs of `ms[j]` scalars of `bytes` bytes without contents. -/
unsafe def uninit (bytes : USize) : (ms : List Nat) → Outs R ms
  | [] => ()
  | m :: ms => (unsafeCast (newBytes (m.toUSize * bytes)), uninit bytes ms)

/-! ### The prepared kernels of the constants of a program -/

/-- The type of `Maybe`. -/
opaque MaybePointed : NonemptyType

/-- **An object of the runtime, or nothing** (`Maybe.isNone`): what `keptPrepared` and `launchOne` give. -/
def Maybe : Type := MaybePointed.type

instance : Nonempty Maybe := MaybePointed.property

/-- There is no object. -/
@[extern c inline "lean_is_scalar(#1)"] unsafe opaque Maybe.isNone (x : @& Maybe) : Bool

/-- **The prepared kernel kept for the kernel object `k`** (`keep`), or nothing: a `Prepared k`. -/
@[extern "numlean_jit_kept"] unsafe opaque keptPrepared (k : @& Kernel) : Maybe

/-- Keep the prepared kernel `c`, whose cell is `cell`, for the object `k`, for as long as the process runs, when `k` lives as
long (a constant of the program). The result is the one that is kept: that of another thread when it was first, `c` when none
is. `unsafe`: `cell` must be the cell of `c`. -/
@[extern "numlean_jit_keep"] unsafe def keep (k : @& Kernel) (c : Prepared k) (_cell : @& Cell) : Prepared k := c

/-- The kernel object `k` outlives the launch: a constant of the program, or a value that the memo of the runtime keeps
(`Kernel.memo`). `unsafe`: the answer depends on the object and not on its value. -/
@[extern "numlean_jit_is_lasting"] unsafe opaque isLasting (k : @& Kernel) : Bool

/-- The memo of the runtime would not recognise the kernel of the object `k` in another object: its graph is too large to compare or has
an object without contents to compare, or the memo has dropped entries (it is full), so that what is new to it may be a kernel it
had. `unsafe`: the answer is a state of the process. -/
@[extern "numlean_jit_memo_forgets"] unsafe opaque memoForgets (k : @& Kernel) : BaseIO Bool

/-- Remember, on this thread, that the object `k` was counted by a question for its code (`kernelCompiled`): nothing for a
lasting object, as the memo makes those that it keeps, since their launches count nothing. -/
@[extern "numlean_jit_asked_set"] unsafe opaque askedSet (k : @& Kernel) : BaseIO Unit

/-- Whether the last question remembered on this thread (`askedSet`) was for the object `k`; it is forgotten. -/
@[extern "numlean_jit_asked_take"] unsafe opaque askedTake (k : @& Kernel) : BaseIO Bool

/-- **The kernels launched with an object made for the launch**: the cell of each, and its description, in the order of their
second such launch. -/
initialize rebuiltRef : IO.Ref (Array (Cell × String)) ← IO.mkRef #[]

/-- **The kernels launched with an object made for the launch that the memo does not recognise** (`memoForgets`): their launches have
no cell in common, so they are counted by description. At most `forgottenRows` kernels, and one row for all others. -/
initialize forgottenRef : IO.Ref (Array (String × Nat)) ← IO.mkRef #[]

/-- The number of kernels that `forgottenRef` tells apart. -/
def forgottenRows : Nat := 64

/-- Count a launch in `forgottenRef` under the description `d`; whether it is the first one of its row. -/
def countForgotten (d : String) : BaseIO Bool :=
  forgottenRef.modifyGet fun rows =>
    let d := if rows.size < forgottenRows || rows.any (·.1 == d) then d else "other kernels (host)"
    match rows.findIdx? (·.1 == d) with
    | some i => (false, rows.modify i fun (d, n) => (d, n + 1))
    | none => (true, rows.push (d, 1))

/-- The line of `NUMLEAN_JIT=warn` for the kernel `d` launched with an object made for the launch; `found`: how each launch finds the
compiled code. -/
def noteRebuiltText (d found : String) : String :=
  s!"NumLean: {d} is launched with a kernel object made for the launch, not with a constant: each launch builds the \
    object and {found}. Give the launch an object built once: `K := …` of `ElemKernel.run`, a constant or `Kernel.memo`; \
    `compile_ofFn` in a declaration makes one. A kernel made from a run-time number is another kernel for each value: make the \
    number a parameter of the kernel. Counted in `Host.Jit.rebuiltLaunches`"

/-- Count a launch of the kernel of `c` with an object that does not last. The first one prepares the kernel, as for every kernel; at
the second the kernel is registered and reported under `NUMLEAN_JIT=warn` (`note`). A kernel that the memo does not recognise
(`memoForgets`) is prepared again at every launch, so it is counted and reported at the first. The result is `c`, as a `NonScalar`. -/
@[noinline, nospecialize] unsafe def Prepared.countRebuilt {k : Kernel} (c : Prepared k) : BaseIO NonScalar := do
  let before ← c.cell.rebuiltAdd
  if before == 0 then
    if ← memoForgets c.kern then
      let d := s!"the kernel {describe c.kern c.name} (host)"
      if ← countForgotten d then
        note (noteRebuiltText d "prepares the kernel again, because it is too large to be compared with the kernels seen before, \
          or these are too many to be kept")
  else if before == 1 then
    let d := s!"the kernel {describe c.kern c.name} (host)"
    rebuiltRef.modify (·.push (c.cell, d))
    note (noteRebuiltText d "finds the compiled code by comparing the whole kernel")
  return unsafeCast c

/-- `c`, after `Prepared.countRebuilt` unless the question for the code of the object `obj` just counted this launch (`kernelCompiled`):
the value is the result of the action, so that the compiler keeps the action. -/
@[noinline, nospecialize] unsafe def Prepared.noteRebuilt {k : Kernel} (c : Prepared k) (obj : Kernel) : Prepared k :=
  unsafeCast <| unsafeBaseIO do
    if ← askedTake obj then return (unsafeCast c : NonScalar)
    c.countRebuilt

/-- The run-time body of `rebuiltLaunches`. -/
unsafe def rebuiltLaunchesImpl : BaseIO (List (String × Nat)) := do
  let known := (← rebuiltRef.get).toList.map fun (cell, d) => (d, (cell.peek 9).toNat)
  return known ++ (← forgottenRef.get).toList

/-- **The launches whose kernel object was made for the launch** since the start of the process: each kernel, launched so at
least twice (once, when the memo of the runtime would not recognise it: `memoForgets`), by its description, with the number of these
launches. A generic operation that asks for the code first and then launches (`KernelOps.loopOr`) counts one. They give the right value and run compiled code, but each builds
the object and compares it with the kernels seen before, microseconds where a launch costs a fraction of one. A test or a
benchmark asserts it empty. An action: the counts are a state of the process. -/
@[implemented_by rebuiltLaunchesImpl]
opaque rebuiltLaunches : BaseIO (List (String × Nat))

/-- `Prepared.ofKernelMemo k` for a launch of the object `k`; `lasting` is `isLasting k` **before** the memo sees `k`, which it marks
as shared when it keeps it: an argument of a call, so it is computed first. -/
@[noinline, nospecialize] unsafe def Prepared.ofObject (k : Kernel) (lasting : Bool) : Prepared k :=
  let c := Prepared.ofKernelMemo k
  if lasting then keep k c c.cell else c.noteRebuilt k

/-- **The prepared kernel that the launches of the object `k` share**: the kept one, kept here at the first launch of a constant;
`Prepared.ofKernelMemo k` for another object, which is counted when it does not last (`noteRebuilt`). A launch that `launchOne` gives back fills the cell of *this* one, which is the one
that `launchOne` reads, so the next launch finds it complete, whatever the memo holds. -/
@[noinline, nospecialize] unsafe def Prepared.ofKernelKept (k : Kernel) : Prepared k :=
  let x := keptPrepared k
  if x.isNone then .ofObject k (isLasting k) else unsafeCast x

/-- The run-time body of `Host.Jit.kernelCompiled`: whether the prepared kernel of the object `k` has a body at the precision of
`hs`. A call with the certificate as its argument, not inlined and not specialized: the cases of the precision at the call site
would make the compiler share the loop of `KernelOps.loopOr` as a closure, built before the test of the size. A call site that
names its kernel asks once: the answer is a constant to the compiler. An object that does not last is counted here
(`Prepared.countRebuilt`), whether or not a launch follows; `askedSet` keeps the launch from counting it again. -/
@[noinline, nospecialize] unsafe def kernelCompiledImpl {R Rs : Type} [ROps R] [ArrayType Rs R] [HasDefaultFlatRepr R Rs]
    (hs : HostScalar R Rs) (k : Kernel) : Trunc HasCode :=
  let p := precOf hs.prec
  let x := keptPrepared k
  if !x.isNone then answer (Prepared.entry (k := k) (unsafeCast x) p) else
  if isLasting k then answer ((Prepared.ofObject k true).entry p) else
  answer (unsafeBaseIO (ask p))
where
  /-- The answer for an entry. -/
  answer (e : USize) : Trunc HasCode := Trunc.mk (if e == 0 then .no else .yes)
  /-- The entry of an object made for the call, which is counted. -/
  ask (p : Prec) : BaseIO USize := do
    let c := Prepared.ofKernelMemo k
    let _ ← c.countRebuilt
    let e := c.entry p
    -- with code a launch follows
    if e != 0 then askedSet k
    return e

/-- **Whether the host has compiled code for the kernel `k` at the host scalar `hs`**: the JIT compiles or loads it at the
first question. For `KernelOps.compiled`. **Trusted:** that the compiled code returns, which is all that its type says: the
answer is a setting of the process (`NUMLEAN_JIT`, a C compiler that fails), and all values of `Trunc HasCode` are equal, so no
statement depends on it (an `opaque` `HasCode` here would let `native_decide` prove `False` from two answers). -/
@[implemented_by kernelCompiledImpl]
opaque kernelCompiled {R Rs : Type} [ROps R] [ArrayType Rs R] [HasDefaultFlatRepr R Rs] (hs : HostScalar R Rs)
  (k : Kernel) : Trunc HasCode

/-! ### One output that is the storage of an input

The launch of an update in place (`Kernel.runInPlace`). As for one fresh output below, when its kernel is a constant of the
program it is one call of C: no lock, and no object but the operands. -/

/-- The type of `Stored`. -/
opaque StoredPointed : NonemptyType

/-- **The storage of the output of a launch in place, or the inputs of the launch unchanged** (`Stored.done`): what
`launchOneIn` gives. -/
def Stored : Type := StoredPointed.type

instance : Nonempty Stored := StoredPointed.property

/-- It is the storage: an array of scalars. The inputs are a tuple of one buffer or more. -/
@[extern c inline "lean_is_sarray(#1)"] unsafe opaque Stored.done (x : @& Stored) : Bool

/-- **The launch whose one output is the storage of the input `j`**, on the calling thread, by the prepared kernel kept for the
object `k` and its entry of the slot `slot` (`precSlot`): the storage, updated in place, a copy when someone else holds it. The
phases and the verdict of the entry are those of `prepare` and `finish`, and `small` is the argument of `prepare`: without words a
kernel that has small arrays among its parameters is not launched. The inputs `ins`, unchanged, when the launch is for
`Prepared.launchOuts` (`c/numlean_jit.c` has the cases), which then decides. `unsafe`, and trusted as `launchWith`, with the
two beliefs of `launchOne`. -/
@[extern "numlean_jit_launch_one_in"] unsafe opaque launchOneIn {α β : Type} (k : @& Kernel) (slot : USize) (proved : Bool)
  (params : @& α) (ins : β) (gdims : @& List Nat) (j : USize) (small : @& ByteArray) : Stored

/-- The launch whose outputs `ds` are the storage of the input `j` alone, when `launchOneIn` gave the inputs back: once more with the
words of the small arrays, for a kernel that has some (`Prepared.smallOf`; the complex updates have their scalar there), else the
general way. A call, not inlined: the path of `launchOneIn` builds nothing for it. -/
@[noinline] unsafe def launchInBufSlow (hsc : HostScalar R Rs) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (j : Nat) (proved : Bool) : Outs R (OutDecl.sizes ins ds) :=
  let c := Prepared.ofKernelKept k
  if c.flags &&& flagSmall == 0 then c.launchOuts hsc params ins gdims (OutDecl.outs ins ds inits) (aliases ds) proved else
  let x := launchOneIn k (precSlot (precOf hsc.prec)) proved params ins gdims j.toUSize (c.smallOf hsc (unsafeCast params))
  if x.done then unsafeCast (x, ()) else
  let ins : Ins R k.sig.bufs := unsafeCast x
  unsafeCast (c.launchOuts hsc params ins gdims (OutDecl.outs ins ds inits) (aliases ds) proved)

/-- The launch whose outputs `ds` are the storage of the input `j` alone: `launchOneIn`, and where that gives the inputs back,
`launchInBufSlow`. -/
@[inline] unsafe def launchInBuf (hsc : HostScalar R Rs) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (j : Nat) (proved : Bool) :
    Outs R (OutDecl.sizes ins ds) :=
  let x := launchOneIn k (precSlot (precOf hsc.prec)) proved params ins gdims j.toUSize ByteArray.empty
  if x.done then unsafeCast (x, ()) else unsafeCast (launchInBufSlow hsc k params (unsafeCast x) gdims ds (unsafeCast ()) j proved)

/-- The run-time body of `launchWith` at a host scalar: `launchInBuf` for one output that is the storage of an input,
`Prepared.launchOuts` of the kernel object otherwise. -/
@[inline] unsafe def launchWithImpl (o : Option (HostScalar R Rs)) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) (proved : Bool)
    (_hp : proved = true → k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R (OutDecl.sizes ins ds) :=
  match o with
  | none => dfltLaunch k params ins gdims ds inits h hs
  | some hsc =>
    match ds, inits with
    | [.buf v], _ => launchInBuf hsc k params ins gdims [.buf v] v.idx proved
    | [.bufArr v], _ => launchInBuf hsc k params ins gdims [.bufArr v] v.idx proved
    | ds, inits => (Prepared.ofKernelKept k).launchOuts hsc params ins gdims (OutDecl.outs ins ds inits) (aliases ds) proved

/-- **The launch at an optional host scalar**: one launch that returns every output, each stored as declared.
Logically the launch of the interpreter (`instKernelOpsDefault`), so `Kernel.evalAll`. Its compiled code
(`launchWithImpl`) runs, at a host scalar, the entry and the body of the kernel (`Prepared.launchOuts`), and the
interpreter when there is none or the test of the launch refuses it; above `semanticsSmall` work items the interpreter
stops the program with the reason (`Prepared.refused`).

**The assumption** (trusted): for a launch whose verdict is not `0`, the C of the kernel, `Host.Jit.text k p t` (`p` the
precision of the certificate, `t` a target that the CPU runs), compiled with contraction of floating-point expressions off and run on
the storages of the launch, leaves in the storages of the outputs the bits of `Kernel.evalAll`. The body of the text is the C that
`Codegen/` prints for the kernel (`Host.bodyText`); what it is right under, and where each launch has it from:

* **The integers fit 64 bits**, and every output has fewer than `2 ^ 63` scalars; the grid has at most the axes that the code
  serves, and every buffer of integers is stored as the text reads it (`Host.storesOK`). From the verdict
  (`Host.Lemmas.verdict_sound`).
* **Without bounds tests, everything is in bounds**: every load that the code performs (with its lazy guards) and every store of
  every group is inside its buffer (`Prog.GuardedLoadsInBounds`, `Prog.StoresInBounds`). From the verdict `.i64In`
  (`Host.Lemmas.verdict_inBounds`, `Kernel.Lemmas.guardedLoadsInBounds_of_launchInBounds`,
  `storesInBounds_of_launchInBounds`).
* **An update in place may store into what it reads**: reading a buffer while the launch stores into it gives what reading its
  contents before the launch gives. From `_hs`.
* **An output that is no input's storage is stored as it is computed**: the code under `all_in = 2` (`Codegen.flagOwn`) stores the
  components of an element of a small array one by one, before it loads the others. The phase `1` of the entry sets the flag so
  only when no output is the storage of an input (`Host.Jit.Entry.finish`, from the list `shared`), after `finish` made every
  storage of an output exclusive: a storage that an input also holds is copied, so no input points into an output.
* **The preconditions of the primitives hold** (`Kernel.CallsPre`). From `_hp`, or the kernel has none: the verdict is `0` otherwise.
* **The groups may run in any order, on any of the threads of a team.** From `_h` (`Stores.Lemmas.run_perm`). Of the pool
  (`c/numlean_par.c`, `Host/Par.lean`) this is assumed: every group runs exactly once, by one thread, with its steps in order on that
  thread, in the default floating-point environment (the workers start in it; the calling thread is in it by the assumption of the
  text, `Dialect.hostGuards`), and every group happens-before the return of the call. So the team never changes a bit, and the
  logical definition does not mention it.

What is believed beyond the C of a kernel:

1. **The entry is the entry of the text of the kernel.** The cell holds the entry that the table of the process or the
   JIT gave for the text computed from the kernel itself. Of an entry of the JIT the whole text is compared: at every lookup in
   the table (`Host.Jit.find`), and at the load of a library, which holds its own text (`Host.Jit.loadChecked`). So two
   texts with one key each get their own code (`Tests/Kernel/Host/JitCore.lean`, `caseCollision`). An entry that a module
   registered is found by the key alone, the SHA-256 digest of the text it was compiled from, and the target
   (`Host.Jit.registerDigest`). What is believed: no two texts of kernels have one SHA-256 digest; a library of the private
   cache whose `numlean_jit_text` is a text was compiled from that text; the memo of `Prepared.ofKernelMemo` returns a prepared
   kernel of an equal kernel.
2. **The entry reads the objects of the launch**: the tuples, the lists, `AnyBuf`, `IntStore`, `Range.Itv` and the
   numbers by their layout in the runtime of Lean (`Host/Jit/Entry.lean`; pinned by `Tests/Kernel/Host/JitLayout.lean`),
   the values of `R` and the storages `Rs` as the certificate of the host scalar says (`HostScalar`, which safe Lean
   cannot make).
3. **The verdict of the entry is `Host.verdict` of the launch or safer** (`0` for `1` or `2`, `1` for `2`).
4. **The C compiler** found at run time (`Host.Jit.findCompiler`), or that of the build of a module that registers,
   compiles the text as written (IEEE arithmetic, no contraction: the guards of the text refuse the flags that change it,
   `Dialect.hostGuards`).
5. **The functions of the process** that the text calls through its table (`c/numlean_jit.c`) are the panic of the Lean
   runtime and the functions of the C library that the registered kernels call.

**What is tested, not proved**: the code generator (`Codegen/Lower.lean`, its trusted base is listed there), the C compiler, the
entry, the pool of threads (`Tests/Kernel/Host/`).

The hypotheses are what the code needs and the test does not decide: `_h` (the groups run in any order, by a team), `_hs`
(an output that is the storage of an input), `_hp` (the preconditions of the primitives). -/
@[implemented_by launchWithImpl]
def launchWith (_o : Option (HostScalar R Rs)) (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) (proved : Bool)
    (_hp : proved = true → k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R (OutDecl.sizes ins ds) :=
  dfltLaunch k params ins gdims ds inits h hs

/-! ### The launch on operands

`KernelOps.launchOperands` of the host: for a kernel that is a constant of the program, one call of C that gets the numbers and the
tensors; no object is built for the tuples. -/

/-- **The launch on operands** (`Run/Operands.lean`) on the calling thread, by the prepared kernel kept for the object `k` and the
phase `2` of its entry of the slot `slot` (`precSlot`): the storage of `y`, updated in place, a copy when someone else holds it; or
the pair `(y, ())` when the launch is for the launch on tuples (`c/numlean_jit.c` has the cases), which then decides. `c` is the
bits of the real. `unsafe`, and trusted as `launchWith`, with the belief of `launchOne` about kept objects: the words that the phase
`2` takes are what the phase `0` reads from the tuples of the operands (the launches of `Tests/Kernel/Host/JitOperands.lean`). -/
@[extern "numlean_jit_launch_on"] unsafe opaque launchOn {β γ δ : Type} (k : @& Kernel) (slot : USize) (own : Bool)
  (c : UInt64) (i0 i1 i2 i3 i4 i5 i6 i7 : @& Int) (m : @& Nat) (y : β) (n : @& Nat) (x : @& γ) (p : @& Nat) (z : @& δ)
  (axis : Bool) (e : @& Nat) : Stored

section

variable (o : Option (HostScalar R Rs)) (k : Kernel) (real : Bool) (N : Nat) (own : Bool) (B : Nat)
  (hp : Operands.params real N = k.sig.params) (hb : Operands.bufs own B = k.sig.bufs) (c : R)
  (i0 i1 i2 i3 i4 i5 i6 i7 : Int) {m n p : Nat} (y : Tensor R (Fin m)) (x : Tensor R (Fin n)) (z : Tensor R (Fin p))
  (axis : Bool) (e : Nat)
  (h : k.Independent (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
    (Ins.views _ (Ins.cast hb (Operands.ins y x z own B))) (Operands.grid axis e) m)
  (hs : own = true → k.InPlace (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
    (Ins.views _ (Ins.cast hb (Operands.ins y x z own B))) (Operands.grid axis e) 0 m)

/-- The launch on operands at an optional host scalar, through `launchWith`. A call, not inlined: the path of `launchOn` builds
nothing for it. -/
@[noinline] def launchOperandsSlow : { r : Tensor R (Fin m) // r = k.evalTensorAt
      (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.cast hb (Operands.ins y x z own B)) (Operands.grid axis e) 0 y } :=
  k.operandsVia real N own B hp hb c i0 i1 i2 i3 i4 i5 i6 i7 y x z axis e h hs fun k params ins gdims ds inits h hs =>
    ⟨launchWith o k params ins gdims ds inits h hs false nofun,
      KernelOps.launch_eq (self := instKernelOpsDefault) k params ins gdims ds inits h hs⟩

/-- The run-time body of `launchOperandsWith`: `launchOn` at a host scalar, and where that gives `y` back,
`launchOperandsSlow`. -/
@[inline] unsafe def launchOperandsImpl : { r : Tensor R (Fin m) // r = k.evalTensorAt
      (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.cast hb (Operands.ins y x z own B)) (Operands.grid axis e) 0 y } :=
  match o with
  | none => launchOperandsSlow o k real N own B hp hb c i0 i1 i2 i3 i4 i5 i6 i7 y x z axis e h hs
  | some hsc =>
    -- an operand that the kernel does not take is not passed: an empty tensor, a closed term of the caller, costs atomic
    -- operations on the number of its references
    let r := match B with
      | 0 => launchOn k (precSlot (precOf hsc.prec)) own (hsc.bits c) i0 i1 i2 i3 i4 i5 i6 i7 m y 0 () 0 () axis e
      | 1 => launchOn k (precSlot (precOf hsc.prec)) own (hsc.bits c) i0 i1 i2 i3 i4 i5 i6 i7 m y n x 0 () axis e
      | _ => launchOn k (precSlot (precOf hsc.prec)) own (hsc.bits c) i0 i1 i2 i3 i4 i5 i6 i7 m y n x p z axis e
    if r.done then unsafeCast r
    else
      let y' : Tensor R (Fin m) := (unsafeCast r : Tensor R (Fin m) × Unit).1
      unsafeCast (launchOperandsSlow o k real N own B hp hb c i0 i1 i2 i3 i4 i5 i6 i7 y' x z axis e lcProof lcProof)

/-- **The launch on operands at an optional host scalar.** Logically the launch of the interpreter on the tuples of the operands
(`Run/Operands.lean`). Trusted as `launchWith` (`launchOn`). -/
@[implemented_by launchOperandsImpl]
def launchOperandsWith : { r : Tensor R (Fin m) // r = k.evalTensorAt
      (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.cast hb (Operands.ins y x z own B)) (Operands.grid axis e) 0 y } :=
  launchOperandsSlow o k real N own B hp hb c i0 i1 i2 i3 i4 i5 i6 i7 y x z axis e h hs

end

/-! ### One fresh output that the launch stores entirely

The launch of a per-element kernel (`ElemKernel.run`, `Tensor.ofFnK`). When its kernel is a constant of the program, it is one
call of C: no lock, no object but the output. Under `#eval` the constants that the interpreter of Lean made are not kept, so a
time measured there is that of the general way. -/

/-- **The launch into one fresh output of `m` scalars**, which the launch stores entirely, on the calling thread, by the
prepared kernel kept for the object `k` and its entry of the slot `slot` (`precSlot`): the storage of the output. The phases
and the verdict of the entry are those of `prepare` and `finish`. Nothing when the launch is for `Prepared.launchOuts`
(`c/numlean_jit.c` has the cases), which then decides. `unsafe`, and trusted as `launchWith`, with two more beliefs: the
address of a kept object is never that of another one (only objects that the program does not free are kept), and the tuple of
the output on the stack is read as an object of Lean (a `_Static_assert` beside it; the launches of
`Tests/Kernel/Host/JitOne.lean`). -/
@[extern "numlean_jit_launch_one"] unsafe opaque launchOne {α β : Type} (k : @& Kernel) (slot : USize) (proved : Bool)
  (params : @& α) (ins : @& β) (gdims : @& List Nat) (m : @& Nat) : Maybe

/-- The launch into fresh outputs through the prepared kernel `c` (`Prepared.launchOuts`): from outputs of zeros, or from outputs
without contents when the launch stores everywhere (`covered`). An output whose number of bytes would not fit a machine
word is refused. -/
@[inline] unsafe def launchNewOuts (hsc : HostScalar R Rs) (k : Kernel) (c : Prepared k) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) (proved : Bool) : Outs R ms :=
  if ms.any (0x1000000000000000 ≤ ·) then dfltLaunchNew k params ins gdims ms covered h hc else
  let outs : Outs R ms :=
    if covered then uninit (match hsc.prec with | .f32 => 4 | .f64 => 8) ms else Outs.zeros ms
  c.launchOuts hsc params ins gdims outs [] proved

/-- The run-time body of `launchNewWith`: `launchOne` for one output that the launch stores entirely, else, and where that
gives nothing, `launchNewOuts`. -/
@[inline] unsafe def launchNewWithImpl (o : Option (HostScalar R Rs)) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) (proved : Bool)
    (_hp : proved = true → k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R ms :=
  match o with
  | none => dfltLaunchNew k params ins gdims ms covered h hc
  | some hsc =>
    match ms, h, hc with
    | [m], h, hc =>
      if covered then
        let x := launchOne k (precSlot (precOf hsc.prec)) proved params ins gdims m
        if x.isNone then launchNewOuts hsc k (.ofKernelKept k) params ins gdims [m] covered h hc proved else (unsafeCast x, ())
      else launchNewOuts hsc k (.ofKernelKept k) params ins gdims [m] covered h hc proved
    | ms, h, hc => launchNewOuts hsc k (.ofKernelKept k) params ins gdims ms covered h hc proved

/-- **The launch into fresh outputs at an optional host scalar.** Logically that of the interpreter. Trusted as
`launchWith`; with `covered` the outputs have no contents before the launch, which stores to all of them (`_hc`). One such
output of a kernel that is a constant of the program is launched by one call of C (`launchOne`). -/
@[implemented_by launchNewWithImpl]
def launchNewWith (_o : Option (HostScalar R Rs)) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) (proved : Bool)
    (_hp : proved = true → k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R ms :=
  dfltLaunchNew k params ins gdims ms covered h hc

end NumLean.KernelLang.Host.Jit
