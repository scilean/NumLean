/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Host.Launch
public import Tests.Kernel.Host.StoreOrder
public import Tests.Kernel.Codegen.Floor

/-!
# A large launch without compiled code stops the program, unless `NUMLEAN_ALLOW_SEMANTICS=1`

Every fall-back of a launch to the reference semantics (`runSemantics`, `NumLean/Kernel/Run/Semantics.lean`) is
tested **in a child process** (this test program, `NUMLEAN_TEST_STOP_CASE=<case>`), once without and once with the
opt-in:

* without it the child exits with code `1`, prints nothing of a result, and its standard error names the launch and
  the reason of the case;
* with `NUMLEAN_ALLOW_SEMANTICS=1` it exits with `0`, prints the line of the opt-in on standard error and the
  result, which is the reference semantics (`Kernel.evalTensorAt`, evaluated directly in the parent: a direct
  evaluation of the semantics is no launch and is not gated);
* the same launch of a few work items (at most `semanticsSmall`) is the interpreter, without the opt-in and without a message (it is counted: `Tests/Kernel/Host/Fallbacks.lean`).

The cases, one per reason of `Host.whySemantics` and per site; the launches are those of the host's `KernelOps`:

* `wide`: `offK`, a load at an offset of a parameter, with an offset of `10 ^ 30` (no machine integer holds the integers of the launch);
* `store`: `spmv` with a buffer of integers stored in 64 bits (the host code reads `int` as 32 bits);
* `grid`: `outerK` on a grid of three axes (the host code serves two);
* `pre`: `tileK 16` (`Tests/Kernel/Codegen/Floor.lean`, a call of `floorIn`) launched by `launch`, which takes no
  proof of `Kernel.CallsPre` (the reason names the launches that do);
* `issue`: `rotateShared` (`Tests/Kernel/Host/StoreOrder.lean`), a kernel that the code generator refuses (the reason is its issue,
  and not the compiler);
* `overflow`: `prodK` with the offset `2 ^ 40 * 0 * 2 ^ 40`, every integer of the launch is
  small, the test in C multiplies the factors in another order and meets `2 ^ 80`, and the reason says so (only the stop, as `defaultLarge`);
* `defaultLarge`: `tensorScal` of `tensorRingOpsByLanes` at `Float64` with the default `KernelOps` named (the
  interpreter, `instKernelOpsDefault`; the instance found at `Float64` is the host's, which runs the kernel compiled
  by the JIT), over `2 ^ 17` entries: more than `semanticsSmall` work items (only
  the stop: with the opt-in the interpreter takes minutes here). The small launch has `1000` entries.

The run with the opt-in is that of `wide`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.SemanticsStop

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang.Codegen
open NumLean.Tests.KernelLang.Examples NumLean.Tests.KernelLang.Host
open NumLean.Tests.KernelLang.Codegen.Floor (tileK tileIns)

/-- A digest of the bits of a tensor. -/
def digest {m : Nat} (t : Float64^[m]) : UInt64 :=
  (List.finRange m).foldl (fun h i => mixHash h t[i].toBits) 7

/-- A case: the launches that the host refuses. -/
structure Case where
  /-- The name, the value of `NUMLEAN_TEST_STOP_CASE`. -/
  name : String
  /-- A part of the message of the stop: the reason of this case. -/
  why : String
  /-- The digest of the launch, of more than `semanticsSmall` work items. -/
  run : Unit → UInt64
  /-- The digest of a small launch that is refused for the same reason, and of its reference semantics. -/
  small : Option ((Unit → UInt64) × (Unit → UInt64)) := none
  /-- The digest of the reference semantics, evaluated directly (`none`: not compared). -/
  ref : Option (Unit → UInt64)
  /-- Whether the run with the opt-in is tested (the same `runSemantics` for every case; not for a case whose
  interpretation takes minutes). -/
  optIn : Bool := true

/-- A load at an offset that is a parameter. -/
def offK : ElemKernel .real := kernel% (p : int) [x] => return x[gid + p]

/-- The operands of `offK`. -/
def offIns : Ins Float64 offK.toKernel.sig.bufs := (↑(vec 13 (g p64 4)), ())

/-- The work items of the large launches. -/
def large : Nat := 2 ^ 17

/-- The operands of `spmv` over `large` empty rows, the row pointers stored in 64 bits. -/
def spmvLarge : Ins Float64 spmv.toKernel.sig.bufs :=
  let rp64 : Tensor Int64 (Fin (large + 1)) := Tensor.ofFn fun _ => 0
  let cl32 : Tensor Int32 (Fin 7) := Tensor.ofFn fun _ => 0
  (AnyBuf.ofInt64 rp64, AnyBuf.ofInt32 cl32, ↑(vec 7 (g p64 14)), ↑(vec 5 (g p64 15)), ())

/-- The operands of `spmv` with the row pointers stored in 64 bits. -/
def spmvIns : Ins Float64 spmv.toKernel.sig.bufs :=
  let rp64 : Tensor Int64 (Fin 6) := Tensor.ofFn fun i => Int64.ofNat #[0, 2, 3, 3, 6, 7][i.val]!
  let cl32 : Tensor Int32 (Fin 7) := Tensor.ofFn fun i => Int32.ofNat #[0, 3, 1, 0, 2, 4, 4][i.val]!
  (AnyBuf.ofInt64 rp64, AnyBuf.ofInt32 cl32, ↑(vec 7 (g p64 14)), ↑(vec 5 (g p64 15)), ())

/-- The operands of `outerK`. -/
def outerIns : Ins Float64 outerK.toKernel.sig.bufs := (↑(vec 6 (g p64 17)), ↑(vec 4 (g p64 18)), ())

/-- A load at an offset that is a product of three parameters. -/
def prodK : ElemKernel .real := kernel% (p q r : int) [x] => return x[gid + p * r * q]

/-- `tensorScal` of `n` entries (one work item per entry) by the kernels of the library with the default
`KernelOps` (the interpreter). -/
def defaultScal (n : Nat) : UInt64 :=
  -- the interpreter by name: the instance that `Float64` finds is the host's (`Host.Jit.instKernelOpsHost`), whose
  -- compiled code runs the kernel compiled by the JIT and does not stop
  letI : KernelOps Float64 := instKernelOpsDefault
  let ops : TensorRingOps (Buffer Float64) Float64 := tensorRingOpsByLanes
  let row : Layout h(n) h(n) := Layout.id h(n)
  digest (ops.tensorScal 0.5 (vec n (g p64 3)) row (Layout.Lemmas.injective_id h(n)))

-- A case is a closed term: extracted, it would be computed when the program starts, not when the case runs.
set_option compiler.extract_closed false in
/-- The cases. -/
def cases : List Case :=
  [ { name := "wide", why := "not below 2^63"
      run := fun _ => digest (offK.runFlat ((10 ^ 30 : Int), ()) offIns [large])
      small := some (fun _ => digest (offK.runFlat ((10 ^ 30 : Int), ()) offIns [4]),
        fun _ => digest (offK.toKernel.evalTensorAt ((10 ^ 30 : Int), ()) offIns [4] 0 (vec 4 fun _ => 0)))
      ref := some fun _ => digest (Tensor.replicate 0 : Float64^[large]) },
    { name := "store", why := "the input buffer 0 is integers not stored as the compiled code reads them"
      run := fun _ => digest (spmv.runFlat () spmvLarge [large])
      small := some (fun _ => digest (spmv.runFlat () spmvIns [5]),
        fun _ => digest (spmv.toKernel.evalTensorAt () spmvIns [5] 0 (vec 5 fun _ => 0)))
      ref := none
      optIn := false },
    { name := "grid", why := "the grid of the launch has 3 axes and the compiled code serves 2"
      run := fun _ => digest (outerK.runFlat () outerIns [2, 3, large])
      small := some (fun _ => digest (outerK.runFlat () outerIns [2, 3, 4]),
        fun _ => digest (outerK.toKernel.evalTensorAt () outerIns [2, 3, 4] 0 (vec 24 fun _ => 0)))
      ref := none
      optIn := false },
    { name := "pre", why := "the kernel calls primitives with preconditions (floorIn), whose calls the test of a " ++
        "launch does not check: launch it with a proof of `Kernel.CallsPre` (`KernelOps.launchPre`"
      run := fun _ => digest ((tileK 16).runFlat ((0.25 : Float64), ()) (tileIns 64) [large])
      small := some (fun _ => digest ((tileK 16).runFlat ((0.25 : Float64), ()) (tileIns 64) [64]),
        fun _ => digest ((tileK 16).toKernel.evalTensorAt ((0.25 : Float64), ()) (tileIns 64) [64] 0 (vec 64 fun _ => 0)))
      ref := none
      optIn := false },
    { name := "issue", why := "it has no compiled code, because the code generator does not print " ++ Kernel.stepIssue
      run := fun _ => digest (StoreOrder.rotateShared.run () (↑(vec 8 (g p64 3)), ()) [large / 4] (vec 8 fun _ => 0)
        (StoreOrder.rotateShared_independent _ _ _))
      small := some (fun _ => digest (StoreOrder.rotateShared.run () (↑(vec 8 (g p64 3)), ()) [2] (vec 8 fun _ => 0)
          (StoreOrder.rotateShared_independent _ _ _)),
        fun _ => digest (StoreOrder.rotateShared.evalTensorAt () (↑(vec 8 (g p64 3)), ()) [2] 0 (vec 8 fun _ => 0)))
      ref := none
      optIn := false },
    { name := "overflow", why := "does not fit 64 bits"
      run := fun _ => digest (prodK.runFlat ((2 ^ 40 : Int), ((2 ^ 40 : Int), ((0 : Int), ()))) (↑(vec large (g p64 3)), ()) [large])
      ref := none
      optIn := false },
    { name := "defaultLarge", why := "more than 65536 (`semanticsSmall`)"
      run := fun _ => defaultScal large
      small := some (fun _ => defaultScal 1000, fun _ => defaultScal 1000)
      ref := none
      -- the interpreter takes about four minutes over these `2 ^ 17` work items: what the stop is for
      optIn := false } ]

set_option compiler.extract_closed false in
/-- **The child**: runs the case of `NUMLEAN_TEST_STOP_CASE` (with `Small` after its name, the small launch) and prints its
digest. -/
def child (c : String) : IO Unit := do
  match cases.find? (fun k => k.name == c || k.name ++ "Small" == c) with
    | some k => IO.println s!"value: {if k.name == c then k.run () else (k.small.map (·.1 ())).getD 0}"
    | none => throw <| IO.userError s!"no stop case {c}"

/-- Runs the case `c` in a child process, with or without the opt-in. -/
def spawn (c : String) (allow : Bool) : IO IO.Process.Output := do
  let app ← IO.appPath
  let env := #[("NUMLEAN_TEST_STOP_CASE", some c),
    ("NUMLEAN_ALLOW_SEMANTICS", if allow then some "1" else none)]
  IO.Process.output { cmd := app.toString, env := env }

/-- Whether `sub` occurs in `s`. -/
def has (s sub : String) : Bool := (s.splitOn sub).length > 1

/-- **The test** (see the module documentation). -/
def run : IO Unit := do
  let fail (m : String) : IO Unit := throw <| IO.userError s!"SemanticsStop: {m}"
  for k in cases do
    let o ← spawn k.name false
    unless o.exitCode == 1 do fail s!"{k.name}: without the opt-in the exit code is {o.exitCode}, not 1"
    if has o.stdout "value:" then fail s!"{k.name}: without the opt-in a result was printed"
    unless has o.stderr "has no compiled code for this launch" && has o.stderr k.why &&
        has o.stderr "NUMLEAN_ALLOW_SEMANTICS=1" do
      fail s!"{k.name}: the message does not give the reason `{k.why}` and the opt-in:\n{o.stderr}"
    if let some (_, want) := k.small then
      let o ← spawn (k.name ++ "Small") false
      unless o.exitCode == 0 && has o.stdout s!"value: {want ()}" && !has o.stderr "NumLean:" do
        fail s!"{k.name}: a small launch is not the interpreter, silently (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
    unless k.optIn do continue
    let o ← spawn k.name true
    unless o.exitCode == 0 do fail s!"{k.name}: with the opt-in the exit code is {o.exitCode}:\n{o.stderr}"
    unless has o.stderr "running the reference semantics" do fail s!"{k.name}: with the opt-in no line on stderr"
    if let some ref := k.ref then
      unless has o.stdout s!"value: {ref ()}" do
        fail s!"{k.name}: with the opt-in the result is not the semantics:\n{o.stdout}"
    else unless has o.stdout "value:" do fail s!"{k.name}: with the opt-in no result"
  IO.println s!"SemanticsStop: {cases.length} fall-backs stop the program with their reason, run the semantics with NUMLEAN_ALLOW_SEMANTICS=1; the small launches run the interpreter without a stop"

end NumLean.Tests.KernelLang.Host.SemanticsStop
