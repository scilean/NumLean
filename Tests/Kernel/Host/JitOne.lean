/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import Tests.Kernel.Codegen.Kernels
public import Tests.Kernel.Host.JitLayout
public import Tests.Kernel.Host.Floor
public meta import NumLean.Meta.CodegenCheck

/-!
# The launch of a constant kernel into one fresh output, by one call of C

`Host.Jit.launchOne` (`c/numlean_jit.c`) runs a launch only when the kernel is a constant of the program whose prepared
kernel is kept and complete; every other launch goes the general way, with the same result. So a test that compares results does
not see whether the code ran at all. `run` (the group `KernelLang.Host.JitOne.run`) asks for both, at the two host scalars:

* `caseRuns`: after **one** launch (`Host.Jit.launchNewWith`) of a constant kernel, `launchOne` gives a storage, with the bits
  of the interpreter, for the kernels and the kinds of arguments of `JitLayout.caseKinds`, on an empty grid, and for a kernel
  with a precondition when there is a proof of it;
* `caseDeclined`: `launchOne` gives nothing, and the launch is right, for a small array among the parameters, a precondition
  without a proof, a context of more than 64 words, a verdict that refuses, a launch worth a team, and a kernel that is not a
  constant;
* `caseThreads`: the first launches of one kernel by several threads at the same time leave a complete prepared kernel;
* `caseSlots`: kernels that share a slot of the table are all kept;
* the call site of a `Tensor.ofFnK` (`site`) launches a constant of the program, by `launchOne` (checked on its code, when this
  file is compiled), and `caseSite` compares its elements with the Lean loop.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitOne

open NumLean.KernelLang NumLean NumLean.Tensor
open NumLean.Tests.KernelLang.Codegen
open NumLean.Tests.KernelLang.Host.JitLayout

/-! ### The constants -/

def realK : Kernel := zooReal.toKernel
def intK : Kernel := zooInt.toKernel
def mixK : Kernel := mix.toKernel
def wangK : Kernel := wangHash.toKernel
def scrambleK : Kernel := scramble.toKernel
def spmvK : Kernel := spmv.toKernel
def meshK' : Kernel := meshK.toKernel
def hashedK : Kernel := hashed.toKernel
def mix64K : Kernel := mix64.toKernel
def bigIntsK : Kernel := bigInts.toKernel
def axesK' : Kernel := mixedAxes.toKernel
def vecK : Kernel := zooVec.toKernel
def smallK : Kernel := smallParams.toKernel
def floorK : Kernel := (Floor.floorLoad 0 16).toKernel
def floorUnprovedK : Kernel := (Floor.floorLoad 0 32).toKernel
def wideK : Kernel := (updN .axpy 32).toKernel
def scaleK : Kernel := scaleSelf.toKernel
/-- One kernel for each scalar: the first launches of `caseThreads`. -/
def threads64K : Kernel := (axesK 1).toKernel
def threads32K : Kernel := (axesK 2).toKernel

/-! ### The launches -/

section

variable {R Rs : Type} [RealModelOps R Rs]

/-- The run-time body of `launch`. The proofs that it does not ask for hold for the launches of this file. -/
unsafe def launchImpl (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) (m : Nat)
    (proved : Bool) : R^[m] :=
  (Host.Jit.launchNewWith (HasHostScalar.hostScalar : Option (HostScalar R Rs)) k params ins gdims [m] true lcProof
    (fun _ => lcProof) proved (fun _ => lcProof)).1

/-- **The launch of `k` into one fresh output that it stores entirely**, as `KernelOps` runs it. -/
@[implemented_by launchImpl]
opaque launch (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) (m : Nat)
    (proved : Bool) : R^[m]

/-- The run-time body of `one`. -/
unsafe def oneImpl (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) (m : Nat)
    (proved : Bool) : Option (R^[m]) :=
  match (HasHostScalar.hostScalar : Option (HostScalar R Rs)) with
  | none => none
  | some hs =>
    let x := Host.Jit.launchOne k (Host.Jit.precSlot (Host.Jit.precOf hs.prec)) proved params ins gdims m
    if x.isNone then none else some (unsafeCast x)

/-- What `Host.Jit.launchOne` gives for this launch. -/
@[implemented_by oneImpl]
opaque one (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) (m : Nat)
    (proved : Bool) : Option (R^[m])

/-- Fails unless the launch of `k` has the bits of the interpreter, twice, and between the two `launchOne` runs it (`runs`),
with the same bits, or gives nothing. -/
@[noinline] def check (bits : R → UInt64) (what : String) (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (m : Nat) (runs : Bool := true) (proved : Bool := false) : IO Unit := do
  let want : R^[m] := k.evalTensor params ins gdims (Tensor.replicate 0)
  let same (which : String) (y : R^[m]) : IO Unit := do
    for i in List.finRange m do
      unless bits y[i] == bits want[i] do
        throw <| IO.userError s!"jit one: {what}, {which}, at {i}: {bits y[i]}, the interpreter {bits want[i]}"
  same "the first launch" (launch k params ins gdims m proved)
  match one k params ins gdims m proved with
  | some y =>
    unless runs do throw <| IO.userError s!"jit one: {what}: `launchOne` ran a launch that is for the general way"
    same "`launchOne`" y
  | none => if runs then throw <| IO.userError s!"jit one: {what}: `launchOne` gave nothing after the first launch"
  same "the second launch" (launch k params ins gdims m proved)

/-- The launches that `launchOne` runs, at one scalar. -/
def runsAt (bits : R → UInt64) (of : Float → R) : IO Unit := do
  let n := 11
  let x : R^[n] := Tensor.ofFn fun i => of (Float.ofNat (i.val * 7 % 5) * 0.37 - 0.6)
  let y : R^[n] := Tensor.ofFn fun i => of (Float.ofNat (i.val * 3 % 7) * 0.21 + 0.1)
  let bx := AnyBuf.ofTensor x
  let by_ := AnyBuf.ofTensor y
  check bits "zooReal" realK (of 0.3, (-2 : Int), ()) (bx, by_, ()) [n] n
  check bits "zooReal, no groups" realK (of 0.3, (-2 : Int), ()) (bx, by_, ()) [0] 0
  check bits "zooInt" intK ((5 : Int), (-1 : Int), ()) (bx, ()) [n] n
  check bits "mix" mixK (of (-0.2), of 0.5, true, ()) (bx, ()) [n] n
  check bits "wangHash" wangK ((4000000001 : UInt32), ()) () [n] n
  check bits "scramble" scrambleK () (bx, ()) [n] n
  -- the matrix `[[1, 0, 2], [0, 3, 0], [4, 5, 0]]` in rows
  let rp : Tensor Int32 (Fin 4) := Tensor.ofFn fun i => #[0, 2, 3, 5][i.val]!
  let col : Tensor Int32 (Fin 5) := Tensor.ofFn fun i => #[0, 2, 1, 0, 1][i.val]!
  let val : R^[5] := Tensor.ofFn fun i => of (Float.ofNat (i.val + 1))
  check bits "spmv" spmvK () (AnyBuf.ofInt32 rp, AnyBuf.ofInt32 col, AnyBuf.ofTensor val, bx, ()) [3] 3
  let pts : Tensor (SmallTensor R h(2)) (Fin 4) := Tensor.ofFn fun i => SmallTensor.ofFn1 fun c =>
    of (#[0.0, 0.0, 1.0, 0.1, 0.2, 1.0, 1.1, 1.3][2 * i.val + c.val]!)
  let tri : Tensor Int32 (Fin 2 × Fin 3) := Tensor.ofFn fun (i, c) => #[0, 1, 2, 1, 3, 2][3 * i.val + c.val]!
  check bits "meshK" meshK' () (AnyBuf.ofTensorArr pts, AnyBuf.ofInt32 tri, ()) [2] 18
  let u32 : Tensor UInt32 (Fin n) := Tensor.ofFn fun i => UInt32.ofNat (i.val * 400000007)
  let u64 : Tensor UInt64 (Fin n) := Tensor.ofFn fun i => UInt64.ofNat (i.val * 4000000000000000037)
  check bits "hashed" hashedK () (AnyBuf.ofUInt32 u32, ()) [n] n
  check bits "mix64" mix64K ((0xFEDCBA9876543210 : UInt64), (0xFEDCBA98 : UInt32), ()) (AnyBuf.ofUInt64 u64, ()) [n] n
  for m in [(2 ^ 31 - 1 : Int), 2 ^ 31, 2 ^ 40, -(2 ^ 31), -(2 ^ 31) - 1, -(2 ^ 45)] do
    check bits s!"bigInts {m}" bigIntsK (m, (2 ^ 33 : Int), ()) () [n] n
  check bits "mixedAxes" axesK' () (bx, ()) [2, 3, 2] 12
  let pos : R^[n] := Tensor.ofFn fun i => of (Float.ofNat i.val * 1.4)
  check bits "floorIn, with a proof" floorK () (AnyBuf.ofTensor pos, ()) [n] n (proved := true)

/-- The launches that are for the general way, at one scalar, but for those of a team. -/
def declinedAt (bits : R → UInt64) (of : Float → R) : IO Unit := do
  let n := 11
  let x : R^[n] := Tensor.ofFn fun i => of (Float.ofNat i.val * 1.4)
  let bx := AnyBuf.ofTensor x
  let p3 : Tensor (SmallTensor R h(3)) (Fin 5) := Tensor.ofFn fun i => SmallTensor.ofFn1 fun c =>
    of (Float.ofNat (i.val * 3 + c.val) * 0.25 - 1.0)
  check bits "a small array" vecK (SmallTensor.ofFn1 fun c => of (Float.ofNat c.val + 0.5), (1 : Int), ())
    (AnyBuf.ofTensorArr p3, ()) [5] 15 (runs := false)
  check bits "two small arrays" smallK (SmallTensor.ofFn1 fun c => of (Float.ofNat c.val + 0.5), of 0.7, (2 : Int),
    SmallTensor.ofFn1 fun c => of (0.3 - Float.ofNat c.val), ()) (bx, ()) [n] n (runs := false)
  check bits "a precondition without a proof" floorUnprovedK () (bx, ()) [n] n (runs := false)
  -- the same kernel object with a proof: the flag of the kernel alone does not refuse
  check bits "the same kernel with a proof" floorUnprovedK () (bx, ()) [n] n (proved := true)
  let y12 : R^[12] := Tensor.ofFn fun i => of (Float.ofNat i.val - 3.0)
  check bits "a context of many words" wideK (of 0.75, Env.ints manyInts _)
    (AnyBuf.ofTensor y12, AnyBuf.ofTensor y12, ())
    ((List.range 32).map fun a => if a == 0 || a == 16 then 2 else if a == 31 then 3 else 1) 12 (runs := false)
  check bits "a refused verdict" bigIntsK ((2 ^ 70 : Int), (0 : Int), ()) () [n] n (runs := false)
  check bits "the same kernel accepted" bigIntsK ((7 : Int), (0 : Int), ()) () [n] n
  -- a number that the compiler does not know, so that the kernel is no constant of the program
  let hi : Int := 16 + (← IO.monoMsNow) / 2 ^ 60
  check bits "a kernel that is not a constant" (Floor.floorLoad 0 hi).toKernel () (bx, ()) [n] n (runs := false)
    (proved := true)

/-- The run-time body of `floorOf`. -/
unsafe def floorOfImpl (k : Kernel) : Option Nat :=
  let c := Host.Jit.Prepared.ofKernelKept k
  match (HasHostScalar.hostScalar : Option (HostScalar R Rs)) with
  | none => none
  | some hs =>
    if c.flags == 0 then none
    else
      let floor := (c.cell.peek (6 + Host.Jit.precSlot (Host.Jit.precOf hs.prec))).toNat
      match k.work with
      | .lit ops => some ((floor + ops - 1) / ops)
      | _ => none

/-- The least number of groups of a launch of `k` that may be worth a team (`Host.Jit.teamFloor`). -/
@[implemented_by floorOfImpl] opaque floorOf (R : Type) {Rs : Type} [RealModelOps R Rs] (k : Kernel) : Option Nat

/-- The launches next to the least one that may be worth a team: the number of their groups. -/
def teamAt (bits : R → UInt64) (of : Float → R) : IO Nat := do
  let some floor := floorOf R scaleK | throw <| IO.userError "jit one: no facts"
  if floor > 2 ^ 24 then return floor
  for (n, runs) in [(floor - 1, true), (floor, false), (floor - 1, true)] do
    let x : R^[n] := Tensor.ofFn fun i => of (Float.ofNat (i.val % 1000) - 0.5)
    let a := of 1.25
    let same (y : R^[n]) : Bool := (List.finRange n).all fun i => bits y[i] == bits (a * x[i])
    unless same (launch scaleK (a, ()) (AnyBuf.ofTensor x, ()) [n] n false) do
      throw <| IO.userError s!"jit one: the launch of {n} groups"
    let y := one scaleK (a, ()) (AnyBuf.ofTensor x, ()) [n] n false
    unless y.isSome == runs && y.all same do
      throw <| IO.userError s!"jit one: {n} groups, the least for a team is {floor}: `launchOne` ran: {y.isSome}"
  return floor

/-- The first launches of `k` by several tasks at once; then `launchOne` runs it. -/
def threadsAt (bits : R → UInt64) (what : String) (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (m : Nat) : IO Unit := do
  let go := hide 0
  let tasks := (List.range 8).map fun i => Task.spawn (prio := .dedicated) fun _ =>
    ((launch k params ins gdims (m + go * i) false : R^[m + go * i]).data, i).2
  for t in tasks do let _ := t.get
  check bits what k params ins gdims m
end

/-- The launches that `launchOne` runs. -/
def caseRuns : IO Unit := do
  runsAt (R := Float) (·.toBits) id
  runsAt (R := Float32) (·.toBits.toUInt64) (·.toFloat32)
  IO.println "jit one: the launches of constant kernels run by one call, with the bits of the interpreter"

/-- The launches that are for the general way. -/
def caseDeclined : IO Unit := do
  declinedAt (R := Float) (·.toBits) id
  declinedAt (R := Float32) (·.toBits.toUInt64) (·.toFloat32)
  let f64 ← teamAt (R := Float) (·.toBits) id
  let f32 ← teamAt (R := Float32) (·.toBits.toUInt64) (·.toFloat32)
  IO.println s!"jit one: the other launches go the general way (a team from {f64} groups at f64, {f32} at f32)"

/-- First launches of one kernel by several threads. -/
def caseThreads : IO Unit := do
  threadsAt (R := Float) (·.toBits) "first launches by several threads, f64" threads64K () () [11] 11
  threadsAt (R := Float32) (·.toBits.toUInt64) "first launches by several threads, f32" threads32K () () [3, 4] 12
  -- the other scalar, after the kernel is kept: its first launch completes the same cell
  threadsAt (R := Float32) (·.toBits.toUInt64) "the other scalar later, f32" threads64K () () [11] 11
  threadsAt (R := Float) (·.toBits) "the other scalar later, f64" threads32K () () [3, 4] 12
  IO.println "jit one: first launches by several threads leave one complete prepared kernel"

/-- A kernel that stores the number `i`. -/
def numberK (i : Nat) : Kernel :=
  ({ sig := { params := [], bufs := [] }, body := .ret (.toReal (.litInt i)) } : ElemKernel .real).toKernel

/-- The run-time body of `keptCount`. -/
unsafe def keptCountImpl (n : Nat) : IO Nat := do
  -- the kernels as values of a small type
  let mut ks : Array NonScalar := #[]
  for i in [0:n] do
    ks := ks.push (← Runtime.markPersistent (unsafeCast (numberK i) : NonScalar))
  for x in ks do
    let k : Kernel := unsafeCast x
    if (Host.Jit.Prepared.ofKernelKept k).cell.peek 0 == 1 then throw <| IO.userError "jit one: a new cell is not empty"
  let mut count := 0
  for x in ks do
    let k : Kernel := unsafeCast x
    unless (Host.Jit.keptPrepared k).isNone do count := count + 1
  return count

/-- Of `n` kernels made here and marked as constants of the program, the number of those that are kept. -/
@[implemented_by keptCountImpl] opaque keptCount (n : Nat) : IO Nat

/-- Kernels that share a slot: 600 in 4096 slots make about 40 pairs that do. -/
def caseSlots : IO Unit := do
  let n ← keptCount 600
  need s!"one: {n} kernels of 600 are kept" (n == 600)
  IO.println "jit one: 600 constant kernels are kept, those that share a slot too"

/-! ### A call site -/

/-- A `Tensor.ofFnK` at a known scalar. -/
@[noinline] def site (a : Float) {n : Nat} (x : Float^[n]) : Float^[n] := Tensor.ofFnK fun i => a * x[i] + 0.25

-- the kernel object is a constant of the program, and the site calls `launchNewImpl`, which calls `launchOne`
open NumLean.CodegenCheck in
run_meta do
  assertIRHas ``site ["site._closed_0"]
  assertIRHas ``site ["Host.Jit.launchNewImpl"] (family := true)
  assertIRHas (``Host.Jit.launchNewImpl ++ `_redArg) ["launchOne"]
  assertIRLacks ``site ["ElemKernel.mk", "Kernel.mk"]

/-- The elements of `site`, twice: the first launch and one by `launchOne`. -/
def caseSite : IO Unit := do
  let x : Float^[11] := Tensor.ofFn fun i => Float.ofNat (i.val * 7 % 5) * 0.37 - 0.6
  for _ in [0:2] do
    let y := site 1.5 x
    need "one: the elements of a `Tensor.ofFnK`"
      ((List.finRange 11).all fun i => y[i].toBits == ((1.5 : Float) * x[i] + 0.25).toBits)
  IO.println "jit one: a `Tensor.ofFnK` launches a constant kernel, with the bits of the Lean loop"

/-- **The group.** -/
def run : IO Unit := do
  caseRuns
  caseDeclined
  caseThreads
  caseSlots
  caseSite

end NumLean.Tests.KernelLang.Host.JitOne
