/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import Tests.Kernel.Run.GroupStage

/-!
# A work-group stage with a run-time group size: the cost of a launch

The stage of `Tests/Kernel/Run/GroupStage.lean` at `Float64` on the host, with the group size `L` read from the
command line (so the kernel `stageG L` is made at run time):

| row     | launch                                                                                     |
|---------|--------------------------------------------------------------------------------------------|
| `group` | `stageRun L n`: `(stageG L).runNew`, a new kernel object at every call                     |
| `memo`  | `stageRunMemo L n`: `(Kernel.memo stageG L).runNew`, one kernel object per process and `L`   |
| `elem`  | `stageK.runFlat … kElem`: the per-element stage (each face computed twice), built once       |

`groupStageBenchmark L n₁ n₂ …` prints `row L n ns_per_call ns_per_cell`: the minimum over 5 trials of the time of
one call, a trial making calls until 50 ms have passed (at least one); a call reads one scalar of its output. The calls
differ in `τ` (from the number of the call), so none is hoisted; the outputs are checked bit for bit against `elem` once per row (`guard` on stderr).
-/

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang NumLean.Tests.KernelLang.GroupStage

namespace Benchmarks.GroupStageBenchmark

/-- The input of `n` cells. -/
def input (n : Nat) : Ins Float64 [Ty.real] :=
  (v64 (Array.ofFn fun i : Fin (3 * n) => Util.g64 5 i.val), ())

/-- The per-element kernel, built once (so `elem` measures the launch, not the making of the kernel). -/
def kElem : Kernel := stageK.toKernel

/-- The checksum of the scalars of an output. -/
def checksum (x : Array Float64) : UInt64 := x.foldl (fun a v => a * 31 + v.toBits) 7

/-- The minimum over the trials of the time of one call of `f` (ns). -/
def timeCall (f : Nat → Float64) : IO Float := do
  let mut best : Float := 1e30
  for _ in [0:5] do
    let t0 ← IO.monoNanosNow
    let mut calls := 0
    let mut acc : UInt64 := 0
    repeat
      let y := f calls
      acc := acc + y.toBits
      calls := calls + 1
      let t ← IO.monoNanosNow
      if t - t0 ≥ 50000000 then break
    let t1 ← IO.monoNanosNow
    if acc == 42 then IO.eprintln "unlikely"
    best := min best ((t1 - t0).toFloat / calls.toFloat)
  return best

def main (args : List String) : IO Unit := do
  let L := (args.headD "64").toNat!
  let ns := (args.drop 1).map String.toNat!
  for n in (if ns.isEmpty then [256, 1000000] else ns) do
    let ins := input n
    let h : Float64 := 0.125
    let tau (c : Nat) : Float64 := 0.01 + Float.ofNat (c % 7) * 1e-9
    let group := fun c => stageRun L n h (tau c) ins
    let memo := fun c => stageRunMemo L n h (tau c) ins
    let elem := fun c => (stageK.runFlat ((n : Int), (h, (tau c, ()))) ins [n] kElem rfl : Tensor Float64 (Fin (n * 3)))
    let ref := checksum (elem 0).data.toArray
    IO.eprintln s!"guard {n} group {checksum (group 0).data.toArray == ref} memo {checksum (memo 0).data.toArray == ref}"
    let one (f : Nat → Tensor Float64 (Fin (n * 3))) : Nat → Float64 := fun c =>
      if hn : 0 < n * 3 then (f c)[(⟨n * 3 - 1, by omega⟩ : Fin (n * 3))] else 0
    for (row, f) in [("group", one group), ("memo", one memo), ("elem", one elem)] do
      let t ← timeCall f
      IO.println s!"{row} {L} {n} {t} {t / n.toFloat}"

end Benchmarks.GroupStageBenchmark

def main (args : List String) : IO Unit := Benchmarks.GroupStageBenchmark.main args
