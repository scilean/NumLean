/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import Tests.Kernel.Notation.EulerStage

/-!
# K5's Euler 2D stage kernels against their short forms

The kernels of `Tests/Kernel/Notation/EulerStage.lean` at `Float64` on the host, on an `nx × ny` grid: K5's
(`euler2K`, `heun2K`, a flux per axis) and the short forms (`euler2ShortK`, `heun2ShortK`), whose flux takes the
axis as an argument and reads the momentum along it as a computed component `U[1 + a]`. The question is whether that
component costs at run time (in C it is a chain of `?:` over the components unless the axis is folded).

`eulerStageBenchmark n₁ n₂ …` prints `row n per ns_per_call ns_per_cell` for the grids `n × n`, periodic (`per = 1`)
and outflow (`0`): the minimum over 5 trials of the time of one call, a trial making calls until 100 ms have passed
(at least one); a call reads one scalar of its output. The calls differ in `τ` (from the number of the call), so
none is hoisted; each short form is checked bit for bit against K5's once per grid (`guard` on stderr). One thread.
-/

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang NumLean.Tests.KernelLang.EulerStage

namespace Benchmarks.EulerStageBenchmark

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
      if t - t0 ≥ 100000000 then break
    let t1 ← IO.monoNanosNow
    if acc == 42 then IO.eprintln "unlikely"
    best := min best ((t1 - t0).toFloat / calls.toFloat)
  return best

/-- The kernels, built once (a row measures the launch, not the making of the kernel). -/
def kEuler2 : Kernel := euler2K.toKernel
def kEuler2Short : Kernel := euler2ShortK.toKernel
def kHeun2 : Kernel := heun2K.toKernel
def kHeun2Short : Kernel := heun2ShortK.toKernel

def main (args : List String) : IO Unit := do
  let ns := args.map String.toNat!
  for n in (if ns.isEmpty then [64, 512] else ns) do
    for per in [(0 : Int), 1] do
      let u := v64 (state 4 (n * n) 23)
      let v := v64 (state 4 (n * n) 24)
      let p (c : Nat) : Env Float64 euler2K.sig.params :=
        ((n : Int), ((n : Int), (per, (1.4, (0.02, (0.025, (0.004 + Float.ofNat (c % 7) * 1e-9, ())))))))
      let d := [n, n]
      let size := axesSize d * 4
      let last (t : Tensor Float64 (Fin size)) : Float64 :=
        if h : 0 < size then t[(⟨size - 1, by omega⟩ : Fin size)] else 0
      let e2 := fun c => (euler2K.runFlat (p c) (u, ()) d kEuler2 rfl : Tensor Float64 (Fin size))
      let e2s := fun c => (euler2ShortK.runFlat (p c) (u, ()) d kEuler2Short rfl : Tensor Float64 (Fin size))
      let h2 := fun c => (heun2K.runFlat (p c) (u, v, ()) d kHeun2 rfl : Tensor Float64 (Fin size))
      let h2s := fun c => (heun2ShortK.runFlat (p c) (u, v, ()) d kHeun2Short rfl : Tensor Float64 (Fin size))
      IO.eprintln s!"guard {n} {per} euler2 {checksum (e2 0).data.toArray == checksum (e2s 0).data.toArray} \
        heun2 {checksum (h2 0).data.toArray == checksum (h2s 0).data.toArray}"
      for (row, f) in [("euler2K", e2), ("euler2ShortK", e2s), ("heun2K", h2), ("heun2ShortK", h2s)] do
        let t ← timeCall fun c => last (f c)
        IO.println s!"{row} {n} {per} {t} {t / (n * n).toFloat}"

end Benchmarks.EulerStageBenchmark

def main (args : List String) : IO Unit := Benchmarks.EulerStageBenchmark.main args
