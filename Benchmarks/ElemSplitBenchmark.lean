/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import Tests.Kernel.Run.ElemSplit

/-!
# A per-element kernel with three outputs: the cost of a launch

The half step of `B` of `Tests/Kernel/Run/ElemSplit.lean` (`yeeB`) at `Float64` on the host, on an `nx × nx` grid:

| row      | launch                                                                                          |
|----------|-------------------------------------------------------------------------------------------------|
| `split`  | `yeeB.runSplit`: one launch, the three components into three fresh outputs                      |
| `inpl`   | `yeeBStep` (`runSplitInPlace`): the same into the buffers of `B`, which the caller still holds, so each is copied first |
| `three`  | `yeeBx.runFlat`, `yeeBy.runFlat`, `yeeBz.runFlat`: three per-element kernels of one output each |

The kernels are built once (`K :=`), so the rows measure the launches. `elemSplitBenchmark n₁ n₂ …` prints
`row nx cells ns_per_call ns_per_cell`: the minimum over 5 trials of the time of one call, a trial making calls until
50 ms have passed; a call reads one scalar of each output. The calls differ in `ax` (from the number of the call),
so none is hoisted; the outputs are checked bit for bit against `three` once per size (`guard` on stderr).
-/

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang NumLean.Tests.KernelLang.ElemSplit

namespace Benchmarks.ElemSplitBenchmark

/-- The component `x` of the half step alone. -/
def yeeBx : ElemKernel .real := kernel% (nx ny : int) (ax ay : real) [ex, ey, ez, bx, by_, bz] : real =>
  let i := gid / ny
  let j := gid % ny
  let jn := select(j + 1 < ny, j + 1, 0)
  return bx[gid] - ay * (ez[i * ny + jn] - ez[gid])

/-- The component `y` of the half step alone. -/
def yeeBy : ElemKernel .real := kernel% (nx ny : int) (ax ay : real) [ex, ey, ez, bx, by_, bz] : real =>
  let i := gid / ny
  let j := gid % ny
  let iN := select(i + 1 < nx, i + 1, 0)
  return by_[gid] + ax * (ez[iN * ny + j] - ez[gid])

/-- The component `z` of the half step alone. -/
def yeeBz : ElemKernel .real := kernel% (nx ny : int) (ax ay : real) [ex, ey, ez, bx, by_, bz] : real =>
  let i := gid / ny
  let j := gid % ny
  let iN := select(i + 1 < nx, i + 1, 0)
  let jn := select(j + 1 < ny, j + 1, 0)
  return bz[gid] - (ax * (ey[iN * ny + j] - ey[gid]) - ay * (ex[i * ny + jn] - ex[gid]))

/-- The kernels, built once. -/
def kSplit : Kernel := yeeB.toKernelSplit
def kx : Kernel := yeeBx.toKernel
def ky : Kernel := yeeBy.toKernel
def kz : Kernel := yeeBz.toKernel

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

/-- The last scalar of an output (`0` when empty). -/
def last {m : Nat} (x : Tensor Float64 (Fin m)) : Float64 :=
  if h : 0 < m then x[(⟨m - 1, by omega⟩ : Fin m)] else 0

def main (args : List String) : IO Unit := do
  let sizes := args.map String.toNat!
  for nx in (if sizes.isEmpty then [16, 1000] else sizes) do
    let n := nx * nx
    let t (b : Nat) : AnyBuf Float64 .real := AnyBuf.ofTensor (Util.t64 n (fun i => Util.g64 (b + 1) i))
    let ins : Ins Float64 yeeB.sig.bufs := (t 0, t 1, t 2, t 3, t 4, t 5, ())
    let ay : Float64 := 0.25
    let ax (c : Nat) : Float64 := 0.375 + Float.ofNat (c % 7) * 1e-9
    let p (c : Nat) : Env Float64 yeeB.sig.params := ((nx : Int), ((nx : Int), (ax c, (ay, ()))))
    let split := fun c => yeeB.runSplit (p c) ins [n] kSplit rfl
    let inpl := fun c => yeeBStep nx nx (ax c) ay ins
    let three := fun c =>
      ((yeeBx.runFlat (p c) ins [n] kx rfl : Tensor Float64 (Fin (n * 1))),
       (yeeBy.runFlat (p c) ins [n] ky rfl : Tensor Float64 (Fin (n * 1))),
       (yeeBz.runFlat (p c) ins [n] kz rfl : Tensor Float64 (Fin (n * 1))))
    let ref := match three 0 with
      | (x, y, z) => [checksum x.data.toArray, checksum y.data.toArray, checksum z.data.toArray]
    let gs := match split 0 with
      | (x, y, z, ()) => [checksum x.data.toArray, checksum y.data.toArray, checksum z.data.toArray]
    let gi := match inpl 0 with
      | (x, y, z, ()) => [checksum x.data.toArray, checksum y.data.toArray, checksum z.data.toArray]
    IO.eprintln s!"guard {nx} split {gs == ref} inpl {gi == ref}"
    let rows : List (String × (Nat → Float64)) := [
      ("split", fun c => match split c with | (x, y, z, ()) => last x + last y + last z),
      ("inpl", fun c => match inpl c with | (x, y, z, ()) => last x + last y + last z),
      ("three", fun c => match three c with | (x, y, z) => last x + last y + last z)]
    for (row, f) in rows do
      let tm ← timeCall f
      IO.println s!"{row} {nx} {n} {tm} {tm / n.toFloat}"

end Benchmarks.ElemSplitBenchmark

def main (args : List String) : IO Unit := Benchmarks.ElemSplitBenchmark.main args
