/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Host.HaloFill.Kernel
public meta import Tests.Kernel.Host.HaloFill.Kernel
public import Tests.Kernel.Host.JitCore
public meta import Tests.Kernel.Host.JitCore

/-!
# Halo fills: a kernel with many alternative conditions, compiled and launched

The four runs of the bounds analysis find different conditions for the halo fills of `HaloFill/Kernel.lean`, and
`Kernel.boundsWhen` keeps them as alternatives.

* **The number of conditions** is at most the sum over the runs, for one axis and for two. Joined into one conjunction,
  the conditions of `fill` were 33274, and its registration and first launch took minutes.
* `run` (the group `KernelLang.Host.HaloFill.run`): the launches of both fills for every pair of codes of the sides of an axis,
  on grids of one to a few cells, at `Float64` and `Float32`: the bits are those of Lean's loop; the verdict of the entry in
  C is the one of `Host.verdict`, also where the first list of conditions fails and a later one holds.
-/

-- the checks below are functions of `Unit`, not constants: a constant is computed when the test program starts
set_option compiler.extract_closed false

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.HaloFill

open NumLean NumLean.Tensor NumLean.KernelLang
open NumLean.Tests.KernelLang.Host.JitCore (vecF vecF32 same)

/-- The number of conditions of each alternative of a kernel. -/
def sizes (k : Kernel) : Option (List Nat) := (k.boundsWhen true).map (·.map List.length)

#guard sizes fill.ofFnK_1.toKernel == some [24, 28, 21, 22]
#guard sizes fill2.ofFnK_1.toKernel == some [42, 53, 36, 39]

/-! ### Launches -/

section

variable {R Rs : Type} [RealModelOps R Rs]

/-- The verdict of the entry of the launch of `fill`, that of `Host.verdict`, and which lists of conditions hold. -/
def fillVerdicts (hs : HostScalar R Rs) {n : Nat} (lo hi : Nat) (g : R^[1, 2, 3]) (u : R^[n, 3]) : (Nat × Nat) × List Bool :=
  let c : OfFnKernel R fun c : Fin (n + 2 + 2) =>
    fillCell (fun s : Fin 2 => if s.val = 0 then lo else hi) (fun s => ⊞ (k : Fin 3) => g[((0 : Fin 1), s, k)]) u c := by
      compile_ofFn
  let k := c.kernel.toKernel
  (JitCore.verdicts (Host.Jit.Prepared.ofKernelMemo k) hs c.params c.ins [n + 2 + 2] (ms := [(n + 2 + 2) * 3])
      ((Tensor.replicate 0 : R^[(n + 2 + 2) * 3]), ()) false,
    ((k.boundsWhen true).getD []).map fun cs => k.condsHold [cs] c.params (Ins.views _ c.ins) [n + 2 + 2] [n + 2 + 2]
      (Ins.emags _ c.ins) (Ins.enonneg _ c.ins))

end

/-- The bits of a tensor of small vectors at `Float64`. -/
def bits64 {J : Type} {nJ : Nat} [IndexType J nJ] (x : Tensor (Float^⟦3⟧) J) : Array UInt64 :=
  (Array.finRange nJ).flatMap fun j => (Array.finRange 3).map fun k => x[IndexType.fromFin (I := J) j][k].toBits

/-- The bits of a tensor of small vectors at `Float32`. -/
def bits32 {J : Type} {nJ : Nat} [IndexType J nJ] (x : Tensor (Float32^⟦3⟧) J) : Array UInt64 :=
  (Array.finRange nJ).flatMap fun j => (Array.finRange 3).map fun k => x[IndexType.fromFin (I := J) j][k].toBits.toUInt64

/-- The codes of the two sides of an axis: periodic, or any two of an end cell, a mirror and a value. -/
def codes : List (Nat × Nat) := (3, 3) :: (List.range 3).flatMap fun lo => (List.range 3).map fun hi => (lo, hi)

/-- **The launches of `fill`** over `n` cells: the bits, and the verdicts. Returns how often each verdict and set of lists
that hold occurred. -/
def checkFill (n : Nat) : IO (List ((Nat × Nat) × List Bool)) := do
  let g : Float^[1, 2, 3] := (vecF 5 : Float^[6]).reindex rfl
  let g32 : Float32^[1, 2, 3] := (vecF32 5 : Float32^[6]).reindex rfl
  let u : Float^[n, 3] := (vecF 9 : Float^[n * 3]).reindex rfl
  let u32 : Float32^[n, 3] := (vecF32 9 : Float32^[n * 3]).reindex rfl
  codes.mapM fun (lo, hi) => do
    same s!"fill {lo} {hi} over {n} cells" (bits64 (fill lo hi g u)) (bits64 (fillLoop lo hi g u))
    same s!"fill {lo} {hi} over {n} cells at Float32" (bits32 (fill lo hi g32 u32)) (bits32 (fillLoop lo hi g32 u32))
    let v := fillVerdicts hostScalar64 lo hi g u
    unless v.1.1 == v.1.2 do
      throw <| IO.userError s!"fill {lo} {hi} over {n} cells: the entry gives {v.1.1}, Host.verdict {v.1.2}"
    pure v

/-- **The launches of `fill2`** over `n × m` cells: the bits. -/
def checkFill2 (n m : Nat) : IO Unit := do
  let g : Float^[2, 2, 3] := (vecF 5 : Float^[12]).reindex rfl
  let u : Float^[n, m, 3] := (vecF 9 : Float^[n * (m * 3)]).reindex rfl
  for (lo, hi) in codes do
    for (lo', hi') in codes do
      same s!"fill2 {lo} {hi} {lo'} {hi'} over {n} x {m} cells" (bits64 (fill2 lo hi lo' hi' g u))
        (bits64 (fill2Loop lo hi lo' hi' g u))

/-- **The group** (see the module documentation). -/
def run : IO Unit := do
  for n in [1, 2, 3, 7] do
    let seen ← checkFill n
    IO.println s!"halo fill over {n} cells: {repr seen.eraseDups}"
  checkFill2 1 2
  checkFill2 4 3

end NumLean.Tests.KernelLang.Host.HaloFill
