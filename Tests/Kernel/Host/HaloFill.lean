/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Host.HaloFill.Kernel
public import Tests.Kernel.Host.HaloFill.Registered
public meta import Tests.Kernel.Host.HaloFill.Kernel
public import Tests.Kernel.Host.JitCore
public meta import Tests.Kernel.Host.JitCore
public import Tests.Kernel.Machine.Neighbours
public meta import Tests.Kernel.Machine.Neighbours

/-!
# Halo fills: a kernel with many alternative conditions, compiled and launched

The four runs of the bounds analysis find different conditions for the halo fills of `HaloFill/Kernel.lean`, and
`Kernel.boundsWhen` keeps them as alternatives.

* **The number of conditions** is at most the sum over the runs, for one axis and for two. Joined into one conjunction,
  the conditions of `fill` would be tens of thousands, and its registration (`HaloFill/Registered.lean`) would take minutes.
* `run` (the group `KernelLang.Host.HaloFill.run`):
  * the launches of the fills on one, two and three axes with codes of every kind of the sides of an axis, and of the plain clamp
    `u[min(i - 2, n - 1), min(j - 2, m - 1)]` on two and on three axes, on grids of one to a few cells, at `Float64`
    and `Float32`: the bits are those of Lean's loop, and every launch runs without bounds tests, by the bound `n - 1` of the clamp
    `min(a, n - 1)`: a list of conditions holds, and the entry in C says so (`fill`), or `Host.Jit.testedLaunches` counts
    none of them (the others);
  * **the entry in C tries every list**: on launches of the periodic neighbour `prev` (`Tests/Kernel/Machine/Neighbours.lean`,
    four lists of conditions), its verdict is that of `Host.verdict`; the first list that holds is the first, the second or
    the third for some launch (the fourth holds only where one of these does). On numbers beyond `2^31`, `2^63` and `2^64`
    (`prev` and `next2`, `checkBig`) it is that verdict or a safer one.
-/

-- the checks below are functions of `Unit`, not constants: a constant is computed when the test program starts
set_option compiler.extract_closed false

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.HaloFill

open NumLean NumLean.Tensor NumLean.KernelLang
open NumLean.Tests.KernelLang.Host.JitCore (vecF vecF32 same)
open NumLean.Tests.KernelLang.MachineNeighbours (prev next2)

/-- The number of conditions of each alternative of a kernel. -/
def sizes (k : Kernel) : Option (List Nat) := (k.boundsWhen true).map (·.map List.length)

#guard sizes fill.ofFnK_1.toKernel == some [21, 19, 18, 16]
#guard sizes fill2.ofFnK_1.toKernel == some [36, 32, 30, 29]
#guard sizes fill3.ofFnK_1.toKernel == some [39, 39, 36, 27]
#guard sizes clamp2.ofFnK_1.toKernel == some [8, 6, 6]
#guard sizes clamp3.ofFnK_1.toKernel == some [12, 9, 9]

/-! ### Launches -/

section

variable {R Rs : Type} [RealModelOps R Rs]

/-- The kernel of `fill` as a launch of the JIT, and its conditions, found once. -/
structure Found where
  /-- The kernel, prepared. -/
  prepared : Host.Jit.Prepared fillLaunch.ofFnK_1.toKernel
  /-- Its conditions with lazy guards. -/
  alts : List (List InBounds.Cond)

/-- `Found`, computed. -/
@[noinline] def found (_ : Unit) : Found :=
  { prepared := Host.Jit.Prepared.ofKernel _ "fill", alts := (fillLaunch.ofFnK_1.toKernel.boundsWhen true).getD [] }

/-- The verdict of the entry on the launch of `fill`, and which lists of conditions hold for it. -/
def fillVerdict (f : Found) (hs : HostScalar R Rs) {n : Nat} (lo hi : Nat) (g : R^[1, 2, 3]) (u : R^[n, 3]) :
    Nat × List Bool :=
  let c := fillLaunch lo hi g u
  (JitCore.entryVerdict f.prepared hs c.params c.ins [n + 2 + 2] (ms := [(n + 2 + 2) * 3])
      ((Tensor.replicate 0 : R^[(n + 2 + 2) * 3]), ()) false,
    f.alts.map fun cs => fillLaunch.ofFnK_1.toKernel.condsHold [cs] c.params (Ins.views _ c.ins) [n + 2 + 2] [n + 2 + 2]
      (Ins.emags _ c.ins) (Ins.enonneg _ c.ins))

end

/-- The bits of a tensor of small vectors at `Float64`. -/
def bits64 {J : Type} {nJ : Nat} [IndexType J nJ] (x : Tensor (Float^⟦3⟧) J) : Array UInt64 :=
  (Array.finRange nJ).flatMap fun j => (Array.finRange 3).map fun k => x[IndexType.fromFin (I := J) j][k].toBits

/-- The bits of a tensor of small vectors at `Float32`. -/
def bits32 {J : Type} {nJ : Nat} [IndexType J nJ] (x : Tensor (Float32^⟦3⟧) J) : Array UInt64 :=
  (Array.finRange nJ).flatMap fun j => (Array.finRange 3).map fun k => x[IndexType.fromFin (I := J) j][k].toBits.toUInt64

/-- The bits of a tensor at `Float64`. -/
def entries64 {J : Type} {nJ : Nat} [IndexType J nJ] (x : Tensor Float J) : Array UInt64 :=
  (Array.finRange nJ).map fun j => x[IndexType.fromFin (I := J) j].toBits

/-- The codes of the two sides of an axis: periodic, or any two of an end cell, a mirror and a value. -/
def codes : List (Nat × Nat) := (3, 3) :: (List.range 3).flatMap fun lo => (List.range 3).map fun hi => (lo, hi)

/-- **The launches of `fill`** over `n` cells: the bits; a list of conditions holds and the verdict of the entry is "without
bounds tests". Returns which lists hold, for each pair of codes. -/
def checkFill (f : Found) (n : Nat) : IO (List (List Bool)) := do
  let g : Float^[1, 2, 3] := (vecF 5 : Float^[6]).reindex rfl
  let g32 : Float32^[1, 2, 3] := (vecF32 5 : Float32^[6]).reindex rfl
  let u : Float^[n, 3] := (vecF 9 : Float^[n * 3]).reindex rfl
  let u32 : Float32^[n, 3] := (vecF32 9 : Float32^[n * 3]).reindex rfl
  codes.mapM fun (lo, hi) => do
    same s!"fill {lo} {hi} over {n} cells" (bits64 (fill64 lo hi g u)) (bits64 (fillLoop lo hi g u))
    same s!"fill {lo} {hi} over {n} cells at Float32" (bits32 (fill32 lo hi g32 u32)) (bits32 (fillLoop lo hi g32 u32))
    let (v, holds) := fillVerdict f hostScalar64 lo hi g u
    unless v == 2 && holds.any id do
      throw <| IO.userError s!"fill {lo} {hi} over {n} cells: the entry gives {v}, the lists of conditions {holds}"
    pure holds

/-- **The launches of `fill2`** over `n × m` cells: the bits. That a list of conditions holds for each is in `run`: none is counted as
a launch with bounds tests. -/
def checkFill2 (n m : Nat) : IO Unit := do
  let g : Float^[2, 2, 3] := (vecF 5 : Float^[12]).reindex rfl
  let u : Float^[n, m, 3] := (vecF 9 : Float^[n * (m * 3)]).reindex rfl
  for (lo, hi) in codes do
    for (lo', hi') in codes do
      same s!"fill2 {lo} {hi} {lo'} {hi'} over {n} x {m} cells" (bits64 (fill2At64 lo hi lo' hi' g u))
        (bits64 (fill2Loop lo hi lo' hi' g u))

/-- **The launches of `fill3`** over `n × m × l` cells, with codes of every kind on each axis: the bits. -/
def checkFill3 (n m l : Nat) : IO Unit := do
  let u : Float^[n, m, l, 3] := (vecF 9 : Float^[n * (m * (l * 3))]).reindex rfl
  for (lo, hi) in codes do
    for (lo', hi') in [(3, 3), (0, 1), (2, 0)] do
      for (lo'', hi'') in [(3, 3), (1, 0), (0, 2)] do
        same s!"fill3 {lo} {hi} {lo'} {hi'} {lo''} {hi''} over {n} x {m} x {l} cells"
          (bits64 (fill3At64 lo hi lo' hi' lo'' hi'' u)) (bits64 (fill3Loop lo hi lo' hi' lo'' hi'' u))

/-- **The launches of the plain clamps** on two and on three axes: the values of Lean's loop. -/
def checkClamps (n m l : Nat) : IO Unit := do
  let u : Float^[n, m] := (vecF 9 : Float^[n * m]).reindex rfl
  same s!"clamp2 over {n} x {m}" (entries64 (clamp2At64 u))
    (entries64 (Tensor.ofFn (clampCell2 u) : Float^[n + 2 + 2, m + 2 + 2]))
  let u : Float^[n, m, l] := (vecF 9 : Float^[n * (m * l)]).reindex rfl
  same s!"clamp3 over {n} x {m} x {l}" (entries64 (clamp3At64 u))
    (entries64 (Tensor.ofFn (clampCell3 u) : Float^[n + 2 + 2, m + 2 + 2, l + 2 + 2]))

/-- **The entry of `prev`** against `Host.verdict` on launches over `g < 8` cells with `-1 ≤ n < 9` and `x` of fewer than 18
scalars. Returns how often each set of lists of conditions held. -/
def checkPrev : IO (List (List Bool × Nat)) := do
  let k := prev.toKernel
  let c := Host.Jit.Prepared.ofKernel k "prev"
  let alts := (k.boundsWhen true).getD []
  let mut seen : List (List Bool × Nat) := []
  for g in [0:8] do
    for n in MachineInBounds.ints (-1) 10 do
      for sx in [0:18] do
        let x : Float^[sx] := vecF 1
        let params : Env Float k.sig.params := (n, ())
        let ins : Ins Float k.sig.bufs := (AnyBuf.ofTensor x, ())
        let v := JitCore.verdicts c hostScalar64 params ins [g] (ms := [g]) ((Tensor.replicate 0 : Float^[g]), ()) false
        let holds := alts.map fun cs => k.condsHold [cs] params (Ins.views _ ins) [g] [g] (Ins.emags _ ins) (Ins.enonneg _ ins)
        unless v.1 == v.2 && v.1 == if holds.any id then 2 else 1 do
          throw <| IO.userError
            s!"prev over {g} cells, n = {n}, {sx} scalars: the entry gives {v.1}, Host.verdict {v.2}, the lists {holds}"
        let m := ((seen.find? (·.1 == holds)).map (·.2)).getD 0
        seen := (holds, m + 1) :: seen.filter (·.1 != holds)
  for i in [0:3] do
    unless seen.any (·.1.idxOf? true == some i) do
      throw <| IO.userError s!"prev: the list {i} of its conditions is the first that holds for no launch: {seen}"
  return seen

/-- Integers up to and beyond `2^31`, `2^63` and `2^64`, of either sign. -/
def bigInts : List Int :=
  [0, 1, 2, 3, 2 ^ 20, 2 ^ 31 - 1, 2 ^ 31, 2 ^ 40, 2 ^ 62, 2 ^ 63 - 1, 2 ^ 63, 2 ^ 64 - 1, 2 ^ 64, 2 ^ 70, -1, -(2 ^ 31),
    -(2 ^ 63)]

/-- **The entry of a kernel with several lists of conditions on great numbers**: `k` with the parameters of `launches` over the
grids `0`, `1`, `3`, `2^31`, `2^40`, `2^63`, `2^64` and `2^31 × 2^40`, with a buffer of 3 and of 8 scalars and an output of 3. The
entry is `Host.verdict` or safer (`JitCore.agree`), and equal to it when every number is at most `2^40`. Returns how often each
pair (entry, `Host.verdict`) occurred, and how many launches with a number from `2^31` on the entry accepted by a list after the
first. -/
def checkBig (what : String) (k : Kernel) (hb : k.sig.bufs = [.real]) (launches : List (List Int × Env Float k.sig.params)) :
    IO (JitCore.Seen × Nat) := do
  let c := Host.Jit.Prepared.ofKernel k what
  let alts := (k.boundsWhen true).getD []
  let mut seen : JitCore.Seen := {}
  let mut later := 0
  for (ints, params) in launches do
    for g in ([[0], [1], [3], [2 ^ 31], [2 ^ 40], [2 ^ 63], [2 ^ 64], [2 ^ 31, 2 ^ 40]] : List (List Nat)) do
      for sx in [3, 8] do
        let x : Float^[sx] := vecF 1
        let ins : Ins Float k.sig.bufs := hb ▸ ((AnyBuf.ofTensor x, ()) : Ins Float [.real])
        let v := JitCore.verdicts c hostScalar64 params ins g (ms := [3]) ((Tensor.replicate 0 : Float^[3]), ()) false
        let name := s!"{what} {ints} over {g}, {sx} scalars"
        seen ← JitCore.agree name seen [v]
        let great := (g.map Int.ofNat ++ ints).foldl (fun m a => max m a.natAbs) 0
        if great ≤ 2 ^ 40 && g.length == 1 && v.1 != v.2 then
          throw <| IO.userError s!"{name}: the entry gives {v.1}, Host.verdict {v.2}"
        if great ≥ 2 ^ 31 && v.1 == 2 then
          let first := (alts.take 1).any fun cs =>
            k.condsHold [cs] params (Ins.views _ ins) g [3] (Ins.emags _ ins) (Ins.enonneg _ ins)
          unless first do later := later + 1
  return (seen, later)

/-- **The group** (see the module documentation). -/
def run : IO Unit := do
  let t0 ← IO.monoMsNow
  let f := found ()
  IO.println s!"halo fill: {f.alts.map List.length} conditions"
  let t1 ← IO.monoMsNow
  for n in [1, 2, 3, 7] do
    let seen ← checkFill f n
    IO.println s!"halo fill over {n} cells: the lists of conditions that hold: {seen.eraseDups}"
  let t2 ← IO.monoMsNow
  let tested ← Host.Jit.testedLaunches
  checkFill2 1 2
  checkFill2 4 3
  checkFill3 1 2 1
  checkFill3 2 3 4
  for (n, m, l) in [(1, 1, 1), (1, 4, 2), (3, 2, 5)] do checkClamps n m l
  let tested' ← Host.Jit.testedLaunches
  unless tested' == tested do
    throw <| IO.userError s!"fill2, fill3 or the plain clamps: launches run with bounds tests: {tested'}, before {tested}"
  let t3 ← IO.monoMsNow
  IO.println s!"periodic neighbour: the lists of conditions that hold, and how often: {← checkPrev}"
  let (seen, _) ← checkBig "prev" prev.toKernel rfl (bigInts.map fun n => ([n], (n, ())))
  IO.println s!"periodic neighbour on great numbers: (entry, Host.verdict) and how often: {seen.toList}"
  let (seen, later) ← checkBig "next2" next2.toKernel rfl
    (bigInts.flatMap fun a => bigInts.map fun b => ([a, b], (a, b, ())))
  IO.println s!"second neighbour on great numbers: (entry, Host.verdict) and how often: {seen.toList}; accepted by a later list: {later}"
  if later == 0 then throw <| IO.userError "next2: no launch with a great number is accepted by a later list"
  IO.println s!"halo fill: the conditions {t1 - t0} ms, the launches {t2 - t1} ms, those on two and three axes {t3 - t2} ms"

end NumLean.Tests.KernelLang.Host.HaloFill
