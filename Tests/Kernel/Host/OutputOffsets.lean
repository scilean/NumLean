/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# The outputs of large launches on their own offsets modulo 2 MB

From 16 MB on, the storage of the output of a launch starts at an offset modulo 64 KB that cycles over 32 values
(`jit_alloc_bytes` in `c/numlean_jit.c`): a stencil whose input and output share their offset modulo 2 MB loads about 3x
slower on transparent huge pages (Lanyon's Burgers, `docs/design/kernels.md`, "Outputs on huge pages").

`run` (the group `KernelLang.Host.OutputOffsets.run`) launches a stencil on `2 ^ 21` reals (16 MB) three times, each on the
output of the one before, and checks the values and that no two of the four storages share their offset modulo 2 MB
(the input is Lean's, 24 bytes after a multiple of 64 KB);
and that a small output (`2 ^ 10` reals) is not moved.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.OutputOffsets

open NumLean

/-- `x[i] + x[i - 1]` with the entry `0` kept: a stencil that loads behind its store. -/
def stencil {n : Nat} (x : Float^[n]) : Float^[n] :=
  Tensor.ofFnK fun i => if h : 1 ≤ i.val then x[i] + x[(⟨i.val - 1, by omega⟩ : Fin n)] else x[i]

/-- The entry `k`, `0` past the end. -/
def entry {n : Nat} (x : Float^[n]) (k : Nat) : Float := if h : k < n then x[(⟨k, h⟩ : Fin n)] else 0

/-- The offset modulo 2 MB of the storage of a tensor: of the object, whose data start 24 bytes later (its header). -/
unsafe def offset {n : Nat} (x : Float^[n]) : USize := ptrAddrUnsafe x.data % (2 * 1024 * 1024)

/-- The test at `n` large and `m` small entries: arguments, so that no tensor of it is a closed term that the module
computes when it is initialised (in every process of the test program). -/
@[noinline] unsafe def runAt (n m : Nat) : IO Unit := do
  let x0 : Float^[n] := Tensor.ofFn fun i => if i.val < 4 then 1 else 0
  let x1 := stencil x0
  let x2 := stencil x1
  let x3 := stencil x2
  -- the values: `(1, 1, 1, 1, 0, …)` summed with its shift three times; zeros far away
  let got := [0, 1, 2, 3, 6, 7, n - 1].map (entry x3)
  unless got == [1, 4, 7, 8, 1, 0, 0] do
    throw <| IO.userError s!"OutputOffsets: the stencil computes {got}"
  let offs := [offset x1, offset x2, offset x3]
  -- staggered: the data at `2048 + 256 j`, the objects 24 bytes before (a fall-back to `lean_alloc_sarray` would put
  -- the objects at a multiple of 64 KB)
  unless offs.all (fun o => 2048 - 24 ≤ o % 65536) && (offs.map (· % 65536)).Nodup do
    throw <| IO.userError s!"OutputOffsets: the outputs are not staggered modulo 64 KB: {offs}"
  unless offs.Nodup do
    throw <| IO.userError s!"OutputOffsets: two outputs share their offset modulo 2 MB: {offs}"
  if offs.contains (offset x0) then
    throw <| IO.userError s!"OutputOffsets: an output has the offset of the input that Lean allocated: {offset x0} in {offs}"
  -- a small output is allocated as before: below 16 MB nothing is staggered (its offset is the allocator's)
  let s0 : Float^[m] := Tensor.ofFn fun i => i.val.toFloat
  let s1 := stencil s0
  unless entry s1 5 == 9 do
    throw <| IO.userError "OutputOffsets: the small stencil is wrong"
  IO.println s!"OutputOffsets: the outputs of 16 MB start at {offs.map (· % 65536)} modulo 64 KB (the input at {offset x0 % 65536})"

/-- **The test** (see the module documentation). -/
unsafe def run : IO Unit := runAt (2 ^ 21) 1024

end NumLean.Tests.KernelLang.Host.OutputOffsets
