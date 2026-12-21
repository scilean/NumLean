/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# The outputs of large launches on their own offsets modulo 2 MB

From 1 MB on, the storage of the output of a launch starts at an offset modulo 64 KB that cycles over 32 values
(`jit_alloc_bytes` in `c/numlean_jit.c`): a stencil whose input and output share their offset modulo 2 MB loads about 3x
slower on transparent huge pages (Lanyon's Burgers, `docs/design/kernels.md`, "Outputs on huge pages").

`run` (the group `KernelLang.Host.OutputOffsets.run`) launches a stencil three times, each on the output of the one before,
at `2 ^ 17` reals (1 MB, the first size that is staggered), just below `2 ^ 21` (16 MB) and at `2 ^ 21`, and checks the
values and that the three outputs are staggered, no two at one offset modulo 64 KB, so none at one modulo 2 MB. Below
1 MB the offset is the allocator's: `2 ^ 10` reals are launched for their values only.

`jit_alloc_bytes` writes the header of such an output itself, as `lean_alloc_sarray` of the toolchain does. `checkHeader`
compares the header with the one of a `ByteArray` of the same capacity that Lean's runtime allocates, so a toolchain that
changes the header of a large scalar array fails here.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.OutputOffsets

open NumLean

/-- `x[i] + x[i - 1]` with the entry `0` kept: a stencil that loads behind its store. -/
def stencil {n : Nat} (x : Float^[n]) : Float^[n] :=
  Tensor.ofFnK fun i => if h : 1 ≤ i.val then x[i] + x[(⟨i.val - 1, by omega⟩ : Fin n)] else x[i]

/-- The entry `k`, `0` past the end. -/
def entry {n : Nat} (x : Float^[n]) (k : Nat) : Float := if h : k < n then x[(⟨k, h⟩ : Fin n)] else 0

/-- The offset modulo 64 KB of the storage of a tensor: of the object, whose data start 24 bytes later (its header). -/
unsafe def offset {n : Nat} (x : Float^[n]) : USize := ptrAddrUnsafe x.data % 65536

/-- The word `i` of the head of a `ByteArray`, before its data: `0` the header of the object (the count of references, the
size class, the size of an element and the tag), `1` the size, `2` the capacity. It reads with `Host.Jit.ctxWord`, whose
index counts words from the data, modulo `2 ^ 64`. -/
@[noinline] unsafe def headWord (b : @& ByteArray) (i : USize) : USize := KernelLang.Host.Jit.ctxWord b (i - 3)

/-- The head of the storage of the output `x` is that of an array which Lean's runtime allocates with this capacity,
neither of them shared. -/
@[noinline] unsafe def checkHeader {n : Nat} (x : Float^[n]) : IO Unit := do
  let b : ByteArray := unsafeCast x.data
  let ref := ByteArray.emptyWithCapacity (8 * n)
  let got := (headWord b 0, headWord b 1, headWord b 2)
  let want := (headWord ref 0, (8 * n).toUSize, headWord ref 2)
  unless got == want do
    throw <| IO.userError s!"OutputOffsets: the head of an output of {n} reals is {got}, Lean's is {want}"

/-- The test at `n` entries: an argument, so that no tensor of it is a closed term that the module computes when it is
initialised (in every process of the test program). `staggered`: whether the outputs are large enough. -/
@[noinline] unsafe def runAt (n : Nat) (staggered : Bool) : IO Unit := do
  let x0 : Float^[n] := Tensor.ofFn fun i => if i.val < 4 then 1 else 0
  let x1 := stencil x0
  let x2 := stencil x1
  let x3 := stencil x2
  -- the values: `(1, 1, 1, 1, 0, …)` summed with its shift three times; zeros far away
  let got := [0, 1, 2, 3, 6, 7, n - 1].map (entry x3)
  unless got == [1, 4, 7, 8, 1, 0, 0] do
    throw <| IO.userError s!"OutputOffsets: the stencil over {n} reals computes {got}"
  let offs := [offset x1, offset x2, offset x3]
  if staggered then
    -- the data at `2048 + 256 j`, the objects 24 bytes before (a fall-back to `lean_alloc_sarray` would put large
    -- objects at a multiple of 64 KB)
    unless offs.all (fun o => 2048 - 24 ≤ o && o ≤ 2048 - 24 + 256 * 31 && (o + 24) % 256 == 0) && offs.Nodup do
      throw <| IO.userError s!"OutputOffsets: the outputs of {n} reals are not staggered modulo 64 KB: {offs}"
    checkHeader x3
    IO.println s!"OutputOffsets: the outputs of {n} reals start at {offs} modulo 64 KB (the input at {offset x0})"

/-- **The test** (see the module documentation). -/
unsafe def run : IO Unit := do
  runAt (2 ^ 10) false
  for n in [2 ^ 17, 2 ^ 21 - 7000, 2 ^ 21] do
    runAt n true

end NumLean.Tests.KernelLang.Host.OutputOffsets
