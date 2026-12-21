/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import NumLean.Kernel.Machine.BoundLemmas
public meta import NumLean.Kernel.Machine.BoundLemmas
public import NumLean.Kernel.Machine.IntRange
public meta import NumLean.Kernel.Machine.IntRange
public import Tests.Kernel.Lib.Functions
public meta import Tests.Kernel.Lib.Functions
public import Tests.Kernel.Lib.IntVectors
public meta import Tests.Kernel.Lib.IntVectors
public import Tests.Kernel.Run.IntBuffers
public meta import Tests.Kernel.Run.IntBuffers
public import Tests.Kernel.Codegen.Kernels
public meta import Tests.Kernel.Codegen.Kernels

/-!
# The integer width of real launches: the polynomial and the analysis of one launch

The kernels of the tests of `Lib/` and of the code generator whose launches had no machine integers, on launches
on tensors (`Ins`), with `Kernel.launchWidth` (the polynomial of the kernel, `Kernel.bound`) and
`Kernel.launchWidthAt` (the analysis of the launch, `Kernel.boundAt`):

* `zooInt` (a counter in a loop, quotients by a parameter): it has a polynomial now;
* `shiftMax` (an integer primitive with a range rule, `imaxP`) and `ivecOps` (small arrays of integers built from
  the position and the extents): no polynomial, because the range rule of a primitive is asked with intervals of
  integers; the analysis of the launch gives 32-bit integers. `laplaceExt d` and `coords d` have one: what they read
  from an `int[d]` is one of the integers stored to it (`Prim.picks`);
* `spmv` (index buffers): the analysis of the launch needs the range of the buffers as the polynomial does;
* `farIndex` (an offset of magnitude `5e18` that is added and subtracted again): the analysis of the launch keeps
  the signs and gives 64-bit integers; a counter in a loop with literal ends.

Each launch that gets a width here is covered by `Kernel.Lemmas.evalGroupW_eq_evalGroup_of_launchWidth` or
`…_of_launchWidthAt`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.MachineBoundAt

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang

/-- A tensor of `n` reals. -/
def vec (n : Nat) : Float64^[n] := Tensor.ofFn fun i => Float.ofNat i.val

/-! ### `zooInt`: a counter -/

open Codegen in
#guard zooInt.toKernel.bound.isSome

/-- The width of a launch of `zooInt` over `n` work items, by the polynomial and by the analysis of the launch. -/
def zooWidths (n : Nat) (m d : Int) : Option IntW × Option IntW :=
  let ins : Ins Float64 Codegen.zooInt.sig.bufs := (↑(vec 6), ())
  (Codegen.zooInt.toKernel.launchWidth (m, (d, ())) ins [n] [n],
   Codegen.zooInt.toKernel.launchWidthAt (m, (d, ())) ins [n] [n])

#guard zooWidths 9 5 2 == (some .i32, some .i32)
#guard zooWidths 9 (-4) (-3) == (some .i32, some .i32)
#guard zooWidths 9 3 0 == (some .i32, some .i32)
-- `i * i` and the counter of `k * k` pass `2 ^ 31` for a hundred thousand work items
#guard zooWidths 100000 7 (-1) == (some .i64, some .i64)

/-! ### `shiftMax`: an integer primitive with a range rule -/

#guard Functions.shiftMax.toKernel.bound.isNone

/-- The width of a launch of `shiftMax` over `n` work items on a buffer of `n` reals. -/
def shiftWidths (n : Nat) : Option IntW × Option IntW :=
  let ins : Ins Float64 Functions.shiftMax.sig.bufs := (↑(vec n), ())
  (Functions.shiftMax.toKernel.launchWidth () ins [n] [n], Functions.shiftMax.toKernel.launchWidthAt () ins [n] [n])

#guard shiftWidths 100 == (none, some .i32)
#guard shiftWidths 5000 == (none, some .i32)
-- the bound of the launch: `max (gid - 5) 3` is in `[3, 99]`, and the greatest integer is the size, `100`
#guard Functions.shiftMax.toKernel.boundAt (R := Float64) () (Ins.views _ ((↑(vec 100), ()) : Ins Float64 [.real]))
  [100] [100] [] == some 100

/-! ### Small arrays of integers -/

#guard IntVectors.ivecOps.toKernel.bound.isNone
-- the components read from an `int[d]` keep the bounds of what was stored (`Prim.picks`)
#guard (IntVectors.laplaceExt 2).toKernel.bound.isSome
#guard (IntVectors.coords 3).toKernel.bound.isSome

#guard IntVectors.ivecOps.toKernel.launchWidthAt (R := Float64) () () [12] [12] == some .i32
#guard IntVectors.ivecOps.toKernel.launchWidthAt (R := Float64) () () [20000] [20000] == some .i32
-- `p * q` has the component `gid * (2 gid + 1)`
#guard IntVectors.ivecOps.toKernel.launchWidthAt (R := Float64) () () [200000] [200000] == some .i64

/-- The width of a launch of `laplaceExt 2` on a grid of `ny × nx` reals. -/
def laplaceWidth (ny nx : Nat) : Option IntW :=
  let u : Tensor Float64 (Fin ny × Fin nx) := Tensor.ofFn fun _ => 1.0
  let ins : Ins Float64 (IntVectors.laplaceExt 2).sig.bufs := (↑u, ())
  (IntVectors.laplaceExt 2).toKernel.launchWidthAt ((1.0 : Float64), ()) ins [ny * nx] [ny * nx]

#guard laplaceWidth 10 10 == some .i32
#guard laplaceWidth 300 200 == some .i32

#guard (IntVectors.coords 3).toKernel.launchWidthAt (R := Float64) () () [4, 5, 6] [120] == some .i32
#guard (IntVectors.coords 2).toKernel.launchWidthAt (R := Float64) () () [3000, 2000] [6000000] == some .i32

/-! ### Index buffers: the range of the buffer decides, in both analyses -/

/-- The widths of a launch of `spmv` on a banded matrix of `n` rows, the index buffers made by `mk`. -/
def spmvWidths (n : Nat) (mk : {m : Nat} → Tensor Int32 (Fin m) → AnyBuf Float64 .int) : Option IntW × Option IntW :=
  let nnz := 3 * n
  let rowptr : Tensor Int32 (Fin (n + 1)) := Tensor.ofFn fun i => Int32.ofNat (3 * i.val)
  let col : Tensor Int32 (Fin nnz) := Tensor.ofFn fun i => Int32.ofNat ((i.val / 3 + i.val % 3) % n)
  let ins : Ins Float64 IntBuffers.spmv.sig.bufs := (mk rowptr, mk col, ↑(vec nnz), ↑(vec n), ())
  (IntBuffers.spmv.toKernel.launchWidth () ins [n] [n], IntBuffers.spmv.toKernel.launchWidthAt () ins [n] [n])

#guard spmvWidths 200 AnyBuf.ofInt32Ranged == (some .i32, some .i32)
-- the range of the storage type has the element `-2 ^ 31`, whose magnitude is not below `2 ^ 31`
#guard spmvWidths 200 AnyBuf.ofInt32 == (some .i64, some .i64)

/-! ### Signs: an offset far outside any buffer that comes back into it -/

/-- Index arithmetic far outside the buffer that comes back into it. -/
def farIndex : ElemKernel .real := kernel% (off : int) [x] =>
  let j := gid + off
  return x[j - off] + real((j - off) % 7) + real(j / off)

/-- The widths of a launch of `farIndex` over 16 work items with the offset `off`. -/
def farWidths (off : Int) : Option IntW × Option IntW :=
  let ins : Ins Float64 farIndex.sig.bufs := (↑(vec 16), ())
  (farIndex.toKernel.launchWidth (off, ()) ins [16] [16], farIndex.toKernel.launchWidthAt (off, ()) ins [16] [16])

#guard farIndex.toKernel.bound.isSome
#guard farWidths 1000 == (some .i32, some .i32)
-- the polynomial bounds `j - off` by `groups + 2 |off|`, above `2 ^ 63`; the analysis of the launch knows that
-- `j - off` is in `[0, 15]` and `j` in `[off, off + 15]`
#guard farWidths (-5000000000000000000) == (none, some .i64)
#guard farWidths (10 ^ 30) == (none, none)

/-- An `int` counter in a loop with literal ends. -/
def counterK : ElemKernel .real := kernel% [x] =>
  let mut c := 0
  for k in [0:5] do
    c := c + k
  return x[gid] + real(c)

#guard counterK.toKernel.bound.isSome
#guard counterK.toKernel.launchWidth (R := Float64) () ((↑(vec 16), ()) : Ins Float64 [.real]) [16] [16] == some .i32
-- five iterations of a step of at most `5` (the magnitude of the loop variable is bounded by its ends): the
-- counter is at most `25`, `c + k` at most `30`; the exact values are `10` and `10`
#guard counterK.toKernel.boundAt (R := Float64) () (Ins.views _ ((↑(vec 3), ()) : Ins Float64 [.real])) [3] [3] []
  == some 30

/-! ### The theorems do not depend on anything unproved -/

/--
info: 'NumLean.KernelLang.Kernel.Lemmas.evalGroupW_eq_evalGroup_of_launchWidthAt' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms Kernel.Lemmas.evalGroupW_eq_evalGroup_of_launchWidthAt

end NumLean.Tests.KernelLang.MachineBoundAt
