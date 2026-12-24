/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean

/-!
# `floor`/`ceil`/`round` benchmark

`ROps.floor`/`ceil`/`round` return the rounded float (`Float.floor` and friends, compiled to C
`floor`/`ceil`/`round`). Each row times a body that returns an `Int` through
`(Float.floor x).toInt64.toInt` (`Float32`: `.toInt32.toInt`), which saturates, against the `ROps`
projection called from generic `[ROps R]` code specialised at `Float`/`Float32`; the two
sides run alternately run by run (the `timePair` pattern of `ForAllBenchmark`) because the clock of
a laptop core moves 1.6–3.6 GHz within one execution.

Inputs: `n` pseudo-random values (xorshift) in a `FloatArray`, in two distributions. Float
results are accumulated in a `Float` (`Float32`), integer results in an `Int64` (a bignum
accumulator on the hot path would dominate the measurement).

Run with `lake exe floorBenchmark [n] [runs] [order] [rows]`; `order` (0 or 1) selects which side
runs first in the first run, `rows = cand` runs only the candidate bit-manipulation rows. `Benchmarks/floorBenchmark.sh` runs it pinned and gated.
-/

open NumLean

namespace Benchmarks.FloorBenchmark

@[inline] def nextRand (s : UInt64) : UInt64 :=
  let s := s ^^^ (s <<< 13)
  let s := s ^^^ (s >>> 7)
  s ^^^ (s <<< 17)

/-- `n` values `(u - 1/2) * 2e6` (random signs, `|x| < 1e6`) and `n` values `u * 1e6 + 1`
(positive, `1 ≤ x < 1e6`), `u` uniform in `[0, 1)`. -/
def makeData (n : Nat) : FloatArray × FloatArray := Id.run do
  let mut s : UInt64 := 12345
  let mut xs : FloatArray := FloatArray.emptyWithCapacity n
  let mut ys : FloatArray := FloatArray.emptyWithCapacity n
  for _ in [0:n] do
    s := nextRand s
    let u := s.toFloat / 18446744073709551616.0
    xs := xs.push ((u - 0.5) * 2.0e6)
    ys := ys.push (u * 1.0e6 + 1.0)
  return (xs, ys)

/-! ## The `Int`-returning bodies -/

@[inline] def oldFloor (x : Float) : Int := (Float.floor x).toInt64.toInt
@[inline] def oldCeil (x : Float) : Int := (Float.ceil x).toInt64.toInt
@[inline] def oldRound (x : Float) : Int := (Float.round x).toInt64.toInt
@[inline] def oldFloor32 (x : Float32) : Int := (Float32.floor x).toInt32.toInt
@[inline] def oldCeil32 (x : Float32) : Int := (Float32.ceil x).toInt32.toInt
@[inline] def oldRound32 (x : Float32) : Int := (Float32.round x).toInt32.toInt

/-- Sum of an `Int`-valued function, accumulated as `Int64`. -/
@[specialize] def sumIntOld {R : Type} (f : R → Int) (n : Nat) (get : Nat → R) : Int64 := Id.run do
  let mut acc : Int64 := 0
  for i in [0:n] do
    acc := acc + (f (get i)).toInt64
  return acc

/-! ## The new projections, from generic code -/

@[specialize] def sumFloorG {R : Type} [ROps R] (n : Nat) (get : Nat → R) : R := Id.run do
  let mut acc : R := 0
  for i in [0:n] do
    acc := acc + ROps.floor (get i)
  return acc

@[specialize] def sumCeilG {R : Type} [ROps R] (n : Nat) (get : Nat → R) : R := Id.run do
  let mut acc : R := 0
  for i in [0:n] do
    acc := acc + ROps.ceil (get i)
  return acc

@[specialize] def sumRoundG {R : Type} [ROps R] (n : Nat) (get : Nat → R) : R := Id.run do
  let mut acc : R := 0
  for i in [0:n] do
    acc := acc + ROps.round (get i)
  return acc

/-- Integer use of the new `floor`: `toI (ROps.floor x)`, accumulated as `Int64`. -/
@[specialize] def sumFloorToIntG {R : Type} [ROps R] (toI : R → Int64) (n : Nat)
    (get : Nat → R) : Int64 := Id.run do
  let mut acc : Int64 := 0
  for i in [0:n] do
    acc := acc + toI (ROps.floor (get i))
  return acc

/-- Informational: the exact integer floor `ROps.floorInt` (off the hot path), accumulated as `Int64`. -/
@[specialize] def sumFloorIntG {R : Type} [ROps R] (n : Nat) (get : Nat → R) : Int64 := Id.run do
  let mut acc : Int64 := 0
  for i in [0:n] do
    acc := acc + (ROps.floorInt (get i)).toInt64
  return acc

/-- Informational: the clamped cell index `ROps.cellIndex x 1000000`. -/
@[specialize] def sumCellIndexG {R : Type} [ROps R] (n : Nat) (get : Nat → R) : UInt64 := Id.run do
  let mut acc : UInt64 := 0
  for i in [0:n] do
    acc := acc + (ROps.cellIndex (get i) 1000000).val.toUInt64
  return acc

/-! ## References and a candidate -/

/-- `Float.floor` called directly, Float accumulator (reference for `sumFloorG`). -/
@[specialize] def sumFloat (f : Float → Float) (n : Nat) (get : Nat → Float) : Float := Id.run do
  let mut acc : Float := 0
  for i in [0:n] do
    acc := acc + f (get i)
  return acc

/-- Benchmark-only candidate (a bit-manipulation `floor` returning a `Float`): for
`1 ≤ |x| < 2⁵²` the integer `q` is computed branch-free on `toBits` and converted by
`Int64.toFloat`; everything else falls back to C `floor`. Not used by the library. -/
@[inline] def floorBitsF (x : Float) : Float :=
  let b := x.toBits
  let E := (b >>> 52) &&& 0x7FF
  if E - 1023 < 52 then
    let M := (b &&& 0xFFFFFFFFFFFFF) ||| 0x10000000000000
    let k := 1075 - E
    let s := b >>> 63
    let frac := M &&& ((1 <<< k) - 1)
    let c := s &&& ((frac ||| (0 - frac)) >>> 63)
    let q := M >>> k
    let mask := 0 - s
    ((q ^^^ mask) - mask - c).toInt64.toFloat
  else Float.floor x

/-- Benchmark-only candidate `ceil`, the same branch-free scheme: for `1 ≤ |x| < 2⁵²` the
carry `c` is `1` for a positive `x` with a nonzero fraction; everything else falls back to C
`ceil`. Not used by the library. -/
@[inline] def ceilBitsF (x : Float) : Float :=
  let b := x.toBits
  let E := (b >>> 52) &&& 0x7FF
  if E - 1023 < 52 then
    let M := (b &&& 0xFFFFFFFFFFFFF) ||| 0x10000000000000
    let k := 1075 - E
    let s := b >>> 63
    let frac := M &&& ((1 <<< k) - 1)
    let c := (s ^^^ (1 : UInt64)) &&& ((frac ||| (0 - frac)) >>> 63)
    let q := M >>> k
    let mask := 0 - s
    ((q ^^^ mask) - mask + c).toInt64.toFloat
  else Float.ceil x

/-- Benchmark-only candidate `round` (halves away from zero, a bit-manipulation
`round` returning a `Float`): for `1/2 ≤ |x| < 2⁵²` the magnitude is `(M + 2^(k-1)) >>> k` with
`k = 1075 - E ∈ [1, 53]`; everything else falls back to C `round`. Not used by the library. -/
@[inline] def roundBitsF (x : Float) : Float :=
  let b := x.toBits
  let E := (b >>> 52) &&& 0x7FF
  if E - 1022 < 53 then
    let M := (b &&& 0xFFFFFFFFFFFFF) ||| 0x10000000000000
    let k := 1075 - E
    let q := (M + (1 <<< (k - 1))) >>> k
    let mask := (0 : UInt64) - (b >>> 63)
    ((q ^^^ mask) - mask).toInt64.toFloat
  else Float.round x

/-- Number of inputs (the data and a few tricky values) on which a candidate and the C function
differ bitwise; the candidate rows are only meaningful when it is `0`. -/
def candMismatches (xs : FloatArray) (cand ref : Float → Float) : Nat := Id.run do
  let tricky : List Float := [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.49999999999999994,
    -0.49999999999999994, 1.0, -1.0, 4503599627370495.5, -4503599627370495.5,
    4503599627370496.0, -4503599627370497.0, 0.3, -0.3, 0.0, -0.0, 1e-310, -1e-310, 1e300,
    -1e300, 1.0 / 0.0, -1.0 / 0.0, 0.0 / 0.0]
  let mut bad := 0
  for x in tricky do
    if (cand x).toBits != (ref x).toBits then bad := bad + 1
  for i in [0:xs.size] do
    let x := xs.get! i
    if (cand x).toBits != (ref x).toBits then bad := bad + 1
  return bad

/-- `Float32.floor` (or a candidate) over the data converted to `Float32`, `Float32` accumulator. -/
@[specialize] def sumFloat32 (f : Float32 → Float32) (n : Nat) (get : Nat → Float32) : Float32 :=
  Id.run do
    let mut acc : Float32 := 0
    for i in [0:n] do
      acc := acc + f (get i)
    return acc

/-- Benchmark-only `Float32` candidate `floor`: for `1 ≤ |x| < 2²³` (exponent field
`E - 127 < 23`) the integer `q` is computed branch-free on `toBits : UInt32` and converted by
`Int32.toFloat32`; everything else falls back to C `floorf`. Not used by the library. -/
@[inline] def floorBitsF32 (x : Float32) : Float32 :=
  let b := x.toBits
  let E := (b >>> 23) &&& 0xFF
  if E - 127 < 23 then
    let M := (b &&& 0x7FFFFF) ||| 0x800000
    let k := 150 - E
    let s := b >>> 31
    let frac := M &&& ((1 <<< k) - 1)
    let c := s &&& ((frac ||| (0 - frac)) >>> 31)
    let q := M >>> k
    let mask := 0 - s
    ((q ^^^ mask) - mask - c).toInt32.toFloat32
  else Float32.floor x

/-- Benchmark-only `Float32` candidate `ceil`: the carry `c` is `1` for a positive `x` with a
nonzero fraction; everything else falls back to C `ceilf`. -/
@[inline] def ceilBitsF32 (x : Float32) : Float32 :=
  let b := x.toBits
  let E := (b >>> 23) &&& 0xFF
  if E - 127 < 23 then
    let M := (b &&& 0x7FFFFF) ||| 0x800000
    let k := 150 - E
    let s := b >>> 31
    let frac := M &&& ((1 <<< k) - 1)
    let c := (s ^^^ (1 : UInt32)) &&& ((frac ||| (0 - frac)) >>> 31)
    let q := M >>> k
    let mask := 0 - s
    ((q ^^^ mask) - mask + c).toInt32.toFloat32
  else Float32.ceil x

/-- Benchmark-only `Float32` candidate `round` (halves away from zero): for `1/2 ≤ |x| < 2²³`
the magnitude is `(M + 2^(k-1)) >>> k` with `k = 150 - E ∈ [1, 24]`; everything else falls back to
C `roundf`. -/
@[inline] def roundBitsF32 (x : Float32) : Float32 :=
  let b := x.toBits
  let E := (b >>> 23) &&& 0xFF
  if E - 126 < 24 then
    let M := (b &&& 0x7FFFFF) ||| 0x800000
    let k := 150 - E
    let q := (M + (1 <<< (k - 1))) >>> k
    let mask := (0 : UInt32) - (b >>> 31)
    ((q ^^^ mask) - mask).toInt32.toFloat32
  else Float32.round x

/-- `candMismatches` for `Float32`: the data converted to `Float32` and tricky values (ties,
`0.49999997`, `±(2²³ - 1/2)`, `2²³`, signed zeros, subnormals, `±1e30`, `±∞`, NaN). -/
def candMismatches32 (xs : FloatArray) (cand ref : Float32 → Float32) : Nat := Id.run do
  let tricky : List Float32 := [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, Float32.ofBits 0x3EFFFFFF,
    Float32.ofBits 0xBEFFFFFF, 1.0, -1.0, 8388607.5, -8388607.5, 8388608.0, -8388609.0, 0.3, -0.3,
    0.0, -0.0, Float32.ofBits 1, Float32.ofBits 0x80000001, 1e30, -1e30, 1.0 / 0.0, -1.0 / 0.0,
    0.0 / 0.0]
  let mut bad := 0
  for x in tricky do
    if (cand x).toBits != (ref x).toBits then bad := bad + 1
  for i in [0:xs.size] do
    let x := (xs.get! i).toFloat32
    if (cand x).toBits != (ref x).toBits then bad := bad + 1
  return bad

/-! ## Timing -/

def median (a : Array Nat) : Nat :=
  let s := a.qsort (· < ·)
  s[s.size / 2]!

def minimum (a : Array Nat) : Nat := a.foldl min (a.getD 0 0)

/-- Time `base` and `new` alternately, run by run (the first run starts with `base` iff
`order = 0`), and print the minimum and the median over the runs in ns/element and the ratio
`new / base` of the medians and of the minima. Each side returns a checksum, printed so that
nothing is dead code. -/
def timePair (name : String) (n runs order : Nat) (base new : Nat → IO Float) : IO Unit := do
  let mut guardBase ← base 0
  let mut guardNew ← new 0
  let mut nsBase : Array Nat := #[]
  let mut nsNew : Array Nat := #[]
  for run in [0:runs] do
    if (run + order) % 2 == 0 then
      let t0 ← IO.monoNanosNow
      guardBase ← base (run + 1)
      let t1 ← IO.monoNanosNow
      guardNew ← new (run + 1)
      let t2 ← IO.monoNanosNow
      nsBase := nsBase.push (t1 - t0)
      nsNew := nsNew.push (t2 - t1)
    else
      let t0 ← IO.monoNanosNow
      guardNew ← new (run + 1)
      let t1 ← IO.monoNanosNow
      guardBase ← base (run + 1)
      let t2 ← IO.monoNanosNow
      nsNew := nsNew.push (t1 - t0)
      nsBase := nsBase.push (t2 - t1)
  let per (ns : Nat) : Float := Float.ofNat ns / Float.ofNat n
  let ratio (a b : Nat) : Float := Float.ofNat a / Float.ofNat b
  IO.println s!"{name} | base min {per (minimum nsBase)} med {per (median nsBase)} | new min {per (minimum nsNew)} med {per (median nsNew)} | new/base min {ratio (minimum nsNew) (minimum nsBase)} med {ratio (median nsNew) (median nsBase)} | guards {guardBase} {guardNew}"

/-- Checksum of an `Int64` sum, perturbed by the run token. -/
def gi (v : Int64) (t : Nat) : Float := v.toInt.toNat.toFloat + t.toFloat * 1e-9
def gf (v : Float) (t : Nat) : Float := v + t.toFloat * 1e-9

/-- Candidate bit-manipulation `floor`/`ceil`/`round` returning a `Float`, each against the
`ROps` projection (the C call), after checking that they agree with C bitwise. -/
def runCand (xs : FloatArray) (runs order : Nat) : IO Unit := do
  let n := xs.size
  let get : Nat → Float := fun i => xs.get! i
  IO.println s!"cand mismatches vs C: floor {candMismatches xs floorBitsF Float.floor} ceil {candMismatches xs ceilBitsF Float.ceil} round {candMismatches xs roundBitsF Float.round}"
  timePair "cand floorBitsF (base: ROps.floor)" n runs order
    (fun t => pure (gf (sumFloorG n get) t))
    (fun t => pure (gf (sumFloat floorBitsF n get) t))
  timePair "cand ceilBitsF  (base: ROps.ceil) " n runs order
    (fun t => pure (gf (sumCeilG n get) t))
    (fun t => pure (gf (sumFloat ceilBitsF n get) t))
  timePair "cand roundBitsF (base: ROps.round)" n runs order
    (fun t => pure (gf (sumRoundG n get) t))
    (fun t => pure (gf (sumFloat roundBitsF n get) t))
  let get32 : Nat → Float32 := fun i => (xs.get! i).toFloat32
  IO.println s!"cand32 mismatches vs C: floor {candMismatches32 xs floorBitsF32 Float32.floor} ceil {candMismatches32 xs ceilBitsF32 Float32.ceil} round {candMismatches32 xs roundBitsF32 Float32.round}"
  timePair "cand floorBitsF32 (base: ROps.floor)" n runs order
    (fun t => pure (gf (sumFloorG n get32).toFloat t))
    (fun t => pure (gf (sumFloat32 floorBitsF32 n get32).toFloat t))
  timePair "cand ceilBitsF32  (base: ROps.ceil) " n runs order
    (fun t => pure (gf (sumCeilG n get32).toFloat t))
    (fun t => pure (gf (sumFloat32 ceilBitsF32 n get32).toFloat t))
  timePair "cand roundBitsF32 (base: ROps.round)" n runs order
    (fun t => pure (gf (sumRoundG n get32).toFloat t))
    (fun t => pure (gf (sumFloat32 roundBitsF32 n get32).toFloat t))

def runDist (label : String) (xs : FloatArray) (runs order : Nat) : IO Unit := do
  let n := xs.size
  IO.println s!"--- {label}: n = {n}, runs = {runs}, order = {order} (ns/element)"
  let get : Nat → Float := fun i => xs.get! i
  let get32 : Nat → Float32 := fun i => (xs.get! i).toFloat32
  -- old body (Int64 accumulator) against the new generic projection (Float accumulator)
  timePair "floor   Float  " n runs order
    (fun t => pure (gi (sumIntOld oldFloor n get) t))
    (fun t => pure (gf (sumFloorG n get) t))
  timePair "ceil    Float  " n runs order
    (fun t => pure (gi (sumIntOld oldCeil n get) t))
    (fun t => pure (gf (sumCeilG n get) t))
  timePair "round   Float  " n runs order
    (fun t => pure (gi (sumIntOld oldRound n get) t))
    (fun t => pure (gf (sumRoundG n get) t))
  timePair "floor   Float32" n runs order
    (fun t => pure (gi (sumIntOld oldFloor32 n get32) t))
    (fun t => pure (gf (sumFloorG n get32).toFloat t))
  timePair "ceil    Float32" n runs order
    (fun t => pure (gi (sumIntOld oldCeil32 n get32) t))
    (fun t => pure (gf (sumCeilG n get32).toFloat t))
  timePair "round   Float32" n runs order
    (fun t => pure (gi (sumIntOld oldRound32 n get32) t))
    (fun t => pure (gf (sumRoundG n get32).toFloat t))
  -- integer use: `(ROps.floor x).toInt64` against the `Int`-returning body, both `Int64`
  timePair "floor→Int64 Float  " n runs order
    (fun t => pure (gi (sumIntOld oldFloor n get) t))
    (fun t => pure (gi (sumFloorToIntG Float.toInt64 n get) t))
  timePair "floor→Int64 Float32" n runs order
    (fun t => pure (gi (sumIntOld oldFloor32 n get32) t))
    (fun t => pure (gi (sumFloorToIntG Float32.toInt64 n get32) t))
  -- reference: `Float.floor` called directly against the generic `ROps.floor`
  timePair "ref Float.floor direct vs ROps.floor" n runs order
    (fun t => pure (gf (sumFloat Float.floor n get) t))
    (fun t => pure (gf (sumFloorG n get) t))
  -- informational: the exact integer floor and the clamped cell index against the `Int`-returning floor
  timePair "info floorInt  (vs old floor)" n runs order
    (fun t => pure (gi (sumIntOld oldFloor n get) t))
    (fun t => pure (gi (sumFloorIntG n get) t))
  timePair "info cellIndex (vs old floor)" n runs order
    (fun t => pure (gi (sumIntOld oldFloor n get) t))
    (fun t => pure (gf (sumCellIndexG n get).toFloat t))
  runCand xs runs order

def run (args : List String) : IO Unit := do
  let n := (args.getD 0 "10000000").toNat!
  let runs := (args.getD 1 "16").toNat!
  let order := (args.getD 2 "0").toNat!
  let rows := args.getD 3 "all"
  IO.println "floor/ceil/round benchmark: old `(Float.floor x).toInt64.toInt` body vs ROps.floor"
  let (xs, ys) := makeData n
  if rows == "cand" then
    -- only the candidate rows (`lake exe floorBenchmark n runs order cand`)
    IO.println s!"--- random signs, |x| < 1e6: n = {n}, runs = {runs}, order = {order} (ns/element)"
    runCand xs runs order
    IO.println s!"--- positive, 1 <= x < 1e6: n = {n}, runs = {runs}, order = {order} (ns/element)"
    runCand ys runs order
  else
    runDist "random signs, |x| < 1e6" xs runs order
    runDist "positive, 1 <= x < 1e6" ys runs order

end Benchmarks.FloorBenchmark

def main (args : List String) : IO Unit :=
  Benchmarks.FloorBenchmark.run args
