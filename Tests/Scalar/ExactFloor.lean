/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Scalar.Float64
public import NumLean.Scalar.Float32
public meta import NumLean.Scalar.Float64
public meta import NumLean.Scalar.Float32

/-!
# Tests of `NumLean.Scalar.Internal.Float{64,32}.Floor`

Three kinds of test:

* the logical bodies of `exactFloor`/`exactCeil`/`exactRound` are checked in the kernel against the
  bits of C `floor`/`ceil`/`round` (`table64`, `table32`, generated with libm): signed zeros, ties,
  `0.49999999999999994`, large values, `±∞` and `NaN`;
* the compiled code gives the same bits (`#guard`), and the model bodies agree with C on a sample
  of bit patterns at run time;
* `floorInt` does not saturate and agrees with `(Float.floor x).toInt64.toInt` for `|x| < 2⁶³`; its compiled code
  (C `floor` and a conversion below `2⁶³`) agrees with its model `floorIntModel` on the edges and on random bits;
  `cellIndex` on the edge cases.
-/

@[expose] public section

namespace NumLean.Tests.ExactFloor

open NumLean

/-! ### Expected results

Each row is `(x, floor x, ceil x, round x)` as bit patterns, computed with C. -/

def table64 : List (UInt64 × UInt64 × UInt64 × UInt64) := [
  -- +0
  (0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000),
  -- -0
  (0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000),
  -- 0.3
  (0x3FD3333333333333, 0x0000000000000000, 0x3FF0000000000000, 0x0000000000000000),
  -- -0.3
  (0xBFD3333333333333, 0xBFF0000000000000, 0x8000000000000000, 0x8000000000000000),
  -- 0.5
  (0x3FE0000000000000, 0x0000000000000000, 0x3FF0000000000000, 0x3FF0000000000000),
  -- -0.5
  (0xBFE0000000000000, 0xBFF0000000000000, 0x8000000000000000, 0xBFF0000000000000),
  -- 1.5
  (0x3FF8000000000000, 0x3FF0000000000000, 0x4000000000000000, 0x4000000000000000),
  -- -1.5
  (0xBFF8000000000000, 0xC000000000000000, 0xBFF0000000000000, 0xC000000000000000),
  -- 2.5
  (0x4004000000000000, 0x4000000000000000, 0x4008000000000000, 0x4008000000000000),
  -- -2.5
  (0xC004000000000000, 0xC008000000000000, 0xC000000000000000, 0xC008000000000000),
  -- 0.49999999999999994
  (0x3FDFFFFFFFFFFFFF, 0x0000000000000000, 0x3FF0000000000000, 0x0000000000000000),
  -- -0.49999999999999994
  (0xBFDFFFFFFFFFFFFF, 0xBFF0000000000000, 0x8000000000000000, 0x8000000000000000),
  -- 2^52-0.5
  (0x432FFFFFFFFFFFFF, 0x432FFFFFFFFFFFFE, 0x4330000000000000, 0x4330000000000000),
  -- -(2^52-0.5)
  (0xC32FFFFFFFFFFFFF, 0xC330000000000000, 0xC32FFFFFFFFFFFFE, 0xC330000000000000),
  -- 2^52+1
  (0x4330000000000001, 0x4330000000000001, 0x4330000000000001, 0x4330000000000001),
  -- 2^53+2
  (0x4340000000000001, 0x4340000000000001, 0x4340000000000001, 0x4340000000000001),
  -- 1e18
  (0x43ABC16D674EC800, 0x43ABC16D674EC800, 0x43ABC16D674EC800, 0x43ABC16D674EC800),
  -- -1e18
  (0xC3ABC16D674EC800, 0xC3ABC16D674EC800, 0xC3ABC16D674EC800, 0xC3ABC16D674EC800),
  -- 1e300
  (0x7E37E43C8800759C, 0x7E37E43C8800759C, 0x7E37E43C8800759C, 0x7E37E43C8800759C),
  -- 5e-324
  (0x0000000000000001, 0x0000000000000000, 0x3FF0000000000000, 0x0000000000000000),
  -- -5e-324
  (0x8000000000000001, 0xBFF0000000000000, 0x8000000000000000, 0x8000000000000000),
  -- 2.75
  (0x4006000000000000, 0x4000000000000000, 0x4008000000000000, 0x4008000000000000),
  -- -2.75
  (0xC006000000000000, 0xC008000000000000, 0xC000000000000000, 0xC008000000000000),
  -- inf
  (0x7FF0000000000000, 0x7FF0000000000000, 0x7FF0000000000000, 0x7FF0000000000000),
  -- -inf
  (0xFFF0000000000000, 0xFFF0000000000000, 0xFFF0000000000000, 0xFFF0000000000000),
  -- nan
  (0x7FF8000000000000, 0x7FF8000000000000, 0x7FF8000000000000, 0x7FF8000000000000)]

def table32 : List (UInt32 × UInt32 × UInt32 × UInt32) := [
  -- +0
  (0x00000000, 0x00000000, 0x00000000, 0x00000000),
  -- -0
  (0x80000000, 0x80000000, 0x80000000, 0x80000000),
  -- 0.3
  (0x3E99999A, 0x00000000, 0x3F800000, 0x00000000),
  -- -0.3
  (0xBE99999A, 0xBF800000, 0x80000000, 0x80000000),
  -- 0.5
  (0x3F000000, 0x00000000, 0x3F800000, 0x3F800000),
  -- -0.5
  (0xBF000000, 0xBF800000, 0x80000000, 0xBF800000),
  -- 1.5
  (0x3FC00000, 0x3F800000, 0x40000000, 0x40000000),
  -- -1.5
  (0xBFC00000, 0xC0000000, 0xBF800000, 0xC0000000),
  -- 2.5
  (0x40200000, 0x40000000, 0x40400000, 0x40400000),
  -- -2.5
  (0xC0200000, 0xC0400000, 0xC0000000, 0xC0400000),
  -- 0.49999997
  (0x3EFFFFFF, 0x00000000, 0x3F800000, 0x00000000),
  -- -0.49999997
  (0xBEFFFFFF, 0xBF800000, 0x80000000, 0x80000000),
  -- 2^23-0.5
  (0x4AFFFFFF, 0x4AFFFFFE, 0x4B000000, 0x4B000000),
  -- -(2^23-0.5)
  (0xCAFFFFFF, 0xCB000000, 0xCAFFFFFE, 0xCB000000),
  -- 2^23+1
  (0x4B000001, 0x4B000001, 0x4B000001, 0x4B000001),
  -- 2^24+2
  (0x4B800001, 0x4B800001, 0x4B800001, 0x4B800001),
  -- 1e18
  (0x5D5E0B6B, 0x5D5E0B6B, 0x5D5E0B6B, 0x5D5E0B6B),
  -- -1e18
  (0xDD5E0B6B, 0xDD5E0B6B, 0xDD5E0B6B, 0xDD5E0B6B),
  -- 1e38
  (0x7E967699, 0x7E967699, 0x7E967699, 0x7E967699),
  -- 1e-45
  (0x00000001, 0x00000000, 0x3F800000, 0x00000000),
  -- -1e-45
  (0x80000001, 0xBF800000, 0x80000000, 0x80000000),
  -- 2.75
  (0x40300000, 0x40000000, 0x40400000, 0x40400000),
  -- -2.75
  (0xC0300000, 0xC0400000, 0xC0000000, 0xC0400000),
  -- inf
  (0x7F800000, 0x7F800000, 0x7F800000, 0x7F800000),
  -- -inf
  (0xFF800000, 0xFF800000, 0xFF800000, 0xFF800000),
  -- nan
  (0x7FC00000, 0x7FC00000, 0x7FC00000, 0x7FC00000)]


/-- One row of `table64` holds for `exactFloor`/`exactCeil`/`exactRound`. -/
def row64 (r : UInt64 × UInt64 × UInt64 × UInt64) : Bool :=
  let x := Float.ofBits r.1
  (Float64.exactFloor x).toBits == r.2.1 && (Float64.exactCeil x).toBits == r.2.2.1 &&
    (Float64.exactRound x).toBits == r.2.2.2

/-- One row of `table32` holds for `exactFloor`/`exactCeil`/`exactRound`. -/
def row32 (r : UInt32 × UInt32 × UInt32 × UInt32) : Bool :=
  let x := Float32.ofBits r.1
  (Float32.exactFloor x).toBits == r.2.1 && (Float32.exactCeil x).toBits == r.2.2.1 &&
    (Float32.exactRound x).toBits == r.2.2.2

/-! ### Kernel-checked values of the logical bodies -/

theorem table64_ok : table64.all row64 = true := by decide +kernel

theorem table32_ok : table32.all row32 = true := by decide +kernel

example : (Float64.exactFloor (Float.ofBits 0x8000000000000000)).toBits = 0x8000000000000000 := by
  decide +kernel

example : (Float64.exactCeil (Float.ofBits 0xBFD3333333333333)).toBits = 0x8000000000000000 := by
  decide +kernel

example : (Float64.exactRound (Float.ofBits 0x3FDFFFFFFFFFFFFF)).toBits = 0 := by decide +kernel

example : Float64.floorInt (Float.ofBits 0xC006000000000000) = -3 := by decide +kernel

example : Float64.floorInt (Float.ofBits 0x4415AF1D78B58C40) = 10 ^ 20 := by decide +kernel

example : Float32.floorInt (Float32.ofBits 0x4F32D05E) = 3000000000 := by decide +kernel

/-! ### The compiled path -/

#guard table64.all row64

#guard table32.all row32

/-- The model bodies, spelled out: `exactFloor` & co. are compiled to C, these are not. -/
def modelFloor64 (x : Float) : Float :=
  Float.ofModel (Float.Model.pack (.floorToIntegral .binary64 x.toModel.unpack))
def modelCeil64 (x : Float) : Float :=
  Float.ofModel (Float.Model.pack (.ceilToIntegral .binary64 x.toModel.unpack))
def modelRound64 (x : Float) : Float :=
  Float.ofModel (Float.Model.pack (.roundToIntegral .binary64 x.toModel.unpack))
def modelFloor32 (x : Float32) : Float32 :=
  Float32.ofModel (Float32.Model.pack (.floorToIntegral .binary32 x.toModel.unpack))
def modelCeil32 (x : Float32) : Float32 :=
  Float32.ofModel (Float32.Model.pack (.ceilToIntegral .binary32 x.toModel.unpack))
def modelRound32 (x : Float32) : Float32 :=
  Float32.ofModel (Float32.Model.pack (.roundToIntegral .binary32 x.toModel.unpack))

/-- Equal bits, or both `NaN` (the model does not keep payloads). -/
def sameF64 (a b : Float) : Bool := a.toBits == b.toBits || (a.isNaN && b.isNaN)
def sameF32 (a b : Float32) : Bool := a.toBits == b.toBits || (a.isNaN && b.isNaN)

/-- A pseudo-random bit pattern (a mixed LCG). -/
def sample (i : Nat) : UInt64 :=
  let s := (i.toUInt64 + 1) * 6364136223846793005 + 1442695040888963407
  let s := (s ^^^ (s >>> 29)) * 0xBF58476D1CE4E5B9
  s ^^^ (s >>> 32)

/-- The model bodies equal the C functions on many bit patterns; half of the samples have their
exponent moved to `1019 … 1082`, where the fraction part matters. -/
def modelAgrees64 (n : Nat) : Bool := Id.run do
  for i in [0:n] do
    let b := sample i
    let hi : UInt64 := (b >>> (52 : UInt64)) % (64 : UInt64)
    let ex : UInt64 := (1019 : UInt64) + hi
    let e : UInt64 := ex <<< 52
    let b' : UInt64 := (b &&& 0x800FFFFFFFFFFFFF) ||| e
    for y in [Float.ofBits b, Float.ofBits b'] do
      unless sameF64 (modelFloor64 y) (Float.floor y) && sameF64 (modelCeil64 y) (Float.ceil y) &&
          sameF64 (modelRound64 y) (Float.round y) do
        return false
  return true

/-- As `modelAgrees64`, with exponents moved to `123 … 154`. -/
def modelAgrees32 (n : Nat) : Bool := Id.run do
  for i in [0:n] do
    let b := (sample i >>> 11).toUInt32
    let hi : UInt32 := (b >>> (23 : UInt32)) % (32 : UInt32)
    let ex : UInt32 := (123 : UInt32) + hi
    let e : UInt32 := ex <<< 23
    let b' : UInt32 := (b &&& 0x807FFFFF) ||| e
    for y in [Float32.ofBits b, Float32.ofBits b'] do
      unless sameF32 (modelFloor32 y) (Float32.floor y) && sameF32 (modelCeil32 y) (Float32.ceil y) &&
          sameF32 (modelRound32 y) (Float32.round y) do
        return false
  return true

#guard modelAgrees64 20000

#guard modelAgrees32 20000

/-! ### `floorInt` -/

/-- `Float64.floorInt` agrees with the `toInt64` route below `2⁶³`. -/
def floorIntAgrees64 (x : Float) : Bool :=
  Float64.floorInt x == (Float.floor x).toInt64.toInt

def floorIntAgrees32 (x : Float32) : Bool :=
  Float32.floorInt x == (Float32.floor x).toInt64.toInt

#guard [0.0, -0.0, 0.3, -0.3, 0.5, -0.5, 1.5, -1.5, 2.75, -2.75, 1e15, -1e15, 123456.789,
  -123456.789, 4503599627370495.5, -4503599627370495.5, 1e18, -1e18, 9.2e18, -9.2e18].all
    floorIntAgrees64

#guard [0.0, -0.0, 0.3, -0.3, 0.5, -0.5, 1.5, -1.5, 2.75, -2.75, 1e7, -1e7, 123456.789,
  -123456.789, 8388607.5, -8388607.5, 1e9, -1e9, 3e9, -3e9, 1e18, -1e18, 9e18, -9e18].all
    floorIntAgrees32

def nan64 : Float := Float.ofBits 0x7FF8000000000000
def inf64 : Float := Float.ofBits 0x7FF0000000000000
def nan32 : Float32 := Float32.ofBits 0x7FC00000
def inf32 : Float32 := Float32.ofBits 0x7F800000

#guard Float64.floorInt 1e20 == 10 ^ 20
#guard Float64.floorInt (-1e20) == -(10 ^ 20)
#guard Float32.floorInt 3e9 == 3000000000
#guard Float32.floorInt (-3e9) == -3000000000
#guard Float64.floorInt nan64 == 0 && Float64.floorInt inf64 == 0 && Float64.floorInt (-inf64) == 0
#guard Float32.floorInt nan32 == 0 && Float32.floorInt inf32 == 0 && Float32.floorInt (-inf32) == 0

/-! ### The compiled code of `floorInt` against its model

`floorInt` runs C `floor` and a conversion for `|x| < 2⁶³` (`implemented_by`); `floorIntModel` is its logical body,
compiled. They agree on the boundaries of the fast path (`2⁶³` and the floats next to it, `-2⁶³`, the last fractions,
subnormals, `±∞`, NaN) and on random bit patterns, half of them with the exponent moved to where the fast path ends. -/

def edges64 : List Float := [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 4503599627370495.5, -4503599627370495.5,
  9007199254740992.0, -9007199254740994.0, Float.ofBits 0x43DFFFFFFFFFFFFF, Float.ofBits 0xC3DFFFFFFFFFFFFF,
  Float.ofBits 0x43E0000000000000, Float.ofBits 0xC3E0000000000000, Float.ofBits 0x43E0000000000001,
  Float.ofBits 0xC3E0000000000001, 1e19, -1e19, 1e300, -1e300, Float.ofBits 1, Float.ofBits 0x8000000000000001,
  1e-310, -1e-310, nan64, inf64, -inf64]

def edges32 : List Float32 := [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 8388607.5, -8388607.5, Float32.ofBits 0x5EFFFFFF,
  Float32.ofBits 0xDEFFFFFF, Float32.ofBits 0x5F000000, Float32.ofBits 0xDF000000, Float32.ofBits 0x5F000001,
  Float32.ofBits 0xDF000001, 1e30, -1e30, Float32.ofBits 1, Float32.ofBits 0x80000001, nan32, inf32, -inf32]

#guard edges64.all fun x => Float64.floorInt x == Float64.floorIntModel x
#guard edges32.all fun x => Float32.floorInt x == Float32.floorIntModel x

/-- `floorInt` and `floorIntModel` on `2 n` bit patterns, half with exponents `1019 … 1090` (`2⁻⁴` to `2⁶⁷`, so on both sides of
`2⁶³`). -/
def floorIntNativeAgrees64 (n : Nat) : Bool := Id.run do
  for i in [0:n] do
    let b := sample i
    let ex : UInt64 := (1019 : UInt64) + (b >>> (52 : UInt64)) % (72 : UInt64)
    let b' : UInt64 := (b &&& (0x800FFFFFFFFFFFFF : UInt64)) ||| (ex <<< (52 : UInt64))
    for y in [Float.ofBits b, Float.ofBits b'] do
      unless Float64.floorInt y == Float64.floorIntModel y do return false
  return true

/-- As `floorIntNativeAgrees64` at `Float32`, exponents `123 … 194` (the same span). -/
def floorIntNativeAgrees32 (n : Nat) : Bool := Id.run do
  for i in [0:n] do
    let b := (sample i).toUInt32
    let ex : UInt32 := (123 : UInt32) + (b >>> (23 : UInt32)) % (72 : UInt32)
    let b' : UInt32 := (b &&& (0x807FFFFF : UInt32)) ||| (ex <<< (23 : UInt32))
    for y in [Float32.ofBits b, Float32.ofBits b'] do
      unless Float32.floorInt y == Float32.floorIntModel y do return false
  return true

#guard floorIntNativeAgrees64 20000
#guard floorIntNativeAgrees32 20000

/-! ### `cellIndex` -/

/-- `ROps.cellIndex x n` at `Float64` for several `n`, as values. -/
def cells64 (x : Float64) : List Nat :=
  [0, 1, 3, 10, 1000000, 2 ^ 70].map fun n => (ROps.cellIndex x n).val

def cells32 (x : Float32) : List Nat :=
  [0, 1, 3, 10, 1000000, 2 ^ 70].map fun n => (ROps.cellIndex x n).val

#guard cells64 nan64 == [0, 0, 0, 0, 0, 0]
#guard cells64 (-inf64) == [0, 0, 0, 0, 0, 0]
#guard cells64 inf64 == [0, 1, 3, 10, 1000000, 2 ^ 70]
#guard cells64 (-5.5) == [0, 0, 0, 0, 0, 0]
#guard cells64 (-0.0) == [0, 0, 0, 0, 0, 0]
#guard cells64 0.99 == [0, 0, 0, 0, 0, 0]
#guard cells64 1.0 == [0, 1, 1, 1, 1, 1]
#guard cells64 2.75 == [0, 1, 2, 2, 2, 2]
#guard cells64 7.0 == [0, 1, 3, 7, 7, 7]
#guard cells64 1e9 == [0, 1, 3, 10, 1000000, 1000000000]
#guard cells64 1e18 == [0, 1, 3, 10, 1000000, 1000000000000000000]
#guard cells64 1e20 == [0, 1, 3, 10, 1000000, 10 ^ 20]
#guard cells64 1e300 == [0, 1, 3, 10, 1000000, 2 ^ 70]
-- just below and at `2⁶³`
#guard cells64 (Float.ofBits 0x43DFFFFFFFFFFFFF) == [0, 1, 3, 10, 1000000, 2 ^ 63 - 1024]
#guard cells64 (Float.ofBits 0x43E0000000000000) == [0, 1, 3, 10, 1000000, 2 ^ 63]

#guard cells32 nan32 == [0, 0, 0, 0, 0, 0]
#guard cells32 (-inf32) == [0, 0, 0, 0, 0, 0]
#guard cells32 inf32 == [0, 1, 3, 10, 1000000, 2 ^ 70]
#guard cells32 (-5.5) == [0, 0, 0, 0, 0, 0]
#guard cells32 (-0.0) == [0, 0, 0, 0, 0, 0]
#guard cells32 0.99 == [0, 0, 0, 0, 0, 0]
#guard cells32 1.0 == [0, 1, 1, 1, 1, 1]
#guard cells32 2.75 == [0, 1, 2, 2, 2, 2]
#guard cells32 7.0 == [0, 1, 3, 7, 7, 7]
#guard cells32 3e9 == [0, 1, 3, 10, 1000000, 3000000000]
#guard cells32 1e18 == [0, 1, 3, 10, 1000000, 999999984306749440]
#guard cells32 1e20 == [0, 1, 3, 10, 1000000, 100000002004087734272]
#guard cells32 1e38 == [0, 1, 3, 10, 1000000, 2 ^ 70]

end NumLean.Tests.ExactFloor
