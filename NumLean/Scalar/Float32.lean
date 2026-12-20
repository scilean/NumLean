/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Init.Data.Float.Float32
public import Init.Data.Float.Model.Float32
public import NumLean.Scalar.Internal.FastLiterals
public import NumLean.Scalar.Internal.ElementaryCalls
public import NumLean.Scalar.Internal.FloatModel
public import NumLean.Scalar.Internal.HexLiteral
public import NumLean.Algebra.Normed
public import NumLean.Algebra.Module
public import NumLean.Scalar.RCOps
public import NumLean.Scalar.ROps

/-!
# `Float32`

The type is core's `Float32`, the helpers `unpack`, `pack`, `signBit`, `copySign`, `toCHexLiteral`, the exact
rounding functions `exactFloor`, `exactCeil`, `exactRound`, `floorInt`, and the instances: casts,
powers, scalar multiplications, `FieldOps`, `RCOps`, `ROps`, `Axpy`.

Elsewhere:
* `HasDefaultFlatRepr Float32 (Buffer Float32)`: `Scalar/Float32/Storage.lean`;
* `RealModelOps Float32 (Buffer Float32)`: `Kernel/Host/Model.lean`; its tensor algebra `TensorRingOps (Buffer Float32) Float32` is
  the dispatch between the generic loops and the compiled kernels, `Kernel/Host/Auto.lean`;
* `LawfulRoundingROps Float32` and the headline values `u`, `η`: `Rounding/ScalarInstances.lean`;
* `IEEEBinary Float32`: `Rounding/Internal/Float32.lean`;
* the fast literal instances (here) and their run-time code: `Internal/FastLiterals.lean`.
-/

@[expose] public section

/-! ## Fast literals

Float literals and `Nat` literals of `Float32` use the fast path of `Internal/FastLiterals.lean` (core's exact
C fast path, bit-identical to core's code). High priority, equal to core's instances at instance
transparency. -/

namespace NumLean

/-- `Float32` literals through the C fast path (`FastLiterals.float32OfScientificFast`). -/
instance (priority := high) instOfScientificFloat32Fast : OfScientific Float32 := ⟨FastLiterals.float32OfScientificFast⟩

/-- `Float32` `Nat` literals through the C fast path (`FastLiterals.float32OfNatFast`). -/
instance (priority := high) instOfNatFloat32Fast (n : Nat) : OfNat Float32 n := ⟨FastLiterals.float32OfNatFast n⟩

/-- `x ^ y` at `Float32` through the call of the C library that the C compiler does not rewrite
(`ElementaryCalls.pow32`): the instance of core holds the compiled code of core, which `@[csimp]` does not reach. -/
instance (priority := high) instHomogeneousPowFloat32Call : HomogeneousPow Float32 := ⟨ElementaryCalls.pow32⟩

end NumLean

/-! The `NumLean.Float32` helpers (`unpack`, `pack`, `signBit`, `copySign`, `toCHexLiteral`) on core's `Float32`. -/

namespace NumLean.Float32

/-- The unpacked form of a `Float32` in core's model: the `unpack` of the `IEEEBinary Float32`
instance and the argument unpacking of `IEEEBinary.ofUnpacked₁`. -/
@[inline] def unpack (x : _root_.Float32) : Float.Model.UnpackedFloat := x.toModel.unpack

/-- Pack an unpacked float into a `Float32`; the `pack` of `IEEEBinary.ofUnpacked₁`. -/
@[inline] def pack (f : Float.Model.UnpackedFloat) : _root_.Float32 :=
  _root_.Float32.ofModel (_root_.Float32.Model.pack f)

/-- The sign bit of `x` is set (negative numbers, `-0`, negative NaNs). -/
@[inline] def signBit (x : _root_.Float32) : Bool := x.toBits >>> 31 == 1

/-- `|t|` with the sign of `s` (C `copysign`). -/
@[inline] def copySign (t s : _root_.Float32) : _root_.Float32 :=
  if signBit s then -t.abs else t.abs

/-- `x` as a C99 hexadecimal floating constant (exact, `float`, suffix `f`), the spelling of a literal in generated
C and OpenCL code. -/
def toCHexLiteral (x : _root_.Float32) : String :=
  HexLiteral.ofBits 8 23 "f" x.toBits.toNat

end NumLean.Float32

/-! ## Exact `floor`/`ceil`/`round` on `Float32`

`exactFloor`/`exactCeil`/`exactRound` on `Float32` are the model functions of
`NumLean/Scalar/Internal/FloatModel.lean` in `Format.binary32` (their exactness is proved in
`NumLean/Rounding/Internal/IEEE/Model/Floor.lean`), each a one-line use of `IEEEBinary.ofUnpacked₁`
(same file) with `Float32.unpack`/`pack` (`Float32/Basic.lean`). The compiled code is C `floorf`/`ceilf`/`roundf`; as for `Float64`, a
bit-manipulation path on `toBits : UInt32` that could be proved equal to the body is slower
(`Benchmarks/FloorBenchmark.lean`), so the C call stays. `Tests/Scalar/ExactFloor.lean` pins the logical
bodies to the C bits in the kernel and compares the compiled path and the model at run time. -/

namespace NumLean.Float32

/-- `⌊x⌋` as a `Float32`, exactly (IEEE `floor`): the model function `floorToIntegral`.

Trusted run-time code: the compiled code is C `floorf`, which is exact, so it agrees with the body
bit for bit, signed zeros included (`floor 0.3 = +0`, `floor (-0) = -0`). NaN payloads are
identified by core's model. -/
@[implemented_by _root_.Float32.floor]
def exactFloor (x : _root_.Float32) : _root_.Float32 :=
  IEEEBinary.ofUnpacked₁ unpack pack (Float.Model.UnpackedFloat.floorToIntegral .binary32) x

/-- `⌈x⌉` as a `Float32`, exactly (IEEE `ceil`): the model function `ceilToIntegral`.

Trusted run-time code: the compiled code is C `ceilf`, exact, equal to the body bit for bit
(`ceil (-0.3) = -0`). NaN payloads are identified by core's model. -/
@[implemented_by _root_.Float32.ceil]
def exactCeil (x : _root_.Float32) : _root_.Float32 :=
  IEEEBinary.ofUnpacked₁ unpack pack (Float.Model.UnpackedFloat.ceilToIntegral .binary32) x

/-- The nearest integer to `x` as a `Float32`, ties away from zero (IEEE
`roundToIntegralTiesToAway`): the model function `roundToIntegral`.

Trusted run-time code: the compiled code is C `roundf`, exact, equal to the body bit for bit
(`round (-0.3) = -0`). NaN payloads are identified by core's model. -/
@[implemented_by _root_.Float32.round]
def exactRound (x : _root_.Float32) : _root_.Float32 :=
  IEEEBinary.ofUnpacked₁ unpack pack (Float.Model.UnpackedFloat.roundToIntegral .binary32) x

/-- `2⁶³` as a bit pattern, so that no software literal conversion runs at run time. -/
def two63 : _root_.Float32 := _root_.Float32.ofBits 0x5F000000

/-- The logical body of `floorInt`: the model's exact floor. It is what `floorInt` computes beyond the fast path of
its compiled code. -/
def floorIntModel (x : _root_.Float32) : Int :=
  IEEEBinary.ofUnpacked₁ unpack id Float.Model.UnpackedFloat.floorInt x

/-- The compiled code of `floorInt`: for `|x| < 2⁶³` the C `floor` and one conversion to a 64-bit integer, both exact;
otherwise (`|x| ≥ 2⁶³`, `±∞`, NaN) the model. -/
@[inline] private def floorIntNative (x : _root_.Float32) : Int :=
  if _root_.Float32.abs x < two63 then (_root_.Float32.toInt64 (_root_.Float32.floor x)).toInt else floorIntModel x

/-- The exact integer `⌊x⌋`, with no saturation; `0` for `NaN` and `±∞`.

Trusted run-time code: the compiled code is `floorIntNative`, which for `|x| < 2⁶³` is C `floor` (exact) and the
conversion of an integral value of magnitude at most `2⁶³` to a 64-bit integer (exact: `-2⁶³` and every integral float
above it and below `2⁶³` is an `int64_t`), so it is the model's `⌊x⌋`; the other inputs run the model
(`floorIntModel`, the same body). `Tests/Scalar/ExactFloor.lean` compares the two on the boundaries and on random
values. -/
@[implemented_by floorIntNative]
def floorInt (x : _root_.Float32) : Int :=
  IEEEBinary.ofUnpacked₁ unpack id Float.Model.UnpackedFloat.floorInt x

end NumLean.Float32

/-! The casts, powers, scalar multiplications and the `RCOps`/`ROps` binding table of `Float32`. -/

namespace NumLean

instance : Inv Float32 where
  inv x := 1 / x

instance : NatCast Float32 where
  natCast n := n.toFloat32

/-- Core's `Int.toFloat32` is correctly rounded for every `Int` (no wrap through `Int32`). -/
instance : IntCast Float32 where
  intCast n := n.toFloat32

/-- Correctly rounded `ℚ → Float32` (round to nearest, ties to even); see `UnpackedFloat.ofRat`.
Rounds once, directly to `binary32` (no double rounding through `Float64`). -/
def Float32.ofRat (q : ℚ) : Float32 :=
  Float32.ofModel (Float32.Model.pack (Float.Model.UnpackedFloat.ofRat Float.Model.Format.binary32 q))

instance : NNRatCast Float32 where
  nnratCast q := Float32.ofRat q.1

instance : RatCast Float32 where
  ratCast := Float32.ofRat

/-- `x ^ n`: products for `n ≤ 3` and the C library's `pow` above. `x ^ 2` is `x * x`, the correctly rounded
square (one rounding); `x ^ 3` is `x * x * x` (two roundings); `x ^ 0 = 1` (also at NaN, as `pow`). Inlined: at a
literal `n` the compiled code is the products alone, so write `x ^ 2`, not `x * x`. -/
@[inline] def Float32.powNat (x : Float32) (n : Nat) : Float32 :=
  match n with
  | 0 => 1
  | 1 => x
  | 2 => x * x
  | 3 => x * x * x
  | n => Float32.pow x n.toFloat32

/-- `x ^ k`: `Float32.powNat` for `k ≥ 0`, the C library's `pow` for `k < 0`. -/
@[inline] def Float32.powInt (x : Float32) (k : Int) : Float32 :=
  match k with
  | .ofNat n => Float32.powNat x n
  | .negSucc _ => Float32.pow x k.toFloat32

instance : NatPow Float32 where
  pow := Float32.powNat

instance : Pow Float32 Int where
  pow := Float32.powInt

instance : SMul Nat Float32 where
  smul n x := n.toFloat32 * x

instance : SMul Int Float32 where
  smul n x := n.toFloat32 * x

instance : SMul Float32 Float32 where
  smul x y := x * y

instance : AddGroupOps Float32 where
  nsmul n x := n • x
  zsmul n x := n • x

instance : GroupOps Float32 where
  npow n x := x ^ n
  zpow n x := x ^ n

instance : FieldOps Float32 where
  nnqsmul q x := (q : Float32) * x
  qsmul q x := (q : Float32) * x
  -- the type's own (fast) literals, not the `NNRatCast` default
  ofScientific := OfScientific.ofScientific

instance : Star Float32 where
  star x := x

instance : RNorm Float32 Float32 where
  rnormSq x := x ^ 2
  rnorm := Float32.abs

instance : RCOps Float32 Float32 where
  le x y := x ≤ y
  lt x y := x < y
  decLe := inferInstance
  decLt := inferInstance
  smul x y := x * y
  algebraMap x := x
  make re _ := re
  re x := x
  im _ := 0
  I := 0
  cexp := Float32.exp
  csin := Float32.sin
  ccos := Float32.cos
  cpow := Float32.pow
  -- the complex functions act on reals: the real functions (NaN where the real one is; the `ℝ`
  -- model gives Mathlib's values, the real part of the complex function, there)
  clog := Float32.log
  csqrt := Float32.sqrt
  ctan := Float32.tan
  csinh := Float32.sinh
  ccosh := Float32.cosh
  ctanh := Float32.tanh
  cabs := Float32.abs
  -- `Complex.arg` of a real: `π` on negatives, `0` otherwise (NaN propagates)
  carg x := if x < 0 then 3.1415927 else if x.isNaN then x else 0

instance : ROps Float32 where
  exp := Float32.exp
  sin := Float32.sin
  cos := Float32.cos
  pow := Float32.pow
  log := Float32.log
  sqrt := Float32.sqrt
  fma := Float32.fma
  floor := NumLean.Float32.exactFloor
  ceil := NumLean.Float32.exactCeil
  round := NumLean.Float32.exactRound
  floorInt := NumLean.Float32.floorInt
  cellIndex := IEEEBinary.cellIndex _root_.Float32.toUInt64 _root_.Float32.isFinite NumLean.Float32.floorInt NumLean.Float32.two63
  -- `2⁻¹⁴⁹`
  minSubnormal := Float32.ofBits 1
  acos := Float32.acos
  asin := Float32.asin
  atan := Float32.atan
  atan2 := Float32.atan2
  -- correctly rounded binary32 value of π, bits `0x40490FDB`
  pi := 3.1415927
  tan := Float32.tan
  sinh := Float32.sinh
  cosh := Float32.cosh
  tanh := Float32.tanh
  asinh := Float32.asinh
  acosh := Float32.acosh
  atanh := Float32.atanh
  exp2 := Float32.exp2
  log2 := Float32.log2
  log10 := Float32.log10
  cbrt := Float32.cbrt
  abs := Float32.abs
  -- NaN-propagating (IEEE 754-2019 `maximum`/`minimum`); core's `Max Float32` is `maxOfLe`, which
  -- returns the first operand whenever the comparison fails, so `max NaN 1 = NaN` but `max 1 NaN = 1`
  max x y := if y.isNaN then y else if x < y then y else x
  min x y := if y.isNaN then y else if y < x then y else x
  isNaN := Float32.isNaN
  isFinite := Float32.isFinite
  isInf := Float32.isInf
  machinePrec := 1.1920929e-7

instance : Axpy Float32 Float32 := Axpy.ofSMulAdd Float32 Float32

end NumLean
