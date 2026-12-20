/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Init.Data.Float
public import Init.Data.Float.Model.Float
public import NumLean.Scalar.Internal.FastLiterals
public import NumLean.Scalar.Internal.ElementaryCalls
public import Init.Data.Float.Float
public import Init.Data.Float.Model.Unpacked.Round
public import NumLean.Scalar.Internal.FloatModel
public import NumLean.Scalar.Internal.HexLiteral
public import NumLean.Algebra.Normed
public import NumLean.Algebra.Module
public import NumLean.Scalar.RCOps
public import NumLean.Scalar.ROps

/-!
# `Float64`

The type `abbrev Float64 := Float`, the helpers `unpack`, `pack`, `signBit`, `copySign`, `toCHexLiteral`, the exact
rounding functions `exactFloor`, `exactCeil`, `exactRound`, `floorInt`, and the instances: casts,
powers, scalar multiplications, `FieldOps`, `RCOps`, `ROps`, `Axpy`.

Elsewhere:
* `HasDefaultFlatRepr Float64 (Buffer Float64)`: `Scalar/Float64/Storage.lean`;
* `RealModelOps Float64 (Buffer Float64)`: `Kernel/Host/Model.lean`; its tensor algebra `TensorRingOps (Buffer Float64) Float64` is
  the dispatch between the generic loops and the compiled kernels, `Kernel/Host/Auto.lean`;
* `LawfulRoundingROps Float64` and the headline values `u`, `η`: `Rounding/ScalarInstances.lean`;
* `IEEEBinary Float64`: `Rounding/Internal/Float64.lean`;
* the fast literal instances (here) and their run-time code: `Internal/FastLiterals.lean`.
-/

@[expose] public section

/-! ## Fast literals

Float literals and `Nat` literals of `Float` use the fast path of `Internal/FastLiterals.lean` (core's exact
C fast path, bit-identical to core's code). High priority, equal to core's instances at instance
transparency. -/

namespace NumLean

/-- `Float` literals through the C fast path (`FastLiterals.floatOfScientificFast`). -/
instance (priority := high) instOfScientificFloatFast : OfScientific Float := ⟨FastLiterals.floatOfScientificFast⟩

/-- `Float` `Nat` literals through the C fast path (`FastLiterals.floatOfNatFast`). -/
instance (priority := high) instOfNatFloatFast (n : Nat) : OfNat Float n := ⟨FastLiterals.floatOfNatFast n⟩

/-- `x ^ y` at `Float` through the call of the C library that the C compiler does not rewrite
(`ElementaryCalls.pow64`): the instance of core holds the compiled code of core, which `@[csimp]` does not reach. -/
instance (priority := high) instHomogeneousPowFloatCall : HomogeneousPow Float := ⟨ElementaryCalls.pow64⟩

end NumLean

/-! The type `Float64` (`abbrev Float64 := Float`). -/

namespace NumLean

abbrev Float64 := Float

namespace Float64

/-- The unpacked form of a `Float64` in core's model: the `unpack` of the `IEEEBinary Float64`
instance and the argument unpacking of `IEEEBinary.ofUnpacked₁`. -/
@[inline] def unpack (x : Float64) : Float.Model.UnpackedFloat := x.toModel.unpack

/-- Pack an unpacked float into a `Float64`; the `pack` of `IEEEBinary.ofUnpacked₁`. -/
@[inline] def pack (f : Float.Model.UnpackedFloat) : Float64 := Float.ofModel (Float.Model.pack f)

/-- The sign bit of `x` is set (negative numbers, `-0`, negative NaNs). -/
@[inline] def signBit (x : Float64) : Bool := x.toBits >>> 63 == 1

/-- `|t|` with the sign of `s` (C `copysign`). -/
@[inline] def copySign (t s : Float64) : Float64 := if signBit s then -t.abs else t.abs

/-- `x` as a C99 hexadecimal floating constant (exact, `double`), the spelling of a literal in generated
C and OpenCL code. -/
def toCHexLiteral (x : Float64) : String :=
  HexLiteral.ofBits 11 52 "" x.toBits.toNat

end Float64

end NumLean

/-! ## Exact `floor`/`ceil`/`round` on `Float64`

The model functions `UnpackedFloat.floorToIntegral`/`ceilToIntegral`/`roundToIntegral` and
`floorInt`/`ceilInt`/`roundInt` are defined in `NumLean/Scalar/Internal/FloatModel.lean`, which
this file imports; their exactness is proved in `NumLean/Rounding/Internal/IEEE/Model/Floor.lean`. Each
definition here is a one-line use of `IEEEBinary.ofUnpacked₁` (same file) with `Float64.unpack`/`pack` (`Float64/Basic.lean`).

* `NumLean.Float64.exactFloor`, `exactCeil`, `exactRound`: logical body is the model function; the
  compiled code is C `floor`/`ceil`/`round`. This is trusted run-time code: IEEE `floor`/`ceil`/
  `round` are exact, so the C result is the model's bit for bit, signed zeros included
  (`floor 0.3 = +0`, `ceil (-0.3) = -0`, `round (-0.3) = -0`). NaN payloads are identified by the
  model. The C call stays because a bit-manipulation path on `toBits`, which could be proved equal
  to the body, is slower (`Benchmarks/FloorBenchmark.lean`). `Tests/Scalar/ExactFloor.lean` pins the logical
  bodies to the C bits in the kernel and compares the compiled path and the model at run time.
* `NumLean.Float64.floorInt`: the exact `⌊x⌋ : Int` without saturation; `0` for NaN and `±∞`. The compiled
  code is C `floor` and a conversion to `int64_t` for `|x| < 2⁶³` (both exact), the model beyond: trusted run-time
  code, pinned by `Tests/Scalar/ExactFloor.lean`.
* `NumLean.Float64.two63`: `2⁶³`, the bound of the fast path of `ROps.cellIndex` (the generic body
  is `IEEEBinary.cellIndex`, `Scalar/Internal/FloatModel.lean`, which `Float64/Algebra.lean` instantiates). -/

namespace NumLean.Float64

/-- C `floor`, `ceil`, `round` at `Float64`: `implemented_by` compares types syntactically, so core's
functions on `Float` are restated at `Float64`; the wrappers are inlined. -/
@[inline] private def floorNative (x : Float64) : Float64 := Float.floor x
@[inline] private def ceilNative (x : Float64) : Float64 := Float.ceil x
@[inline] private def roundNative (x : Float64) : Float64 := Float.round x

/-- `⌊x⌋` as a `Float64`, exactly (IEEE `floor`): the model function `floorToIntegral`.

Trusted run-time code: the compiled code is C `floor`, which is exact, so it agrees with the body
bit for bit, signed zeros included (`floor 0.3 = +0`, `floor (-0) = -0`). NaN payloads are
identified by core's model. -/
@[implemented_by floorNative]
def exactFloor (x : Float64) : Float64 :=
  IEEEBinary.ofUnpacked₁ unpack pack (Float.Model.UnpackedFloat.floorToIntegral .binary64) x

/-- `⌈x⌉` as a `Float64`, exactly (IEEE `ceil`): the model function `ceilToIntegral`.

Trusted run-time code: the compiled code is C `ceil`, exact, equal to the body bit for bit
(`ceil (-0.3) = -0`). NaN payloads are identified by core's model. -/
@[implemented_by ceilNative]
def exactCeil (x : Float64) : Float64 :=
  IEEEBinary.ofUnpacked₁ unpack pack (Float.Model.UnpackedFloat.ceilToIntegral .binary64) x

/-- The nearest integer to `x` as a `Float64`, ties away from zero (IEEE `roundToIntegralTiesToAway`):
the model function `roundToIntegral`.

Trusted run-time code: the compiled code is C `round`, exact, equal to the body bit for bit
(`round (-0.3) = -0`). NaN payloads are identified by core's model. -/
@[implemented_by roundNative]
def exactRound (x : Float64) : Float64 :=
  IEEEBinary.ofUnpacked₁ unpack pack (Float.Model.UnpackedFloat.roundToIntegral .binary64) x

/-- `2⁶³` as a bit pattern: a decimal literal `≥ 2⁵³` goes through the slow software path at run
time. -/
def two63 : Float64 := Float.ofBits 0x43E0000000000000

/-- The logical body of `floorInt`: the model's exact floor. It is what `floorInt` computes beyond the fast path of
its compiled code. -/
def floorIntModel (x : Float64) : Int :=
  IEEEBinary.ofUnpacked₁ unpack id Float.Model.UnpackedFloat.floorInt x

/-- The compiled code of `floorInt`: for `|x| < 2⁶³` the C `floor` and one conversion to a 64-bit integer, both exact;
otherwise (`|x| ≥ 2⁶³`, `±∞`, NaN) the model. -/
@[inline] private def floorIntNative (x : Float64) : Int :=
  if Float.abs x < two63 then (Float.toInt64 (Float.floor x)).toInt else floorIntModel x

/-- The exact integer `⌊x⌋`, with no saturation; `0` for `NaN` and `±∞`.

Trusted run-time code: the compiled code is `floorIntNative`, which for `|x| < 2⁶³` is C `floor` (exact) and the
conversion of an integral value of magnitude at most `2⁶³` to a 64-bit integer (exact: `-2⁶³` and every integral float
above it and below `2⁶³` is an `int64_t`), so it is the model's `⌊x⌋`; the other inputs run the model
(`floorIntModel`, the same body). `Tests/Scalar/ExactFloor.lean` compares the two on the boundaries and on random
values. -/
@[implemented_by floorIntNative]
def floorInt (x : Float64) : Int :=
  IEEEBinary.ofUnpacked₁ unpack id Float.Model.UnpackedFloat.floorInt x

end NumLean.Float64

/-! The casts, powers, scalar multiplications and the `RCOps`/`ROps` binding table of `Float64`. -/

namespace NumLean

/-- Correctly rounded `ℚ → Float64` (round to nearest, ties to even); see `UnpackedFloat.ofRat`.
Agrees bit for bit with core's decimal literals: `((m.n : ℚ) : Float64) = (m.n : Float64)`. -/
def Float64.ofRat (q : ℚ) : Float64 :=
  Float.ofModel (Float.Model.pack (Float.Model.UnpackedFloat.ofRat Float.Model.Format.binary64 q))

instance : NatCast Float64 where
  natCast n := n.toFloat

/-- Core's `Int.toFloat` is correctly rounded for every `Int` (no wrap through `Int64`). -/
instance : IntCast Float64 where
  intCast n := n.toFloat

instance : NNRatCast Float64 where
  nnratCast q := Float64.ofRat q.1

instance : RatCast Float64 where
  ratCast := Float64.ofRat

instance : Inv Float64 where
  inv x := 1 / x

/-- `x ^ n`: products for `n ≤ 3` and the C library's `pow` above. `x ^ 2` is `x * x`, the correctly rounded
square (one rounding); `x ^ 3` is `x * x * x` (two roundings); `x ^ 0 = 1` (also at NaN, as `pow`). Inlined: at a
literal `n` the compiled code is the products alone, so write `x ^ 2`, not `x * x`. -/
@[inline] def Float64.powNat (x : Float64) (n : Nat) : Float64 :=
  match n with
  | 0 => 1
  | 1 => x
  | 2 => x * x
  | 3 => x * x * x
  | n => Float.pow x n.toFloat

/-- `x ^ k`: `Float64.powNat` for `k ≥ 0`, the C library's `pow` for `k < 0`. -/
@[inline] def Float64.powInt (x : Float64) (k : Int) : Float64 :=
  match k with
  | .ofNat n => Float64.powNat x n
  | .negSucc _ => Float.pow x k.toFloat

instance : NatPow Float64 where
  pow := Float64.powNat

instance : Pow Float64 Int where
  pow := Float64.powInt

instance : SMul Nat Float64 where
  smul n x := n.toFloat * x

instance : SMul Int Float64 where
  smul n x := n.toFloat * x

instance : SMul Float64 Float64 where
  smul x y := x * y

instance : AddGroupOps Float64 where
  nsmul n x := n • x
  zsmul n x := n • x

instance : GroupOps Float64 where
  npow n x := x ^ n
  zpow n x := x ^ n

instance : FieldOps Float64 where
  nnqsmul q x := (q : Float64) * x
  qsmul q x := (q : Float64) * x
  -- the type's own (fast) literals, not the `NNRatCast` default
  ofScientific := OfScientific.ofScientific

instance : Star Float64 where
  star x := x

instance : RNorm Float64 Float64 where
  rnormSq x := x ^ 2
  rnorm := Float.abs

instance : RCOps Float64 Float64 where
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
  cexp := Float.exp
  csin := Float.sin
  ccos := Float.cos
  cpow := Float.pow
  -- the complex functions act on reals: the real functions (NaN where the real one is; the `ℝ`
  -- model gives Mathlib's values, the real part of the complex function, there)
  clog := Float.log
  csqrt := Float.sqrt
  ctan := Float.tan
  csinh := Float.sinh
  ccosh := Float.cosh
  ctanh := Float.tanh
  cabs := Float.abs
  -- `Complex.arg` of a real: `π` on negatives, `0` otherwise (NaN propagates)
  carg x := if x < 0 then 3.141592653589793 else if x.isNaN then x else 0

instance : ROps Float64 where
  exp := Float.exp
  sin := Float.sin
  cos := Float.cos
  pow := Float.pow
  log := Float.log
  sqrt := Float.sqrt
  fma := Float.fma
  floor := NumLean.Float64.exactFloor
  ceil := NumLean.Float64.exactCeil
  round := NumLean.Float64.exactRound
  floorInt := NumLean.Float64.floorInt
  cellIndex := IEEEBinary.cellIndex Float.toUInt64 Float.isFinite NumLean.Float64.floorInt NumLean.Float64.two63
  -- `2⁻¹⁰⁷⁴`
  minSubnormal := Float.ofBits 1
  acos := Float.acos
  asin := Float.asin
  atan := Float.atan
  atan2 := Float.atan2
  -- correctly rounded binary64 value of π, bits `0x400921FB54442D18` (core has no `Float.pi`)
  pi := 3.141592653589793
  tan := Float.tan
  sinh := Float.sinh
  cosh := Float.cosh
  tanh := Float.tanh
  asinh := Float.asinh
  acosh := Float.acosh
  atanh := Float.atanh
  exp2 := Float.exp2
  log2 := Float.log2
  log10 := Float.log10
  cbrt := Float.cbrt
  abs := Float.abs
  -- NaN-propagating (IEEE 754-2019 `maximum`/`minimum`); core's `Max Float64` is `maxOfLe`, which
  -- returns the first operand whenever the comparison fails, so `max NaN 1 = NaN` but `max 1 NaN = 1`
  max x y := if y.isNaN then y else if x < y then y else x
  min x y := if y.isNaN then y else if y < x then y else x
  isNaN := Float.isNaN
  isFinite := Float.isFinite
  isInf := Float.isInf
  machinePrec := 2.220446049250313e-16

instance : Axpy Float64 Float64 := Axpy.ofSMulAdd Float64 Float64

end NumLean
