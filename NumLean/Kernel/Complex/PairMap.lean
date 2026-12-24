/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Complex.PairLemmas
public import NumLean.Kernel.IR.Eval

/-!
# Complex division and modulus on pairs of reals

The operations of a complex scalar that `Complex/Pair.lean` does not have, on the parts:

* `CMap.neg`, `CMap.inv`, `CMap.div` (`z / w = z * w⁻¹`, `w⁻¹ = (c / d, -e / d)` with `d = c c + e e`) and `CMap.abs x y` (the
  scaled hypot of NumLean's `Complex64.abs`, its tests of infinities and `NaN` included), each written with the real
  operations of NumLean's `Complex64` and `Complex32` in the same order;
* `CMap.isNaNPrim`, `CMap.isInfPrim`: the tests of a real as primitives of the kernel language;
* `ComplexPairMapArith R K`: **the complex scalar `K` computes these operations by exactly these formulas**
  (`ComplexPairArith` and negation, division, `cabs`). Instances: `Complex64` over `Float64`, `Complex32` over
  `Float32`, `ℂ` over `ℝ`. `compile_ofFn` translates a body on `K` with it.

Proof obligations kept here: the fields of the instances.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-! ### The tests of a real -/

/-- `isnan(x)`: the primitive of `ROps.isNaN` (printed `x != x`). -/
def CMap.isNaNPrim : Prim [.real] .bool where
  name := "isnan"
  lib := some .isNaN
  spec xs := ROps.isNaN xs.1

/-- `isinf(x)`: the primitive of `ROps.isInf` (printed `x - x != x - x && x == x`). -/
def CMap.isInfPrim : Prim [.real] .bool where
  name := "isinf"
  lib := some .isInf
  spec xs := ROps.isInf xs.1

/-! ### The arithmetic on pairs -/

namespace CMap

section

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The negation, part by part. -/
def neg (p : SmallTensor R h(2)) : SmallTensor R h(2) := Cx.mk (-Cx.re p) (-Cx.im p)

/-- The squared modulus `c c + e e` of `(c, e)`: the denominator of the inverse. -/
def nsq (p : SmallTensor R h(2)) : R := Cx.re p * Cx.re p + Cx.im p * Cx.im p

/-- **The inverse** `(c / d, -e / d)` of `(c, e)`, `d = c c + e e`: NumLean's `Complex64` inverse. -/
def inv (p : SmallTensor R h(2)) : SmallTensor R h(2) := Cx.mk (Cx.re p / nsq p) (-Cx.im p / nsq p)

/-- **The quotient** `p * q⁻¹`: NumLean's `Complex64` division. -/
def div (p q : SmallTensor R h(2)) : SmallTensor R h(2) := Cx.mul p (inv q)

/-- The larger of two moduli `a`, `b` (`b` when `a < b`), the scale of the hypot. -/
def hmax (a b : R) : R := if a < b then b else a

/-- The smaller of two moduli. -/
def hmin (a b : R) : R := if a < b then a else b

/-- The hypot of two moduli `a`, `b` that are finite and not `NaN`: `m * sqrt (1 + (s / m)²)` with `m` the larger,
`s` the smaller, and `0` when `m == 0`. -/
def hfin (a b : R) : R :=
  if hmax a b == 0 then 0 else hmax a b * ROps.sqrt (1 + hmin a b / hmax a b * (hmin a b / hmax a b))

/-- **The modulus of `(x, y)`, NumLean's `Complex64.abs`**: the scaled hypot of `|x|`, `|y|`; `1 / 0` (infinity) when a
part is infinite, `|x| + |y|` (`NaN`) when a part is `NaN`. -/
def absAB (a b : R) : R :=
  if ROps.isInf a || ROps.isInf b then 1 / 0
  else if ROps.isNaN a || ROps.isNaN b then a + b
  else hfin a b

/-- **The modulus of `(x, y)`**: `absAB |x| |y|`. -/
def abs (x y : R) : R := absAB (ROps.abs x) (ROps.abs y)

end

end CMap

end NumLean.KernelLang

namespace NumLean

open NumLean.KernelLang NumLean.Tensor

/-- **The complex scalar `K` computes the operations of a complex map on pairs**: those of `ComplexPairArith`, and
negation, division and the modulus by the formulas of `CMap.neg`, `CMap.div`, `CMap.abs`. The equations are literal, so they fix the floating-point evaluation. -/
class ComplexPairMapArith (R : outParam Type) (K : Type) [ROps R] [RCOps R K] : Prop
    extends KernelLang.ComplexPairArith R K where
  re_neg : ∀ z : K, RCOps.re (-z) = -RCOps.re z
  im_neg : ∀ z : K, RCOps.im (-z) = -RCOps.im z
  re_div : ∀ z w : K, RCOps.re (z / w) =
    RCOps.re z * (RCOps.re w / (RCOps.re w * RCOps.re w + RCOps.im w * RCOps.im w))
      - RCOps.im z * (-RCOps.im w / (RCOps.re w * RCOps.re w + RCOps.im w * RCOps.im w))
  im_div : ∀ z w : K, RCOps.im (z / w) =
    RCOps.re z * (-RCOps.im w / (RCOps.re w * RCOps.re w + RCOps.im w * RCOps.im w))
      + RCOps.im z * (RCOps.re w / (RCOps.re w * RCOps.re w + RCOps.im w * RCOps.im w))
  cabs_eq : ∀ z : K, RCOps.cabs z = CMap.abs (RCOps.re z) (RCOps.im z)

/-- **The complex scalar `K` computes its exponential on pairs**: `exp (re z) * (cos (im z), sin (im z))`, literally. A class
of its own, apart from `ComplexPairMapArith`: a complex scalar whose `exp` is computed otherwise (a device's) keeps the rest
of `compile_map`, which translates `RCOps.cexp` only where this class has an instance. -/
@[hierarchy_graph]
class ComplexPairExpArith (R : outParam Type) (K : Type) [ROps R] [RCOps R K] : Prop where
  /-- The exponential by its parts: `exp (re z) * cos (im z)` (`Complex64.exp`). -/
  re_cexp : ∀ z : K, RCOps.re (RCOps.cexp z) = ROps.exp (RCOps.re z) * ROps.cos (RCOps.im z)
  /-- The exponential by its parts: `exp (re z) * sin (im z)`. -/
  im_cexp : ∀ z : K, RCOps.im (RCOps.cexp z) = ROps.exp (RCOps.re z) * ROps.sin (RCOps.im z)

/-- `1 / 0` is the infinity of `Float64`. -/
theorem ComplexPairMapArith.Lemmas.one_div_zero_f64 : (1 : Float64) / 0 = Float.inf := by decide

/-- `1 / 0` is the infinity of `Float32`. -/
theorem ComplexPairMapArith.Lemmas.one_div_zero_f32 : (1 : Float32) / 0 = Float32.inf := by decide

/-- The scaled hypot of two nonnegative reals is their hypot. -/
theorem ComplexPairMapArith.Lemmas.hfin_real (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    CMap.hfin a b = Real.sqrt (a * a + b * b) := by
  have key : ∀ m s : ℝ, 0 ≤ m → 0 ≤ s → s ≤ m →
      (if m == 0 then (0 : ℝ) else m * Real.sqrt (1 + s / m * (s / m))) = Real.sqrt (m * m + s * s) := by
    intro m s hm hs hsm
    by_cases h0 : m = 0
    · have : s = 0 := le_antisymm (h0 ▸ hsm) hs
      subst h0 this; simp
    · rw [ite_eq_right (by simpa using h0)]
      have e : m * m + s * s = m ^ 2 * (1 + s / m * (s / m)) := by field_simp
      rw [e, Real.sqrt_mul (sq_nonneg m), Real.sqrt_sq hm]
  unfold CMap.hfin CMap.hmax CMap.hmin
  by_cases h : a < b
  · simp only [h, ite_true]
    rw [add_comm (a * a)]
    exact key b a hb ha h.le
  · simp only [h, ite_false]
    exact key a b ha hb (not_lt.mp h)

/-- The modulus of a complex number is the scaled hypot of its parts. -/
theorem ComplexPairMapArith.Lemmas.norm_eq (z : ℂ) :
    (RCOps.cabs z : ℝ) = CMap.abs (RCOps.re z) (RCOps.im z) := by
  show ‖z‖ = CMap.absAB |z.re| |z.im|
  unfold CMap.absAB
  rw [ite_eq_right (by simp [ROps.isInf]), ite_eq_right (by simp [ROps.isNaN]), hfin_real _ _ (abs_nonneg _) (abs_nonneg _),
    abs_mul_abs_self, abs_mul_abs_self, Complex.norm_def, Complex.normSq_apply]

/-- `Complex64` computes the operations of a complex map on pairs of `Float64`, by definition (`1 / 0` is its
infinity). -/
instance : ComplexPairMapArith Float64 Complex64 where
  re_neg _ := rfl
  im_neg _ := rfl
  re_div _ _ := rfl
  im_div _ _ := rfl
  cabs_eq z := by
    show Complex64.abs z = _
    unfold Complex64.abs CMap.abs CMap.absAB CMap.hfin CMap.hmax CMap.hmin
    rw [ComplexPairMapArith.Lemmas.one_div_zero_f64]
    rfl

/-- `Complex64.exp` is `exp re · (cos im, sin im)`, by definition. -/
instance : ComplexPairExpArith Float64 Complex64 where
  re_cexp _ := rfl
  im_cexp _ := rfl

/-- `Complex32` computes the operations of a complex map on pairs of `Float32`, by definition (`1 / 0` is its
infinity). -/
instance : ComplexPairMapArith Float32 Complex32 where
  re_neg _ := rfl
  im_neg _ := rfl
  re_div _ _ := rfl
  im_div _ _ := rfl
  cabs_eq z := by
    show Complex32.abs z = _
    unfold Complex32.abs CMap.abs CMap.absAB CMap.hfin CMap.hmax CMap.hmin
    rw [ComplexPairMapArith.Lemmas.one_div_zero_f32]
    rfl

/-- `Complex32.exp` is `exp re · (cos im, sin im)`, by definition. -/
instance : ComplexPairExpArith Float32 Complex32 where
  re_cexp _ := rfl
  im_cexp _ := rfl

/-- `ℂ` computes the operations of a complex map on pairs of `ℝ`: the scaled hypot is the modulus. -/
instance : ComplexPairMapArith ℝ ℂ where
  re_neg _ := rfl
  im_neg _ := rfl
  re_div z w := by
    show (z / w).re = z.re * (w.re / (w.re * w.re + w.im * w.im)) - z.im * (-w.im / (w.re * w.re + w.im * w.im))
    rw [Complex.div_re, Complex.normSq_apply]; ring
  im_div z w := by
    show (z / w).im = z.re * (-w.im / (w.re * w.re + w.im * w.im)) + z.im * (w.re / (w.re * w.re + w.im * w.im))
    rw [Complex.div_im, Complex.normSq_apply]; ring
  cabs_eq z := ComplexPairMapArith.Lemmas.norm_eq z

/-- `Complex.exp` by its parts (`Complex.exp_re`, `Complex.exp_im`). -/
instance : ComplexPairExpArith ℝ ℂ where
  re_cexp z := Complex.exp_re z
  im_cexp z := Complex.exp_im z

end NumLean
