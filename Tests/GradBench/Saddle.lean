module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Saddle

/-- The saddle objective, with `x` as the minimizing coordinates and `y` as maximizing coordinates. -/
def objective {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (x y : R^[2]) : R :=
  (x[0] * x[0] + x[1] * x[1]) - (y[0] * y[0] + y[1] * y[1])

/-- Handwritten gradient with respect to the minimizing coordinates. -/
def gradientX {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (x : R^[2]) : R^[2] := (2 : R) • x

/-- Handwritten gradient with respect to the maximizing coordinates. -/
def gradientY {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (y : R^[2]) : R^[2] := (-2 : R) • y

/-- Maximize over `y`, restarting its solver at the supplied original start. -/
def innerMaximum {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (x start : R^[2]) : R :=
  GradientDescent.maxValue (objective x) gradientY start

/-- Compute the nested min-max saddle primal, returning `[x₀,x₁,y₀,y₁]`. -/
def primal {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (start : R^[2]) : R^[4] := Id.run do
  -- The objective separates as `||x||² - ||y||²`; the inner maximum changes
  -- only its y-dependent term, so the outer x-gradient remains exactly `2 • x`.
  let x := GradientDescent.argmin (fun x => innerMaximum x start) gradientX start
  let y := GradientDescent.argmax (objective x) gradientY start
  let mut output : R^[4] := 0
  output[0] := x[0]
  output[1] := x[1]
  output[2] := y[0]
  output[3] := y[1]
  return output

def run : IO Unit := do
  let x : Float^[2] := ⊞[1.25, -2.5]
  let y : Float^[2] := ⊞[-3.0, 4.5]
  -- Independent scalar calculation checks both coordinate signs and ordering.
  checkApprox "saddle objective" 1e-12 (objective x y) (-21.4375)
  checkVectorApprox "saddle gradientX" 1e-12 (gradientX x) (⊞[2.5, -5.0])
  checkVectorApprox "saddle gradientY" 1e-12 (gradientY y) (⊞[6.0, -9.0])

  let zero : Float^[2] := ⊞[0.0, 0.0]
  let zeroOutput := primal zero
  checkVectorApprox "saddle primal zero start" 0.0 zeroOutput (⊞[0.0, 0.0, 0.0, 0.0])

  let start : Float^[2] := ⊞[1.0, 1.0]
  let result := primal start
  -- GradBench evals/saddle/run.py expects each coordinate to be this value.
  let expected : Float^[4] := ⊞[
    8.246324826140356e-06, 8.246324826140356e-06,
    8.246324826140356e-06, 8.246324826140356e-06]
  checkVectorApprox "saddle primal([1,1])" 1e-12 result expected

end NumLean.Tests.GradBench.Saddle
