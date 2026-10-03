module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Particle

/-- Displacements from the moving and fixed charges, written directly to packed vectors.

The potential and its gradient are defined only away from both charge locations.
-/
def chargeDisplacements {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) (x : R^[2]) : R^[2] × R^[2] := Id.run do
  let mut cM : R^[2] := 0
  cM[0] := 10
  cM[1] := 10 - w
  let mut cF : R^[2] := 0
  cF[0] := 10
  cF[1] := 0
  return (x - cM, x - cF)

/-- Electric potential from charges at `(10, 10-w)` and `(10, 0)`.

The supported domain excludes either charge location, where an inverse distance is singular.
No softening or clipping is applied.
-/
def potential {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) (x : R^[2]) : R := Id.run do
  let (dM, dF) := chargeDisplacements w x
  let rM := ROps.sqrt (Tensor.dot dM dM)
  let rF := ROps.sqrt (Tensor.dot dF dF)
  return 1 / rM + 1 / rF

/-- Handwritten spatial gradient of the electric potential. -/
def potentialGradient {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) (x : R^[2]) : R^[2] := Id.run do
  let (dM, dF) := chargeDisplacements w x
  let rM := ROps.sqrt (Tensor.dot dM dM)
  let rF := ROps.sqrt (Tensor.dot dF dF)
  let rM3 := rM * rM * rM
  let rF3 := rF * rF * rF
  return -((1 / rM3) • dM + (1 / rF3) • dF)

/-- Unit-mass acceleration, the negative potential gradient. -/
def acceleration {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) (x : R^[2]) : R^[2] := -potentialGradient w x

/-- Directional derivative of one charge's `d / |d|^3` force term. -/
def chargeForceSensitivity {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (d u : R^[2]) : R^[2] := Id.run do
  let r := ROps.sqrt (Tensor.dot d d)
  let r3 := r * r * r
  let r5 := r3 * r * r
  let radial := (3 * Tensor.dot d u) / r5
  return (1 / r3) • u - radial • d

/-- Directional derivative of acceleration as both position and moving charge vary.

`sx` is the position sensitivity `dx/dw`; the moving charge contributes the
additional direction `(0,1)` because its y-coordinate is `10-w`.
-/
def accelerationSensitivity {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) (x sx : R^[2]) : R^[2] := Id.run do
  let (dM, dF) := chargeDisplacements w x
  let mut uM := sx
  uM[1] := uM[1] + 1
  return chargeForceSensitivity dM uM + chargeForceSensitivity dF sx

/-- One forward Euler update, evaluating acceleration at the old position. -/
def eulerStep {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) (x velocity : R^[2]) : R^[2] × R^[2] := Id.run do
  let dt : R := (1 : R) / 10
  let xNext := x + dt • velocity
  let velocityNext := velocity + dt • acceleration w x
  return (xNext, velocityNext)

/-- Whether a proposed position has reached or crossed the axis, including equality. -/
def crossesAxis {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (xNext : R^[2]) : Bool := decide (xNext[1] ≤ 0)

/-- Squared x-coordinate where a proposed position meets the axis.

Interpolation starts at `xNext` and uses the velocity from before that Euler
step; its vertical component must be nonzero.
-/
def intersectionSquared {R : Type} {Rs : Nat → Type} [FieldOps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (xNext velocity : R^[2]) : R := Id.run do
  let tau := -xNext[1] / velocity[1]
  let xIntersection := xNext[0] + tau * velocity[0]
  return xIntersection * xIntersection

/-- Integrate the particle until its post-step position reaches or crosses the x-axis.

The supported domain has finite, nonsingular trajectory steps, eventually reaches
`y ≤ 0`, and has nonzero vertical velocity at the crossing interpolation. This
runtime loop retains only the current position and velocity.
-/
partial def objective {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    [TensorType Rs] [Inhabited R]
    (w : R) : R := Id.run do
  let mut x : R^[2] := 0
  x[0] := 0
  x[1] := 8
  let mut velocity : R^[2] := 0
  velocity[0] := (3 : R) / 4
  velocity[1] := 0
  while true do
    let (xNext, velocityNext) := eulerStep w x velocity
    if crossesAxis xNext then
      return intersectionSquared xNext velocity
    x := xNext
    velocity := velocityNext
  return 0

def run : IO Unit := do
  let x0 : Float^[2] := ⊞[0.0, 8.0]
  let a0 : Float^[2] := ⊞[-0.014190055522712599, 0.0019233840749881535]
  -- Independent scalar reference from the two charge-distance formulas.
  checkApprox "potential(w=0, x=(0,8))" 1e-12 (potential 0 x0) 0.17614494851339507
  checkVectorApprox "acceleration(w=0, x=(0,8))" 1e-12 (acceleration 0 x0) a0
  checkVectorApprox "force is negative potential gradient at w=0" 0.0
    (acceleration 0 x0) (-potentialGradient 0 x0)

  let x1 : Float^[2] := ⊞[4.0, 6.0]
  let a1 : Float^[2] := ⊞[-0.035184130134658445, 0.003480126861935175]
  checkApprox "potential(w=2.5, x=(4,6))" 1e-12 (potential 2.5 x1)
    0.2795415468886466
  checkVectorApprox "acceleration(w=2.5, x=(4,6))" 1e-12
    (acceleration 2.5 x1) a1
  checkVectorApprox "force is negative potential gradient at nonzero w" 0.0
    (acceleration 2.5 x1) (-potentialGradient 2.5 x1)

  let x2 : Float^[2] := ⊞[12.0, 3.0]
  let a2 : Float^[2] := ⊞[0.04593863043411582, 0.050517657441342546]
  checkApprox "potential(w=-1.25, x=(12,3))" 1e-12 (potential (-1.25) x2)
    0.39515011092336666
  checkVectorApprox "acceleration(w=-1.25, x=(12,3))" 1e-12
    (acceleration (-1.25) x2) a2

  let zeroSensitivity : Float^[2] := ⊞[0.0, 0.0]
  let expectedSensitivity0 : Float^[2] :=
    ⊞[-0.000543961173645111, 0.0008340737995891703]
  checkVectorApprox "accelerationSensitivity(w=0, x=(0,8), sx=0)" 1e-12
    (accelerationSensitivity 0 x0 zeroSensitivity) expectedSensitivity0

  let sensitivityW : Float := 0.7
  let sensitivityX : Float^[2] := ⊞[1.25, 6.5]
  let sx : Float^[2] := ⊞[0.2, -0.3]
  let expectedSensitivity : Float^[2] :=
    ⊞[-0.0017068948479249978, 0.0006638248917213069]
  let sensitivity := accelerationSensitivity sensitivityW sensitivityX sx
  checkVectorApprox "accelerationSensitivity nonzero direction" 1e-12
    sensitivity expectedSensitivity
  -- Validation only: central difference along simultaneous w and x changes,
  -- using h=1e-5; the analytic formula above remains the implementation.
  let h : Float := 1e-5
  let xPlus := sensitivityX + h • sx
  let xMinus := sensitivityX - h • sx
  let centralDifference := (1 / (2 * h)) •
    (acceleration (sensitivityW + h) xPlus - acceleration (sensitivityW - h) xMinus)
  checkVectorApprox "accelerationSensitivity central difference" 1e-9
    sensitivity centralDifference

  let startPosition : Float^[2] := ⊞[0.0, 8.0]
  let startVelocity : Float^[2] := ⊞[0.75, 0.0]
  let (xNext, velocityNext) := eulerStep 0 startPosition startVelocity
  checkVectorApprox "particle one-step position" 1e-12 xNext (⊞[0.075, 8.0])
  checkVectorApprox "particle one-step velocity" 1e-12 velocityNext
    (⊞[0.7485809944477287, 0.00019233840749881535])

  -- Overshoot is interpolated from the proposed position with the old velocity.
  let overshoot : Float^[2] := ⊞[2.0, -1.0]
  let oldVelocity : Float^[2] := ⊞[3.0, -2.0]
  checkApprox "particle overshoot interpolation" 1e-12
    (intersectionSquared overshoot oldVelocity) 0.25
  -- The non-strict crossing rule includes exact contact; tau is then zero.
  let contact : Float^[2] := ⊞[2.0, 0.0]
  check "particle exact contact selects crossing branch" (crossesAxis contact)
  checkApprox "particle exact axis contact" 0.0
    (intersectionSquared contact oldVelocity) 4.0

  checkApprox "particle objective(w=0)" 1e-10 (objective 0) 3.1990790025082054
  checkApprox "particle objective(w=0.1)" 1e-10 (objective 0.1) 1.1717792850669106

end NumLean.Tests.GradBench.Particle
