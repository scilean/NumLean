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

end NumLean.Tests.GradBench.Particle
