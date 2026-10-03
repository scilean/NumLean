module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Ba

-- GAP(G9): NumLean has no packed three-dimensional cross product operation.
/-- Compute the three-dimensional cross product directly in packed storage. -/
def cross3 {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (a b : R^[3]) : R^[3] := Id.run do
  let mut result : R^[3] := 0
  result[0] := a[1] * b[2] - a[2] * b[1]
  result[1] := a[2] * b[0] - a[0] * b[2]
  result[2] := a[0] * b[1] - a[1] * b[0]
  return result

/-- Rotate a packed three-dimensional point by an angle-axis vector.

The zero-angle branch deliberately keeps the reference's `point + rot × point`
expression so that the primal has the same branch structure as Ceres BA.
-/
def rodriguesRotatePoint {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] (rot point : R^[3]) : R^[3] := Id.run do
  let sqtheta := Tensor.dot rot rot
  if sqtheta != 0 then
    let theta := ROps.sqrt sqtheta
    let axis := (1 / theta) • rot
    let costheta := ROps.cos theta
    let sintheta := ROps.sin theta
    return costheta • point + sintheta • cross3 axis point +
      ((Tensor.dot axis point) * (1 - costheta)) • axis
  else
    return point + cross3 rot point

def run : IO Unit := do
  let e₀ : Float^[3] := ⊞[1.0, 0.0, 0.0]
  let e₁ : Float^[3] := ⊞[0.0, 1.0, 0.0]
  let e₂ : Float^[3] := ⊞[0.0, 0.0, 1.0]
  checkVectorApprox "e₀ × e₁ = e₂" 1e-12 (cross3 e₀ e₁) e₂
  let a : Float^[3] := ⊞[1.0, 2.0, 3.0]
  let b : Float^[3] := ⊞[4.0, -5.0, 6.0]
  let expected : Float^[3] := ⊞[27.0, 6.0, -13.0]
  checkVectorApprox "[1,2,3] × [4,-5,6]" 1e-12 (cross3 a b) expected

  let point : Float^[3] := ⊞[1.0, 2.0, -3.0]
  let zero : Float^[3] := ⊞[0.0, 0.0, 0.0]
  checkVectorApprox "zero Rodrigues rotation" 1e-12
    (rodriguesRotatePoint zero point) point

  let quarterTurn : Float^[3] := ⊞[0.0, 0.0, 1.5707963267948966]
  let xAxis : Float^[3] := ⊞[1.0, 0.0, 0.0]
  let yAxis : Float^[3] := ⊞[0.0, 1.0, 0.0]
  checkVectorApprox "right-handed quarter-turn around z" 1e-12
    (rodriguesRotatePoint quarterTurn xAxis) yAxis

  let generalRot : Float^[3] := ⊞[0.3, -0.4, 0.7]
  let generalPoint : Float^[3] := ⊞[1.2, -2.0, 0.5]
  -- Independent reference: direct multiplication by the standard Rodrigues
  -- rotation matrix, evaluated with Python math (double precision).
  let generalExpected : Float^[3] :=
    ⊞[2.052966497499585, -0.9803586960546968, 0.7170951033260654]
  checkVectorApprox "non-axis-aligned Rodrigues matrix reference" 1e-12
    (rodriguesRotatePoint generalRot generalPoint) generalExpected

end NumLean.Tests.GradBench.Ba
