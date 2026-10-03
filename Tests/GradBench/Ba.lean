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

/-- Apply the two-parameter radial distortion model to a projected 2D point. -/
def radialDistort {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] (rad projected : R^[2]) : R^[2] := Id.run do
  let r2 := Tensor.dot projected projected
  let scale := 1 + rad[0] * r2 + rad[1] * r2 * r2
  return scale • projected

/-- Project a 3D point through an 11-parameter bundle-adjustment camera.

The supported projection domain has nonzero rotated depth. As in the C++ reference,
there is no clipping or epsilon added to the perspective denominator.
-/
-- GAP(G10): Avoid runtime tensor literals here; direct writes preserve packed Float storage.
def project {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs] [Inhabited R]
    (camera : R^[11]) (point : R^[3]) : R^[2] := Id.run do
  let rotation : R^[3] := (camera[0:3]&).toView.extract
  let center : R^[3] := (camera[3:6]&).toView.extract
  let radial : R^[2] := (camera[9:11]&).toView.extract
  let rotated := rodriguesRotatePoint rotation (point - center)
  let mut projected : R^[2] := 0
  projected[0] := rotated[0] / rotated[2]
  projected[1] := rotated[1] / rotated[2]
  let distorted := radialDistort radial projected
  let mut principalPoint : R^[2] := 0
  principalPoint[0] := camera[7]
  principalPoint[1] := camera[8]
  return camera[6] • distorted + principalPoint

/-- Return the signed, weighted two-coordinate reprojection residual. -/
def computeReprojError {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs] [Inhabited R]
    (camera : R^[11]) (point : R^[3]) (weight : R) (feature : R^[2]) : R^[2] :=
  weight • (project camera point - feature)

/-- Ceres BA's scalar residual for an observation weight. -/
def computeZachWeightError {R : Type} [RingOps R] (weight : R) : R :=
  1 - weight * weight

/-- The packed residual buffers returned by the BA objective. -/
structure ObjectiveOutput {R : Type} {Rs : Nat → Type}
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] (p : Nat) where
  /-- Row-major observation residuals: `e₀x, e₀y, e₁x, e₁y, ...`. -/
  reprojErr : R^[p, 2]
  /-- One Zach weight residual per observation, in observation order. -/
  wErr : R^[p]

/-- Evaluate each observation using its packed camera and point lookup maps.

Only the selected camera, point, and feature rows are copied for the current observation;
no observation-sized bank of gathered cameras or points is built.
-/
def objective {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs] [Inhabited R]
    {n m p : Nat}
    (cameras : R^[n, 11]) (points : R^[m, 3]) (weights : R^[p])
    (cameraObs : Tensor.LookupMap p n) (pointObs : Tensor.LookupMap p m)
    (features : R^[p, 2]) : ObjectiveOutput (R := R) p := Id.run do
  let mut reprojErr : R^[p, 2] := 0
  let mut wErr : R^[p] := 0
  for_all_fast hi : i in 0...p do
    have hip : i < p := by
      simp only [Std.Rco.mem_iff] at hi
      exact hi.2
    let camera := (cameras[(cameraObs.get ⟨i, hip⟩), :]&).toView.extract
    let point := (points[(pointObs.get ⟨i, hip⟩), :]&).toView.extract
    let feature := (features[i, :]&).toView.extract
    let residual := computeReprojError camera point weights[i] feature
    reprojErr[(i, 0)] := residual[0]
    reprojErr[(i, 1)] := residual[1]
    wErr[i] := computeZachWeightError weights[i]
  return { reprojErr, wErr }

def checkedLookupMap {m n : Nat} (table : USizeArray) : IO (Tensor.LookupMap m n) :=
  match Tensor.LookupMap.mk? m n table with
  | some map => pure map
  | none => throw <| IO.userError "invalid packed GradBench lookup map"

/-- Assert elementwise approximate equality of packed Float matrices. -/
def checkMatrixApprox (name : String) (tolerance : Float)
    (xs ys : Float^[m, n]) : IO Unit := do
  let mut i := 0
  while hi : i < m do
    let mut j := 0
    while hj : j < n do
      checkApprox s!"{name}[{i},{j}]" tolerance xs[(i, j)] ys[(i, j)]
      j := j + 1
    i := i + 1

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

  let distortion : Float^[2] := ⊞[0.1, -0.01]
  let projected : Float^[2] := ⊞[0.5, 0.75]
  -- Independent scalar calculation: r² = 0.8125 and scale = 1.0746484375.
  let distortedExpected : Float^[2] := ⊞[0.53732421875, 0.805986328125]
  checkVectorApprox "radial distortion with both coefficients" 1e-12
    (radialDistort distortion projected) distortedExpected

  let camera : Float^[11] := ⊞[0.0, 0.0, 0.0, 1.0, -1.0, 2.0,
    2.0, 0.25, -0.5, 0.1, -0.01]
  let projectionPoint : Float^[3] := ⊞[3.0, 2.0, 6.0]
  -- Hand-derived fixture: center subtraction gives [2,3,4], projection gives
  -- [0.5,0.75], then distortion, focal scaling, and principal offset yield this value.
  let projectionExpected : Float^[2] := ⊞[1.3246484375, 1.11197265625]
  checkVectorApprox "identity camera hand reference" 1e-12
    (project camera projectionPoint) projectionExpected

  let rotatedCamera : Float^[11] :=
    ⊞[0.3, -0.4, 0.7, 1.0, -1.0, 2.0, 2.0, 0.25, -0.5, 0.1, -0.01]
  -- Independent direct Rodrigues-matrix and perspective calculation in Python math.
  let rotatedProjectionExpected : Float^[2] := ⊞[-0.44744530290516094, 0.22876524369104678]
  checkVectorApprox "nonzero-rotation camera matrix reference" 1e-12
    (project rotatedCamera projectionPoint) rotatedProjectionExpected

  let feature : Float^[2] := ⊞[0.5, 0.25]
  let positiveResidual : Float^[2] := ⊞[0.41232421875, 0.430986328125]
  checkVectorApprox "positive weighted reprojection residual" 1e-12
    (computeReprojError camera projectionPoint 0.5 feature) positiveResidual
  let zeroResidual : Float^[2] := ⊞[0.0, 0.0]
  checkVectorApprox "zero weighted reprojection residual" 1e-12
    (computeReprojError camera projectionPoint 0.0 feature) zeroResidual
  let negativeResidual : Float^[2] := ⊞[-0.41232421875, -0.430986328125]
  checkVectorApprox "negative weighted reprojection residual" 1e-12
    (computeReprojError camera projectionPoint (-0.5) feature) negativeResidual

  checkApprox "weight residual at 0" 1e-12 (computeZachWeightError (0.0 : Float)) 1.0
  checkApprox "weight residual at 0.5" 1e-12 (computeZachWeightError (0.5 : Float)) 0.75
  checkApprox "weight residual at 1" 1e-12 (computeZachWeightError (1.0 : Float)) 0.0
  checkApprox "weight residual at -2" 1e-12 (computeZachWeightError (-2.0 : Float)) (-3.0)

  let cameras : Float^[2, 11] :=
    ⊞[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.7, -0.2, 0.3, 0.05, -0.002],
      [0.1, -0.15, 0.2, -0.5, 0.25, 0.3, 2.1, 0.4, -0.3, -0.03, 0.004]]
  let points : Float^[3, 3] :=
    ⊞[[1.0, 2.0, 5.0], [-2.0, 1.0, 7.0], [0.5, -1.0, 4.0]]
  let weights : Float^[5] := ⊞[0.8, -0.5, 0.0, 1.2, -0.75]
  let features : Float^[5, 2] :=
    ⊞[[0.1, -0.2], [0.4, 0.9], [-1.0, 0.5], [0.6, -0.7], [-0.3, 1.2]]
  -- Checked packed maps have nonmonotone repeated indices in observation order.
  let cameraObs : Tensor.LookupMap 5 2 ← checkedLookupMap
    (m := 5) (n := 2) (USizeArray.mk #[1, 0, 1, 0, 1])
  let pointObs : Tensor.LookupMap 5 3 ← checkedLookupMap
    (m := 5) (n := 3) (USizeArray.mk #[2, 0, 1, 2, 0])
  let objectiveOutput := objective cameras points weights cameraObs pointObs features
  -- Independent Python math reference: direct Rodrigues matrices, perspective division,
  -- radial distortion, focal/principal transform, then signed weighted residuals.
  let expectedReproj : Float^[5, 2] :=
    ⊞[[0.56281417961706, -0.735624373695106],
      [0.1283136, -0.0433728], [0.0, 0.0],
      [-0.7040070190429687, 0.6880140380859374],
      [-0.6644958590545712, 0.6679477728132457]]
  let expectedWeight : Float^[5] := ⊞[0.36, 0.75, 1.0, -0.44, 0.4375]
  checkMatrixApprox "heterogeneous objective reprojection reference" 1e-12
    objectiveOutput.reprojErr expectedReproj
  checkVectorApprox "heterogeneous objective weight reference" 1e-12
    objectiveOutput.wErr expectedWeight

  let emptyWeights : Float^[0] := 0
  let emptyFeatures : Float^[0, 2] := 0
  let emptyCameraObs : Tensor.LookupMap 0 2 ← checkedLookupMap
    (m := 0) (n := 2) (USizeArray.mk #[])
  let emptyPointObs : Tensor.LookupMap 0 3 ← checkedLookupMap
    (m := 0) (n := 3) (USizeArray.mk #[])
  let emptyOutput := objective cameras points emptyWeights emptyCameraObs emptyPointObs emptyFeatures
  checkMatrixApprox "zero-observation reprojection output" 0 emptyOutput.reprojErr (0 : Float^[0, 2])
  checkVectorApprox "zero-observation weight output" 0 emptyOutput.wErr (0 : Float^[0])

end NumLean.Tests.GradBench.Ba
