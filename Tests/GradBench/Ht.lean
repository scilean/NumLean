module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Ht

/-- Packed parent codes in bone order: `0` is a root (the reference's `-1`),
and `p + 1` names parent bone `p`. A nonroot's parent must precede the bone. -/
-- GAP(G11): LookupMap bounds alone do not certify parent-before-child ordering.
structure ParentMap (b : Nat) where
  codes : Tensor.LookupMap b (b + 1)
  code_le : ∀ i : Fin b, (codes.get i).val ≤ i.val

namespace ParentMap

/-- Validate the packed length, code bounds, and parent-before-child ordering.
The second pass uses the stack-safe bounded quantifier from `LookupMap`. -/
def mk? (b : Nat) (table : USizeArray) : Option (ParentMap b) := do
  let codes ← Tensor.LookupMap.mk? b (b + 1) table
  letI := Tensor.decidableForallFin (fun i : Fin b => (codes.get i).val ≤ i.val)
  if h : ∀ i : Fin b, (codes.get i).val ≤ i.val then
    return { codes, code_le := h }
  else
    none

/-- Decoding a nonroot code yields an already-processed parent bone. -/
theorem parent_lt {b : Nat} (parents : ParentMap b) (i : Fin b)
    (h : (parents.codes.get i).val ≠ 0) :
    (parents.codes.get i).val - 1 < i.val := by
  have hle := parents.code_le i
  omega

end ParentMap

/-- Accumulate parent-to-child transforms in bone order using packed matrix views.
Read views are consumed by the product before the working bank is updated. -/
def relativesToAbsolutes {R : Type} {Rs : Nat → Type} {b : Nat}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (parents : ParentMap b) (relatives : R^[b, 4, 4]) : R^[b, 4, 4] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let mut absolutes : R^[b, 4, 4] := 0
  for_all_fast hi : i in 0...b do
    have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
    let code := (parents.codes.get ⟨i, hiLt⟩).val
    let absolute : R^[4, 4] := if hroot : code = 0 then
        (relatives[i, [:, :]]&).toView.extract
      else
        have hpLt : code - 1 < b :=
          Nat.lt_trans (parents.parent_lt ⟨i, hiLt⟩ hroot) hiLt
        Tensor.View.matMul (absolutes[code - 1, [:, :]]&).toView
          (relatives[i, [:, :]]&).toView
    absolutes := ((absolutes[i, [:, :]]&).set absolute.toView.toView).data
  return absolutes

/-- Build a packed square identity matrix with diagonal writes. -/
def identityMatrix {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (n : Nat) : R^[n, n] := Id.run do
  let mut result : R^[n, n] := 0
  let mut i := 0
  while hi : i < n do
    result[(i, i)] := 1
    i := i + 1
  return result

/-- Convert an angle-axis vector to the hand eval's rotation matrix.

The C++ reference returns identity for norms strictly below `1/10000`; at the
cutoff it evaluates Rodrigues' formula. -/
def angleAxisToRotationMatrix {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] (angleAxis : R^[3]) : R^[3, 3] := Id.run do
  let norm := ROps.sqrt (Tensor.dot angleAxis angleAxis)
  if norm < (1 : R) / 10000 then
    return identityMatrix 3
  let x := angleAxis[0] / norm
  let y := angleAxis[1] / norm
  let z := angleAxis[2] / norm
  let s := ROps.sin norm
  let c := ROps.cos norm
  let mut result : R^[3, 3] := 0
  result[(0, 0)] := x * x + (1 - x * x) * c
  result[(0, 1)] := x * y * (1 - c) - z * s
  result[(0, 2)] := x * z * (1 - c) + y * s
  result[(1, 0)] := x * y * (1 - c) + z * s
  result[(1, 1)] := y * y + (1 - y * y) * c
  result[(1, 2)] := y * z * (1 - c) - x * s
  result[(2, 0)] := x * z * (1 - c) - y * s
  result[(2, 1)] := z * y * (1 - c) + x * s
  result[(2, 2)] := z * z + (1 - z * z) * c
  return result

/-- Convert the reference's x-z-y angle ordering to `Rz * Ry * Rx`. -/
def eulerAnglesToRotationMatrix {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] (xzy : R^[3]) : R^[3, 3] := Id.run do
  let tx := xzy[0]
  let ty := xzy[2]
  let tz := xzy[1]
  let sx := ROps.sin tx
  let cx := ROps.cos tx
  let sy := ROps.sin ty
  let cy := ROps.cos ty
  let sz := ROps.sin tz
  let cz := ROps.cos tz
  let mut Rx := identityMatrix 3
  Rx[(1, 1)] := cx
  Rx[(1, 2)] := -sx
  Rx[(2, 1)] := sx
  Rx[(2, 2)] := cx
  let mut Ry := identityMatrix 3
  Ry[(0, 0)] := cy
  Ry[(0, 2)] := sy
  Ry[(2, 0)] := -sy
  Ry[(2, 2)] := cy
  let mut Rz := identityMatrix 3
  Rz[(0, 0)] := cz
  Rz[(0, 1)] := -sz
  Rz[(1, 0)] := sz
  Rz[(1, 1)] := cz
  return (Tensor.matMul (Tensor.matMul Rz Ry) Rx)

/-- Embed a packed 3×3 rotation in the upper-left of a 4×4 identity. -/
def homogeneousRotation {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (rotation : R^[3, 3]) : R^[4, 4] := Id.run do
  let mut result := identityMatrix 4
  let mut i := 0
  while hi : i < 3 do
    let mut j := 0
    while hj : j < 3 do
      result[(i, j)] := rotation[(i, j)]
      j := j + 1
    i := i + 1
  return result

/-- Apply each bone's Euler pose on the right of its base-relative transform. -/
def getPosedRelatives {R : Type} {Rs : Nat → Type} {b : Nat}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (baseRelatives : R^[b, 4, 4]) (pose : R^[b + 3, 3]) : R^[b, 4, 4] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let mut relatives : R^[b, 4, 4] := 0
  for_all_fast hi : i in 0...b do
    have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
    have poseRowLt : i + 3 < b + 3 := by omega
    let angles : R^[3] := (pose[i + 3, :]&).toView.extract
    let base : R^[4, 4] := (baseRelatives[i, [:, :]]&).toView.extract
    let posed := Tensor.matMul base (homogeneousRotation (eulerAnglesToRotationMatrix angles))
    relatives := ((relatives[i, [:, :]]&).set posed.toView.toView).data
  return relatives

/-- Remove each bone's bind transform from its accumulated absolute transform. -/
def getSkinningTransforms {R : Type} {Rs : Nat → Type} {b : Nat}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (absolutes inverseBaseAbsolutes : R^[b, 4, 4]) : R^[b, 4, 4] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let mut transforms : R^[b, 4, 4] := 0
  for_all_fast hi : i in 0...b do
    have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
    let transform := Tensor.View.matMul
      (absolutes[i, [:, :]]&).toView
      (inverseBaseAbsolutes[i, [:, :]]&).toView
    transforms := ((transforms[i, [:, :]]&).set transform.toView.toView).data
  return transforms

/-- Skin packed homogeneous vertices by a dense bone-by-vertex weight matrix.

Only one 4×v transformed-position matrix is live per bone; the output stores
the weighted first three rows without normalizing weights or dividing by w. -/
def linearBlendSkinning {R : Type} {Rs : Nat → Type} {b v : Nat}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (transforms : R^[b, 4, 4]) (basePositions : R^[4, v])
    (weights : R^[b, v]) : R^[3, v] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let mut positions : R^[3, v] := 0
  let mut bone := 0
  while hbone : bone < b do
    -- Keep this single 4×v temporary within the current bone iteration.
    let transformed := Tensor.View.matMul
      (transforms[bone, [:, :]]&).toView basePositions.toView.toView
    let mut vertex := 0
    while hvertex : vertex < v do
      let weight := weights[(bone, vertex)]
      let mut coordinate := 0
      while hcoord : coordinate < 3 do
        positions[(coordinate, vertex)] :=
          positions[(coordinate, vertex)] + transformed[(coordinate, vertex)] * weight
        coordinate := coordinate + 1
      vertex := vertex + 1
    bone := bone + 1
  return positions

/-- The packed inputs needed to assemble the posed hand mesh. -/
structure Model (R : Type) (b v : Nat) {Rs : Nat → Type}
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] where
  parents : ParentMap b
  baseRelatives : R^[b, 4, 4]
  inverseBaseAbsolutes : R^[b, 4, 4]
  basePositions : R^[4, v]
  weights : R^[b, v]
  isMirrored : Bool

/-- Apply global angle-axis rotation, column scale, and then translation. -/
def applyGlobalTransform {R : Type} {Rs : Nat → Type} {b v : Nat}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R]
    (pose : R^[b + 3, 3]) (positions : R^[3, v]) : R^[3, v] := Id.run do
  let mut angleAxis : R^[3] := 0
  let mut i := 0
  while hi : i < 3 do
    angleAxis[i] := pose[(0, i)]
    i := i + 1
  let rotation := angleAxisToRotationMatrix angleAxis
  let mut scaledRotation : R^[3, 3] := 0
  let mut row := 0
  while hrow : row < 3 do
    let mut col := 0
    while hcol : col < 3 do
      -- C++ scales columns: R * diag(pose_params(:, scale-column)).
      scaledRotation[(row, col)] := rotation[(row, col)] * pose[(1, col)]
      col := col + 1
    row := row + 1
  let mut result := Tensor.matMul scaledRotation positions
  let mut vertex := 0
  while hv : vertex < v do
    let mut coordinate := 0
    while hc : coordinate < 3 do
      result[(coordinate, vertex)] := result[(coordinate, vertex)] + pose[(2, coordinate)]
      coordinate := coordinate + 1
    vertex := vertex + 1
  return result

/-- Assemble posed, mirrored, and optionally globally transformed vertex positions. -/
def getSkinnedVertexPositions {R : Type} {Rs : Nat → Type} {b v : Nat}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (model : Model R b v) (pose : R^[b + 3, 3]) (applyGlobal : Bool) : R^[3, v] := Id.run do
  let relatives := getPosedRelatives model.baseRelatives pose
  let absolutes := relativesToAbsolutes model.parents relatives
  let transforms := getSkinningTransforms absolutes model.inverseBaseAbsolutes
  let mut positions := linearBlendSkinning transforms model.basePositions model.weights
  if model.isMirrored then
    let mut vertex := 0
    while hv : vertex < v do
      positions[(0, vertex)] := -positions[(0, vertex)]
      vertex := vertex + 1
  if applyGlobal then
    return applyGlobalTransform pose positions
  return positions

/-- Three packed per-triangle vertex lookup columns. -/
structure Triangles (t v : Nat) where
  vertex0 : Tensor.LookupMap t v
  vertex1 : Tensor.LookupMap t v
  vertex2 : Tensor.LookupMap t v

/-- Simple vertex or barycentric triangle correspondences for the two HT variants. -/
inductive Correspondences (R : Type) {Rs : Nat → Type} (p v : Nat)
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] where
  | simple (vertices : Tensor.LookupMap p v) : Correspondences R p v
  | complicated {t : Nat} (trianglesForObservation : Tensor.LookupMap p t)
      (triangles : Triangles t v) (us : R^[p, 2]) : Correspondences R p v

/-- Compute observation-major residuals from a packed vertex-position bank. -/
def simpleResiduals {R : Type} {Rs : Nat → Type} {p v : Nat}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (positions : R^[3, v]) (correspondences : Tensor.LookupMap p v)
    (points : R^[p, 3]) : R^[p, 3] := Id.run do
  let mut residuals : R^[p, 3] := 0
  let mut observation := 0
  while hobs : observation < p do
    let vertex := correspondences.get ⟨observation, hobs⟩
    let mut coordinate := 0
    while hcoord : coordinate < 3 do
      residuals[(observation, coordinate)] :=
        points[(observation, coordinate)] - positions[(coordinate, vertex.val)]
      coordinate := coordinate + 1
    observation := observation + 1
  return residuals

/-- Interpolate triangle vertices with the reference's unmodified barycentric coefficients. -/
def complicatedResiduals {R : Type} {Rs : Nat → Type} {p v t : Nat}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (positions : R^[3, v]) (triangles : Triangles t v)
    (trianglesForObservation : Tensor.LookupMap p t) (us : R^[p, 2])
    (points : R^[p, 3]) : R^[p, 3] := Id.run do
  let mut residuals : R^[p, 3] := 0
  let mut observation := 0
  while hobs : observation < p do
    let triangle := trianglesForObservation.get ⟨observation, hobs⟩
    let vertex0 := triangles.vertex0.get triangle
    let vertex1 := triangles.vertex1.get triangle
    let vertex2 := triangles.vertex2.get triangle
    let u0 := us[(observation, 0)]
    let u1 := us[(observation, 1)]
    let u2 := 1 - u0 - u1
    let mut coordinate := 0
    while hcoord : coordinate < 3 do
      let predicted := u0 * positions[(coordinate, vertex0.val)] +
        u1 * positions[(coordinate, vertex1.val)] +
        u2 * positions[(coordinate, vertex2.val)]
      residuals[(observation, coordinate)] := points[(observation, coordinate)] - predicted
      coordinate := coordinate + 1
    observation := observation + 1
  return residuals

/-- Decode the 26 hand pose parameters into the transposed pose layout used by
the C++ reference. Rows 0, 1, and 2 are global rotation, unit scale, and
translation; the remaining rows correspond to bones plus the three reserved
leading pose columns. -/
def toPoseParams {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    {b : Nat} (theta : R^[26]) (hb : 21 ≤ b) : R^[b + 3, 3] := Id.run do
  let mut pose : R^[b + 3, 3] := 0
  let mut i := 0
  while hi : i < 3 do
    have htheta : i < 26 := by omega
    have htheta3 : i + 3 < 26 := by omega
    pose[(0, i)] := theta[i]
    pose[(1, i)] := 1
    pose[(2, i)] := theta[i + 3]
    i := i + 1
  let mut f := 0
  while hf : f < 5 do
    have h0 : 6 + 4 * f < 26 := by omega
    have h1 : 7 + 4 * f < 26 := by omega
    have h2 : 8 + 4 * f < 26 := by omega
    have h3 : 9 + 4 * f < 26 := by omega
    let j := 5 + 4 * f
    pose[(j, 0)] := theta[6 + 4 * f]
    pose[(j, 1)] := theta[7 + 4 * f]
    pose[(j + 1, 0)] := theta[8 + 4 * f]
    pose[(j + 2, 0)] := theta[9 + 4 * f]
    f := f + 1
  return pose

/-- Evaluate the simple hand objective as packed observation-major residuals. -/
def objectiveSimple {R : Type} {Rs : Nat → Type} {b v p : Nat}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (theta : R^[26]) (model : Model R b v) (hb : 21 ≤ b)
    (correspondences : Tensor.LookupMap p v) (points : R^[p, 3]) : R^[p, 3] := Id.run do
  let pose := toPoseParams theta hb
  let positions := getSkinnedVertexPositions model pose true
  return simpleResiduals positions correspondences points

/-- Evaluate the complicated hand objective with barycentric triangle samples. -/
def objectiveComplicated {R : Type} {Rs : Nat → Type} {b v p t : Nat}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (theta : R^[26]) (model : Model R b v) (hb : 21 ≤ b)
    (triangles : Triangles t v) (trianglesForObservation : Tensor.LookupMap p t)
    (us : R^[p, 2]) (points : R^[p, 3]) : R^[p, 3] := Id.run do
  let pose := toPoseParams theta hb
  let positions := getSkinnedVertexPositions model pose true
  return complicatedResiduals positions triangles trianglesForObservation us points

/-- Dispatch to simple vertex correspondences or complicated barycentric correspondences. -/
def objective {R : Type} {Rs : Nat → Type} {b v p : Nat}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (theta : R^[26]) (model : Model R b v) (hb : 21 ≤ b)
    (correspondences : Correspondences R p v) (points : R^[p, 3]) : R^[p, 3] :=
  match correspondences with
  | .simple vertices => objectiveSimple theta model hb vertices points
  | .complicated trianglesForObservation triangles us =>
      objectiveComplicated theta model hb triangles trianglesForObservation us points

def checkMatrix4 (name : String) (tolerance : Float)
    (actual expected : Float^[4, 4]) : IO Unit := do
  let mut i := 0
  while hi : i < 4 do
    let mut j := 0
    while hj : j < 4 do
      checkApprox s!"{name}[{i},{j}]" tolerance actual[(i, j)] expected[(i, j)]
      j := j + 1
    i := i + 1

def checkTransformBank {b : Nat} (name : String) (tolerance : Float)
    (actual expected : Float^[b, 4, 4]) : IO Unit := do
  let mut bone := 0
  while hb : bone < b do
    let mut i := 0
    while hi : i < 4 do
      let mut j := 0
      while hj : j < 4 do
        checkApprox s!"{name}[{bone},{i},{j}]" tolerance
          actual[(bone, i, j)] expected[(bone, i, j)]
        j := j + 1
      i := i + 1
    bone := bone + 1

def checkResidualMatrix {p : Nat} (name : String) (tolerance : Float)
    (actual expected : Float^[p, 3]) : IO Unit := do
  let mut observation := 0
  while ho : observation < p do
    let mut coordinate := 0
    while hc : coordinate < 3 do
      checkApprox s!"{name}[{observation},{coordinate}]" tolerance
        actual[(observation, coordinate)] expected[(observation, coordinate)]
      coordinate := coordinate + 1
    observation := observation + 1

def checkedParentMap {b : Nat} (table : USizeArray) : IO (ParentMap b) :=
  match ParentMap.mk? b table with
  | some parents => pure parents
  | none => throw <| IO.userError "invalid packed GradBench parent map"

def checkedLookupMap {m n : Nat} (table : USizeArray) : IO (Tensor.LookupMap m n) :=
  match Tensor.LookupMap.mk? m n table with
  | some map => pure map
  | none => throw <| IO.userError "invalid packed GradBench lookup map"

def runSkinning : IO Unit := do
  let absolutes : Float^[2, 4, 4] := ⊞[
    [[1.0, 2.0, 0.0, 3.0], [0.0, 1.0, 1.0, 4.0],
      [2.0, 0.0, 1.0, -1.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 1.0, 0.0, -2.0], [1.0, 0.0, 2.0, 1.0],
      [0.0, -1.0, 1.0, 2.0], [0.0, 0.0, 0.0, 1.0]]]
  let inverseBaseAbsolutes : Float^[2, 4, 4] := ⊞[
    [[1.0, 0.5, 0.0, 2.0], [0.0, 2.0, 0.0, -1.0],
      [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]],
    [[2.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 3.0],
      [1.0, 0.0, 1.0, -2.0], [0.0, 0.0, 0.0, 1.0]]]
  -- Independent scalar matrix multiplication references, including translation.
  let expectedTransforms : Float^[2, 4, 4] := ⊞[
    [[1.0, 4.5, 0.0, 3.0], [0.0, 2.0, 1.0, 6.0],
      [2.0, 1.0, 1.0, 6.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 1.0, 0.0, 1.0], [4.0, 0.0, 3.0, -2.0],
      [1.0, -1.0, 1.0, -3.0], [0.0, 0.0, 0.0, 1.0]]]
  let transforms := getSkinningTransforms absolutes inverseBaseAbsolutes
  checkTransformBank "absolute times inverse bind transform" 0.0
    transforms expectedTransforms

  let basePositions : Float^[4, 4] := ⊞[
    [1.0, -2.0, 0.5, 2.0], [2.0, 0.5, -1.0, 1.0],
    [-1.0, 3.0, 4.0, -3.0], [1.0, 2.0, 0.5, 1.5]]
  -- Vertex 0 has one influence, vertex 1 has mixed weights summing to one,
  -- vertex 2 has zero total weight, and vertex 3 sums to 1.5. The last row
  -- also ensures no homogeneous-coordinate division is performed.
  let weights : Float^[2, 4] := ⊞[[1.0, 0.25, 0.0, 0.8], [0.0, 0.75, 0.0, 0.7]]
  -- Independent Python matrix products followed by per-coordinate weighted sums.
  let expectedPositions : Float^[3, 4] := ⊞[
    [13.0, 3.4375, 0.0, 10.55],
    [9.0, 1.75, 0.0, 3.6],
    [9.0, -1.25, 0.0, 4.25]]
  let positions := linearBlendSkinning transforms basePositions weights
  let mut coordinate := 0
  while hc : coordinate < 3 do
    let mut vertex := 0
    while hv : vertex < 4 do
      checkApprox s!"skinned position [{coordinate},{vertex}]" 1e-12
        positions[(coordinate, vertex)] expectedPositions[(coordinate, vertex)]
      vertex := vertex + 1
    coordinate := coordinate + 1

def runMeshPipeline : IO Unit := do
  let pose : Float^[4, 3] := ⊞[
    [0.0, 0.0, 1.5707963267948966], [2.0, 3.0, 4.0],
    [5.0, -2.0, 1.0], [0.0, 0.0, 0.0]]
  let points : Float^[3, 2] := ⊞[[1.0, -1.0], [2.0, 0.5], [3.0, 2.0]]
  -- This direct helper reference distinguishes scale-column placement and
  -- translation after rotation: Rz90 * diag(2,3,4) * points + (5,-2,1).
  let globalExpected : Float^[3, 2] := ⊞[[-1.0, 3.5], [0.0, -4.0], [13.0, 9.0]]
  let globalActual := applyGlobalTransform pose points
  let mut coordinate := 0
  while hc : coordinate < 3 do
    let mut vertex := 0
    while hv : vertex < 2 do
      checkApprox s!"nonuniform global transform [{coordinate},{vertex}]" 1e-12
        globalActual[(coordinate, vertex)] globalExpected[(coordinate, vertex)]
      vertex := vertex + 1
    coordinate := coordinate + 1

  let parents ← checkedParentMap (b := 1) (USizeArray.mk #[0])
  let model : Model Float 1 2 := {
    parents
    baseRelatives := ⊞[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]]
    inverseBaseAbsolutes := ⊞[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]]
    basePositions := ⊞[[1.0, -2.0], [2.0, 0.5], [3.0, 1.0], [1.0, 1.0]]
    weights := ⊞[[1.0, 1.0]]
    isMirrored := true
  }
  -- The C++ reference mirrors the x row before optional global rotation and
  -- translation. (The inspected PyTorch implementation ignores this flag.)
  let mirroredExpected : Float^[3, 2] := ⊞[[-1.0, 2.0], [2.0, 0.5], [3.0, 1.0]]
  let mirrored := getSkinnedVertexPositions model pose false
  let mut row := 0
  while hr : row < 3 do
    let mut col := 0
    while hcol : col < 2 do
      checkApprox s!"mirrored without global transform [{row},{col}]" 1e-12
        mirrored[(row, col)] mirroredExpected[(row, col)]
      col := col + 1
    row := row + 1
  -- Mirroring first gives [(-1,2,3), (2,.5,1)]; then apply the nonuniform
  -- scale, rotate, and translate.
  let mirroredGlobalExpected : Float^[3, 2] :=
    ⊞[[-1.0, 3.5], [-4.0, 2.0], [13.0, 5.0]]
  let mirroredGlobal := getSkinnedVertexPositions model pose true
  let mut globalRow := 0
  while hgr : globalRow < 3 do
    let mut globalCol := 0
    while hgc : globalCol < 2 do
      checkApprox s!"mirrored with global transform [{globalRow},{globalCol}]" 1e-12
        mirroredGlobal[(globalRow, globalCol)] mirroredGlobalExpected[(globalRow, globalCol)]
      globalCol := globalCol + 1
    globalRow := globalRow + 1

def runSimpleObjective : IO Unit := do
  let vertices : Float^[3, 3] := ⊞[
    [1.0, -4.0, 7.0], [2.0, 5.0, -8.0], [3.0, -6.0, 9.0]]
  let lookup : Tensor.LookupMap 4 3 ← checkedLookupMap
    (USizeArray.mk #[2, 0, 2, 1])
  let points : Float^[4, 3] := ⊞[
    [8.0, -7.0, 11.0], [0.0, 4.0, 1.0],
    [5.0, -10.0, 8.0], [-5.0, 8.0, -4.0]]
  let expected : Float^[4, 3] := ⊞[
    [1.0, 1.0, 2.0], [-1.0, 2.0, -2.0],
    [-2.0, -2.0, -1.0], [-1.0, 3.0, 2.0]]
  let residuals := simpleResiduals vertices lookup points
  let mut observation := 0
  while ho : observation < 4 do
    let mut coordinate := 0
    while hc : coordinate < 3 do
      checkApprox s!"repeated correspondence residual [{observation},{coordinate}]" 0.0
        residuals[(observation, coordinate)] expected[(observation, coordinate)]
      coordinate := coordinate + 1
    observation := observation + 1

  -- Standard 22-bone end-to-end fixture. Bone 2 receives the nonzero thumb
  -- Euler parameter; all other bones are roots with identity bind transforms.
  let parents ← checkedParentMap (b := 22) (USizeArray.mk
    #[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
  let mut baseRelatives : Float^[22, 4, 4] := 0
  let mut inverseBaseAbsolutes : Float^[22, 4, 4] := 0
  let mut bone := 0
  while hb : bone < 22 do
    let mut diagonal := 0
    while hd : diagonal < 4 do
      baseRelatives[(bone, diagonal, diagonal)] := 1
      inverseBaseAbsolutes[(bone, diagonal, diagonal)] := 1
      diagonal := diagonal + 1
    bone := bone + 1
  let mut weights : Float^[22, 3] := 0
  weights[(0, 0)] := 1.0
  weights[(2, 1)] := 1.0
  weights[(0, 2)] := 0.25
  weights[(2, 2)] := 0.75
  let model : Model Float 22 3 := {
    parents
    baseRelatives
    inverseBaseAbsolutes
    basePositions := ⊞[
      [1.0, -2.0, 3.0], [2.0, 1.0, -1.0],
      [3.0, 4.0, 2.0], [1.0, 1.0, 1.0]]
    weights
    isMirrored := false
  }
  let theta : Float^[26] := ⊞[
    0.0, 0.0, 1.5707963267948966, 10.0, -2.0, 1.0,
    1.5707963267948966, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  let endToEndMap : Tensor.LookupMap 4 3 ← checkedLookupMap
    (USizeArray.mk #[2, 0, 2, 1])
  let observations : Float^[4, 3] := ⊞[
    [10.0, 2.0, 1.0], [9.0, -3.0, 5.0],
    [13.0, 0.0, 0.0], [12.0, -5.0, 0.0]]
  -- Independent hand calculation: bone 2 applies Rx(π/2), the global pose
  -- applies Rz(π/2) then translation (10,-2,1), and residuals are data - mesh.
  let expectedObjective : Float^[4, 3] := ⊞[
    [-1.75, 1.0, 0.25], [1.0, -2.0, 1.0],
    [1.25, -1.0, -0.75], [-2.0, -1.0, -2.0]]
  let actualObjective := objectiveSimple theta model (by omega) endToEndMap observations
  checkResidualMatrix "22-bone simple objective" 1e-12 actualObjective expectedObjective
  let simpleDispatch := objective theta model (by omega)
    (Correspondences.simple endToEndMap) observations
  checkResidualMatrix "simple objective dispatch" 1e-12 simpleDispatch expectedObjective

  let vertex0 ← checkedLookupMap (USizeArray.mk #[2, 1])
  let vertex1 ← checkedLookupMap (USizeArray.mk #[0, 2])
  let vertex2 ← checkedLookupMap (USizeArray.mk #[1, 0])
  let triangles : Triangles 2 3 := { vertex0, vertex1, vertex2 }
  let triangleLookup : Tensor.LookupMap 5 2 ← checkedLookupMap
    (USizeArray.mk #[1, 0, 1, 0, 1])
  let us : Float^[5, 2] := ⊞[
    [1.0, 0.0], [0.0, 1.0], [0.0, 0.0],
    [0.3333333333333333, 0.3333333333333333], [1.5, 0.5]]
  let trianglePoints : Float^[5, 3] := ⊞[
    [0.0, 0.0, 0.0], [10.0, 0.0, 4.0], [2.0, 3.0, 1.0],
    [5.0, 2.0, 0.0], [-3.0, 1.0, 7.0]]
  -- Independent barycentric arithmetic on the hand-calculated posed mesh
  -- [v0=(8,-1,4), v1=(14,-4,2), v2=(11.75,1,.75)]. The three corners,
  -- interior point, and out-of-simplex coefficients distinguish all weights.
  let meshPositions : Float^[3, 3] := ⊞[
    [8.0, 14.0, 11.75], [-1.0, -4.0, 1.0], [4.0, 2.0, 0.75]]
  let expectedComplicated : Float^[5, 3] := ⊞[
    [-14.0, 4.0, -2.0], [2.0, 1.0, 0.0], [-6.0, 4.0, -3.0],
    [-6.25, 3.3333333333333335, -2.25], [-21.875, 5.5, 7.625]]
  checkResidualMatrix "barycentric helper" 1e-12
    (complicatedResiduals meshPositions triangles triangleLookup us trianglePoints)
    expectedComplicated
  let complicated := objectiveComplicated theta model (by omega)
    triangles triangleLookup us trianglePoints
  checkResidualMatrix "22-bone complicated objective" 1e-12
    complicated expectedComplicated
  let complicatedDispatch := objective theta model (by omega)
    (Correspondences.complicated triangleLookup triangles us) trianglePoints
  checkResidualMatrix "complicated objective dispatch" 1e-12
    complicatedDispatch expectedComplicated

def runGoldenObjectives : IO Unit := do
  -- Independent Python reference fixture: 22 bones in the standard wrist,
  -- five four-joint finger chains, forearm order. Each bind-relative is a
  -- nonidentity translation, including the wrist's z offset; inverse binds
  -- cancel their accumulated rest translations. The Python calculation
  -- implements the C++ Rz*Ry*Rx pose, parent accumulation, skinning,
  -- mirror-before-global, and both residual conventions. Expected residuals
  -- below were
  -- frozen from that calculation; tolerance is 1e-10 for Float64 arithmetic.
  let parents ← checkedParentMap (b := 22) (USizeArray.mk #[
    0, 1, 2, 3, 4, 1, 6, 7, 8, 1, 10, 11, 12, 1, 14, 15, 16, 1, 18, 19, 20, 0])
  let mut baseRelatives : Float^[22, 4, 4] := 0
  let mut inverseBaseAbsolutes : Float^[22, 4, 4] := 0
  let mut absoluteX : Float^[22] := 0
  let mut absoluteY : Float^[22] := 0
  let mut absoluteZ : Float^[22] := 0
  let mut bone := 0
  while hb : bone < 22 do
    let x := (0.12 : Float) * bone.toFloat
    let y := (-0.035 : Float) * bone.toFloat
    let z := if bone % 3 == 0 then -0.02 else if bone % 3 == 1 then 0.0 else 0.02
    let mut diag := 0
    while hd : diag < 4 do
      baseRelatives[(bone, diag, diag)] := 1
      inverseBaseAbsolutes[(bone, diag, diag)] := 1
      diag := diag + 1
    baseRelatives[(bone, 0, 3)] := x
    baseRelatives[(bone, 1, 3)] := y
    baseRelatives[(bone, 2, 3)] := z
    let code := (parents.codes.get ⟨bone, hb⟩).val
    let (ax, ay, az) := if code == 0 then (0.0, 0.0, 0.0) else
      let p := code - 1
      (absoluteX[p]!, absoluteY[p]!, absoluteZ[p]!)
    absoluteX[bone] := x + ax
    absoluteY[bone] := y + ay
    absoluteZ[bone] := z + az
    inverseBaseAbsolutes[(bone, 0, 3)] := -absoluteX[bone]
    inverseBaseAbsolutes[(bone, 1, 3)] := -absoluteY[bone]
    inverseBaseAbsolutes[(bone, 2, 3)] := -absoluteZ[bone]
    bone := bone + 1
  let mut weights : Float^[22, 4] := 0
  weights[(2, 0)] := 0.65
  weights[(3, 0)] := 0.35
  weights[(6, 1)] := 0.2
  weights[(7, 1)] := 0.5
  weights[(10, 1)] := 0.3
  weights[(11, 2)] := 0.4
  weights[(12, 2)] := 0.35
  weights[(15, 2)] := 0.25
  weights[(18, 3)] := 0.55
  weights[(19, 3)] := 0.45
  let model : Model Float 22 4 := {
    parents
    baseRelatives
    inverseBaseAbsolutes
    basePositions := ⊞[
      [0.4, -0.3, 0.8, 1.1], [0.2, 1.0, -0.6, 0.5],
      [-0.7, 0.25, 1.2, -0.4], [1.0, 1.0, 1.0, 1.0]]
    weights
    isMirrored := true
  }
  let theta : Float^[26] := ⊞[
    0.18, -0.11, 0.23, 0.35, -0.22, 0.17,
    0.12, -0.08, 0.16, -0.05,
    -0.09, 0.14, 0.07, 0.11,
    0.05, 0.06, -0.13, 0.08,
    -0.07, -0.04, 0.09, -0.12,
    0.10, -0.03, -0.06, 0.04]
  let points : Float^[4, 3] := ⊞[
    [0.1, 0.2, -0.3], [1.2, -0.7, 0.4],
    [-0.5, 0.9, 1.3], [0.8, 0.1, -0.2]]
  let simpleMap ← checkedLookupMap (USizeArray.mk #[3, 0, 2, 1])
  let expectedSimple : Float^[4, 3] := ⊞[
    [0.9865257037285668, 0.024841042854673118, -0.13821510989620525],
    [1.2874486445928206, -0.8020474195705125, 0.8493748800086447],
    [-0.11470741842982235, 2.1046511006029482, 0.1650557812719191],
    [0.21839545276647798, -0.4852073159685365, -0.7968547588433603]]
  let actualSimple := objectiveSimple theta model (by omega) simpleMap points
  checkResidualMatrix "22-bone mirrored simple golden objective" 1e-10
    actualSimple expectedSimple

  let vertex0 ← checkedLookupMap (USizeArray.mk #[0, 1, 3])
  let vertex1 ← checkedLookupMap (USizeArray.mk #[2, 0, 1])
  let vertex2 ← checkedLookupMap (USizeArray.mk #[3, 2, 0])
  let triangles : Triangles 3 4 := { vertex0, vertex1, vertex2 }
  let triangleMap ← checkedLookupMap (USizeArray.mk #[2, 0, 1, 2])
  let us : Float^[4, 2] := ⊞[
    [0.2, 0.3], [0.1, 0.6], [0.45, 0.15], [0.7, 0.2]]
  let expectedComplicated : Float^[4, 3] := ⊞[
    [0.14654809887206713, -0.061617696004882594, -0.22201200962792678],
    [1.7058781245199586, -0.039961768738880354, -0.18749357620484564],
    [-0.5944877169380908, 1.103210035119761, 0.6448439030305522],
    [1.3129919476225744, -0.14985747515248737, -0.16118404069515127]]
  checkResidualMatrix "22-bone mirrored complicated golden objective" 1e-10
    (objectiveComplicated theta model (by omega) triangles triangleMap us points)
    expectedComplicated

  let noObservations : Tensor.LookupMap 0 4 ← checkedLookupMap (USizeArray.mk #[])
  let noPoints : Float^[0, 3] := 0
  let emptyOutput : Float^[0, 3] :=
    objectiveSimple theta model (by omega) noObservations noPoints
  check "simple objective empty result is typed and empty"
    (emptyOutput.data.data.size == 0)
  let noTriangleObservations : Tensor.LookupMap 0 3 ←
    checkedLookupMap (USizeArray.mk #[])
  let noUs : Float^[0, 2] := 0
  let emptyComplicated : Float^[0, 3] := objectiveComplicated theta model (by omega)
    triangles noTriangleObservations noUs noPoints
  let emptyDispatched : Float^[0, 3] := objective theta model (by omega)
    (Correspondences.complicated noTriangleObservations triangles noUs) noPoints
  check "complicated objective empty result is typed and empty"
    (emptyComplicated.data.data.size == 0 && emptyDispatched.data.data.size == 0)

def runHierarchy : IO Unit := do
  -- Reference parents [-1, 0, -1, 0, 1, 2]: bone 0 branches to 1 and 3,
  -- bone 4 is a grandchild, and the second root (2) has distant child 5.
  let table := USizeArray.mk #[0, 1, 0, 1, 2, 3]
  let parents : ParentMap 6 ← checkedParentMap table
  let mut i := 0
  while hi : i < 6 do
    check s!"validated parent code [{i}]"
      ((parents.codes.get ⟨i, hi⟩).val == (table.get! i).toNat)
    i := i + 1
  -- Exact quarter-turn rotations and translations; multiplication order matters.
  let relatives : Float^[6, 4, 4] := ⊞[
    [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0],
      [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]],
    [[1.0, 0.0, 0.0, 4.0], [0.0, 0.0, -1.0, -1.0],
      [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, -2.0], [0.0, 1.0, 0.0, 5.0],
      [-1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, 2.0], [0.0, 1.0, 0.0, 3.0],
      [-1.0, 0.0, 0.0, -4.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 1.0, 0.0, -1.0], [-1.0, 0.0, 0.0, 2.0],
      [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
    [[1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, -2.0],
      [0.0, -1.0, 0.0, 4.0], [0.0, 0.0, 0.0, 1.0]]]
  -- Independent Python integer matrix multiplication on explicit root paths:
  -- [r0, r0*r1, r2, r0*r3, (r0*r1)*r4, r2*r5]. No hierarchy loop is reused.
  let expected : Float^[6, 4, 4] := ⊞[
    [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0],
      [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, 2.0], [1.0, 0.0, 0.0, 6.0],
      [0.0, 1.0, 0.0, 5.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, -2.0], [0.0, 1.0, 0.0, 5.0],
      [-1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, -1.0, 0.0, -2.0], [0.0, 0.0, 1.0, 4.0],
      [-1.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, 0.0, 1.0, 3.0], [0.0, 1.0, 0.0, 5.0],
      [-1.0, 0.0, 0.0, 7.0], [0.0, 0.0, 0.0, 1.0]],
    [[0.0, -1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0],
      [-1.0, 0.0, 0.0, -2.0], [0.0, 0.0, 0.0, 1.0]]]
  checkTransformBank "branching hierarchy Python path products" 0.0
    (relativesToAbsolutes parents relatives) expected

  -- Codes 2 and 3 at bone 1 are valid LookupMap entries, but name self and
  -- a forward parent respectively. Code 7 lies outside the lookup codomain.
  check "reject self parent"
    (ParentMap.mk? 6 (USizeArray.mk #[0, 2, 0, 1, 2, 3])).isNone
  check "reject forward parent"
    (ParentMap.mk? 6 (USizeArray.mk #[0, 3, 0, 1, 2, 3])).isNone
  check "reject out-of-range parent"
    (ParentMap.mk? 6 (USizeArray.mk #[0, 7, 0, 1, 2, 3])).isNone
  check "first bone must be a root"
    (ParentMap.mk? 6 (USizeArray.mk #[1, 1, 0, 1, 2, 3])).isNone
  check "reject last bone self code at lookup boundary"
    (ParentMap.mk? 6 (USizeArray.mk #[0, 1, 0, 1, 2, 6])).isNone
  check "reject short parent table"
    (ParentMap.mk? 6 (USizeArray.mk #[0, 1, 0, 1, 2])).isNone
  check "reject long parent table"
    (ParentMap.mk? 6 (USizeArray.mk #[0, 1, 0, 1, 2, 3, 0])).isNone

  let emptyParents : ParentMap 0 ← checkedParentMap (USizeArray.mk #[])
  let emptyAbsolutes := relativesToAbsolutes emptyParents (0 : Float^[0, 4, 4])
  check "empty hierarchy returns an empty packed bank" (emptyAbsolutes.data.data.size == 0)

def run : IO Unit := do
  runHierarchy
  runSkinning
  runMeshPipeline
  runSimpleObjective
  runGoldenObjectives
  let theta : Float^[26] := ⊞[
    10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
    25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0]
  let pose := toPoseParams theta (b := 22) (by omega)
  -- Independent expected layout: every destination and gap is listed by row,
  -- without reusing the decoder's finger-block index arithmetic.
  let expected : Float^[25, 3] := ⊞[
    [10.0, 11.0, 12.0], [1.0, 1.0, 1.0], [13.0, 14.0, 15.0],
    [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
    [16.0, 17.0, 0.0], [18.0, 0.0, 0.0], [19.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [20.0, 21.0, 0.0], [22.0, 0.0, 0.0], [23.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [24.0, 25.0, 0.0], [26.0, 0.0, 0.0], [27.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [28.0, 29.0, 0.0], [30.0, 0.0, 0.0], [31.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [32.0, 33.0, 0.0], [34.0, 0.0, 0.0], [35.0, 0.0, 0.0],
    [0.0, 0.0, 0.0]]
  let mut rowIndex := 0
  while hrow : rowIndex < 25 do
    let mut colIndex := 0
    while hcol : colIndex < 3 do
      checkApprox s!"pose parameter [{rowIndex},{colIndex}]" 0.0
        pose[(rowIndex, colIndex)] expected[(rowIndex, colIndex)]
      colIndex := colIndex + 1
    rowIndex := rowIndex + 1

  let zero : Float^[3] := ⊞[0.0, 0.0, 0.0]
  let identity : Float^[3, 3] := ⊞[
    [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
  checkRotationMatrix "zero angle-axis" 1e-12
    (angleAxisToRotationMatrix zero) identity
  let belowCutoff : Float^[3] := ⊞[0.00005, 0.0, 0.0]
  checkRotationMatrix "strictly below cutoff" 1e-12
    (angleAxisToRotationMatrix belowCutoff) identity

  -- Python math double-precision Rodrigues reference at the strict boundary.
  let atCutoff : Float^[3] := ⊞[0.0001, 0.0, 0.0]
  let atCutoffExpected : Float^[3, 3] := ⊞[
    [1.0, 0.0, 0.0],
    [0.0, 0.999999995, -0.00009999999983333334],
    [0.0, 0.00009999999983333334, 0.999999995]]
  checkRotationMatrix "at cutoff uses Rodrigues" 1e-12
    (angleAxisToRotationMatrix atCutoff) atCutoffExpected

  let aboveCutoff : Float^[3] := ⊞[0.0002, 0.0, 0.0]
  let aboveCutoffExpected : Float^[3, 3] := ⊞[
    [1.0, 0.0, 0.0],
    [0.0, 0.9999999800000001, -0.0001999999986666667],
    [0.0, 0.0001999999986666667, 0.9999999800000001]]
  checkRotationMatrix "above cutoff uses Rodrigues" 1e-12
    (angleAxisToRotationMatrix aboveCutoff) aboveCutoffExpected

  let quarterTurn : Float^[3] := ⊞[0.0, 0.0, 1.5707963267948966]
  let quarterTurnExpected : Float^[3, 3] := ⊞[
    [0.00000000000000006123233995736766, -1.0, 0.0],
    [1.0, 0.00000000000000006123233995736766, 0.0],
    [0.0, 0.0, 1.0]]
  checkRotationMatrix "right-handed z quarter-turn" 1e-12
    (angleAxisToRotationMatrix quarterTurn) quarterTurnExpected

  let general : Float^[3] := ⊞[0.3, -0.4, 0.7]
  -- Independent Python math double-precision evaluation of the C++ formula.
  let generalExpected : Float^[3, 3] := ⊞[
    [0.6945537847716929, -0.673195363964368, -0.2537775443103645],
    [0.560415222956993, 0.7274479925655106, -0.3959219569441338],
    [0.4511427910732705, 0.13276829459359238, 0.8825206864506511]]
  checkRotationMatrix "non-axis-aligned Python math reference" 1e-12
    (angleAxisToRotationMatrix general) generalExpected

  let euler : Float^[3] := ⊞[0.3, -0.4, 0.7]
  -- Independent Python math evaluation of Rz(xzy[1]) * Ry(xzy[2]) * Rx(xzy[0]).
  let eulerExpected : Float^[3, 3] := ⊞[
    [0.7044663052755917, 0.5473765398265711, 0.4517810845739858],
    [-0.2978435767000479, 0.8057859677047325, -0.5118575759609993],
    [-0.644217687237691, 0.22602632124962302, 0.7306816499355124]]
  checkRotationMatrix "Euler xzy order Python math reference" 1e-12
    (eulerAnglesToRotationMatrix euler) eulerExpected

  let homogeneousExpected : Float^[4, 4] := ⊞[
    [0.7044663052755917, 0.5473765398265711, 0.4517810845739858, 0.0],
    [-0.2978435767000479, 0.8057859677047325, -0.5118575759609993, 0.0],
    [-0.644217687237691, 0.22602632124962302, 0.7306816499355124, 0.0],
    [0.0, 0.0, 0.0, 1.0]]
  checkMatrix4 "homogeneous rotation embedding" 1e-12
    (homogeneousRotation eulerExpected) homogeneousExpected

  let baseRelatives : Float^[2, 4, 4] := ⊞[
    [[1.2, 0.3, -0.2, 4.0], [0.1, 0.9, 0.5, -2.0],
      [0.4, -0.6, 1.1, 3.0], [0.0, 0.0, 0.0, 1.0]],
    [[-0.7, 0.2, 0.8, -1.0], [0.5, 1.3, -0.4, 2.5],
      [0.9, 0.1, 1.1, -0.5], [0.0, 0.0, 0.0, 1.0]]]
  let poseBank : Float^[5, 3] := ⊞[
    [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
    [0.3, -0.4, 0.7], [-0.2, 0.5, -0.6]]
  -- Independent Python math matrix products baseRelative * homogeneousRotation.
  let expectedRelatives : Float^[2, 4, 4] := ⊞[
    [[0.8848500307682339, 0.8533823738533804, 0.24244369871338062, 4.0],
      [-0.5197214321213295, 0.892958185541728, -0.050152884939744596, -2.0],
      [-0.24814678783119473, -0.015892011317625715, 1.2915767943352576, 3.0],
      [0.0, 0.0, 0.0, 1.0]],
    [[0.02384127271122799, 0.3115958556805072, 1.0355383220519854, -1.0],
      [0.6506861455373814, 1.0679063308282892, -0.7322455930782831, 2.5],
      [1.3125455469218907, -0.4232605879164155, 0.3578752044668158, -0.5],
      [0.0, 0.0, 0.0, 1.0]]]
  checkTransformBank "posed relatives preserve bone slices and right multiply" 1e-12
    (getPosedRelatives baseRelatives poseBank) expectedRelatives

where
  checkRotationMatrix (name : String) (tolerance : Float)
      (actual expected : Float^[3, 3]) : IO Unit := do
    let mut i := 0
    while hi : i < 3 do
      let mut j := 0
      while hj : j < 3 do
        checkApprox s!"{name}[{i},{j}]" tolerance actual[(i, j)] expected[(i, j)]
        j := j + 1
      i := i + 1

end NumLean.Tests.GradBench.Ht
