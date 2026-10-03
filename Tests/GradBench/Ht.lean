module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Ht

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

def run : IO Unit := do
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
