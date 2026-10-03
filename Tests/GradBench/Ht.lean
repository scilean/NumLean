module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Ht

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

end NumLean.Tests.GradBench.Ht
