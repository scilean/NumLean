module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Det

-- GAP(G4): indexed tensor syntax on these dependent row-major indices exceeds Lean's heartbeat limit.
/-- Delete row zero and column `column` from a packed row-major square matrix. -/
def minorZeroRow {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (m : Nat) (A : R^[m * m]) (column : Fin m) : R^[(m - 1) * (m - 1)] := Id.run do
  let mut minor : R^[(m - 1) * (m - 1)] := Tensor.replicate 0
  let mut row := 0
  while hrow : row < m - 1 do
    let mut col := 0
    while hcolumn : col < m - 1 do
      let sourceColumn := if column.val ≤ col then col + 1 else col
      have hsourceRow : row + 1 < m := by omega
      have hsourceColumn : sourceColumn < m := by
        simp only [sourceColumn]
        split <;> omega
      minor := Tensor.set minor
        ⟨row * (m - 1) + col, TBounds.row_lt hrow hcolumn⟩
        (Tensor.get A ⟨(row + 1) * m + sourceColumn,
          TBounds.row_lt hsourceRow hsourceColumn⟩)
      col := col + 1
    row := row + 1
  return minor

/-- Compute a determinant by recursively expanding along row zero. -/
def detByMinor {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (m : Nat) (A : R^[m * m]) : R :=
  if hm : m = 0 then
    Batteries.panicWith (0 : R) "det.primal requires ell > 0"
  else if hm1 : m = 1 then
    A[0]
  else Id.run do
    let mut result : R := 0
    let mut column := 0
    while hcolumn : column < m do
      let entry : Fin (m * m) := ⟨column, by
        simpa using (TBounds.row_lt (i := 0) (nI := m) (nJ := m) (by omega) hcolumn)⟩
      let term := A[entry] * detByMinor (m - 1) (minorZeroRow m A ⟨column, hcolumn⟩)
      if column % 2 = 0 then
        result := result + term
      else
        result := result - term
      column := column + 1
    return result
termination_by m
decreasing_by omega

/-- The GradBench determinant primal, for a packed row-major `ell × ell` matrix. -/
def primal {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (ell : Nat) (A : R^[ell * ell]) : R :=
  detByMinor ell A

def run : IO Unit := do
  let A : Float^[3 * 3] := ⊞[1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 1.0, 0.0, 6.0]
  -- Independent hand calculation: 1*(24) - 2*(-5) + 3*(-4) = 22.
  checkApprox "primal([[1,2,3],[0,4,5],[1,0,6]])" 1e-12 (primal 3 A) 22.0

end NumLean.Tests.GradBench.Det
