module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Det

/-- Delete row zero and column `column` from a packed row-major square matrix. -/
def minorZeroRow {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (m : Nat) (A : R^[m, m]) (column : Fin m) : R^[m - 1, m - 1] := Id.run do
  let mut minor : R^[m - 1, m - 1] := 0
  for_all_fast hrow : row in 0...(m - 1) do
    have hrowLt : row < m - 1 := by simpa only [Std.Rco.mem_iff, Nat.zero_le, true_and] using hrow
    for_all_fast hcol : col in 0...(m - 1) do
      have hcolLt : col < m - 1 := by simpa only [Std.Rco.mem_iff, Nat.zero_le, true_and] using hcol
      let sourceColumn := if column.val ≤ col then col + 1 else col
      have hsourceRow : row + 1 < m := by omega
      have hsourceColumn : sourceColumn < m := by
        simp only [sourceColumn]
        split <;> omega
      minor[(row, col)] := A[row + 1, sourceColumn]
  return minor

/-- Compute a determinant by recursively expanding along row zero. -/
def detByMinor {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (m : Nat) (A : R^[m, m]) : R :=
  if hm : m = 0 then
    Batteries.panicWith (0 : R) "det.primal requires ell > 0"
  else if hm1 : m = 1 then
    A[0, 0]
  else Id.run do
    let mut result : R := 0
    for_all_fast hcolumn : column in 0...m do
      have hcolumnLt : column < m := by simpa only [Std.Rco.mem_iff, Nat.zero_le, true_and] using hcolumn
      let term := A[0, column] * detByMinor (m - 1) (minorZeroRow m A ⟨column, hcolumnLt⟩)
      if column % 2 = 0 then
        result := result + term
      else
        result := result - term
    return result
termination_by m
decreasing_by omega

/-- The GradBench determinant primal, for a packed row-major `ell × ell` matrix. -/
def primal {R : Type} {Rs : Nat → Type}
    [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (ell : Nat) (A : R^[ell, ell]) : R :=
  detByMinor ell A

def run : IO Unit := do
  let A : Float^[3, 3] := ⊞[[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [1.0, 0.0, 6.0]]
  -- Independent hand calculation: 1*(24) - 2*(-5) + 3*(-4) = 22.
  checkApprox "primal([[1,2,3],[0,4,5],[1,0,6]])" 1e-12 (primal 3 A) 22.0

end NumLean.Tests.GradBench.Det
