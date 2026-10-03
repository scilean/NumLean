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

def run : IO Unit := do
  let e₀ : Float^[3] := ⊞[1.0, 0.0, 0.0]
  let e₁ : Float^[3] := ⊞[0.0, 1.0, 0.0]
  let e₂ : Float^[3] := ⊞[0.0, 0.0, 1.0]
  checkVectorApprox "e₀ × e₁ = e₂" 1e-12 (cross3 e₀ e₁) e₂
  let a : Float^[3] := ⊞[1.0, 2.0, 3.0]
  let b : Float^[3] := ⊞[4.0, -5.0, 6.0]
  let expected : Float^[3] := ⊞[27.0, 6.0, -13.0]
  checkVectorApprox "[1,2,3] × [4,-5,6]" 1e-12 (cross3 a b) expected

end NumLean.Tests.GradBench.Ba
