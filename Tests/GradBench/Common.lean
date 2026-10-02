module

public import NumLean

@[expose] public section

namespace NumLean.Tests.GradBench

/-- Fail the current GradBench example with a named runtime assertion. -/
def check (name : String) (ok : Bool) : IO Unit := do
  unless ok do
    throw <| IO.userError s!"GradBench test failed: {name}"

/-- Compare two `Float`s with an explicit absolute tolerance. -/
def approxEq (tolerance x y : Float) : Bool :=
  Float.abs (x - y) <= tolerance

/-- Assert that two `Float`s agree within an explicit absolute tolerance. -/
def checkApprox (name : String) (tolerance x y : Float) : IO Unit :=
  check name (approxEq tolerance x y)

-- GAP(G1): NumLean has no public packed constructor from runtime `FloatArray` data to `Float^[n]`.
/-- Construct a packed float vector directly from runtime `FloatArray` data. -/
def vectorFromFloatArray (xs : FloatArray) (h : xs.size = n) : Float^[n] :=
  ⟨⟨xs, by simpa using h⟩⟩

/-- Assert elementwise approximate equality of packed float vectors without unpacking their data. -/
def checkVectorApprox (name : String) (tolerance : Float)
    (xs ys : Float^[n]) : IO Unit := do
  let mut i := 0
  while h : i < n do
    checkApprox s!"{name}[{i}]" tolerance xs[(⟨i, h⟩ : Fin n)] ys[(⟨i, h⟩ : Fin n)]
    i := i + 1

example : Float^[3] := ⊞[1.0, 2.0, 3.0]

end NumLean.Tests.GradBench
