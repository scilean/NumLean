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

namespace GradientDescent

/-- Gradient descent matching the shared GradBench C++ solver. -/
@[specialize f, specialize grad]
partial def argmin {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (f : R^[n] → R) (grad : R^[n] → R^[n]) (start : R^[n]) : R^[n] := Id.run do
  let mut x := start
  let mut fx := f start
  let mut gx := grad start
  let mut eta : R := (1 : R) / 100000
  let mut i := 0
  while true do
    if ROps.sqrt (Tensor.dot gx gx) ≤ (1 : R) / 100000 then
      return x
    else if i == 10 then
      eta := eta * 2
      i := 0
    else
      let x' := x - eta • gx
      if ROps.sqrt (Tensor.dot (x - x') (x - x')) ≤ (1 : R) / 100000 then
        return x
      let fx' := f x'
      if fx' < fx then
        x := x'
        fx := fx'
        gx := grad x
        i := i + 1
      else
        eta := eta / 2
        i := 0
  return x

/-- Gradient-ascent counterpart of `argmin`. -/
@[specialize f, specialize grad]
def argmax {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (f : R^[n] → R) (grad : R^[n] → R^[n]) (start : R^[n]) : R^[n] :=
  argmin (fun x => -f x) (fun x => -grad x) start

/-- Evaluate an objective at its gradient-descent argmax. -/
@[specialize f, specialize grad]
def maxValue {R : Type} {Rs : Nat → Type} [ROps R]
    [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorRingOps Rs R]
    (f : R^[n] → R) (grad : R^[n] → R^[n]) (start : R^[n]) : R :=
  f (argmax f grad start)

partial def referenceArgmin (f grad : Float → Float) (x fx gx eta : Float)
    (accepted : Nat := 0) : Float := Id.run do
  if Float.sqrt (gx * gx) ≤ 0.00001 then return x
  if accepted == 10 then return referenceArgmin f grad x fx gx (eta * 2) 0
  let x' := x - eta * gx
  if Float.sqrt ((x - x') * (x - x')) ≤ 0.00001 then return x
  let fx' := f x'
  if fx' < fx then
    return referenceArgmin f grad x' fx' (grad x') eta (accepted + 1)
  else
    return referenceArgmin f grad x fx gx (eta / 2) 0

def referenceSolve (f grad : Float → Float) (start : Float) : Float :=
  referenceArgmin f grad start (f start) (grad start) 0.00001

def run : IO Unit := do
  let start : Float^[1] := ⊞[2.0]
  let immediate := argmin (fun x => x[0] * x[0]) (fun _ => (⊞[0.0] : Float^[1])) start
  checkVectorApprox "argmin immediate gradient stop" 0.0 immediate start
  checkApprox "argmin immediate independent reference" 0.0 immediate[0]
    (referenceSolve (fun x => x * x) (fun _ => 0.0) 2.0)

  let displacementStart : Float^[1] := ⊞[3.0]
  let displacement := argmin (fun x => 0.5 * x[0])
      (fun _ => (⊞[0.5] : Float^[1])) displacementStart
  checkVectorApprox "argmin displacement returns old iterate" 0.0 displacement displacementStart
  checkApprox "argmin displacement independent reference" 0.0 displacement[0]
    (referenceSolve (fun x => 0.5 * x) (fun _ => 0.5) 3.0)

  let rejectedStart : Float^[1] := ⊞[1.0]
  let rejected := argmin (fun x => x[0] * x[0])
      (fun _ => (⊞[-1.0] : Float^[1])) rejectedStart
  checkVectorApprox "argmin rejected trials" 0.0 rejected rejectedStart
  checkApprox "argmin rejected independent reference" 0.0 rejected[0]
    (referenceSolve (fun x => x * x) (fun _ => -1.0) 1.0)

  let movingStart : Float^[1] := ⊞[0.0]
  let objective := fun x : Float^[1] => -x[0]
  let gradient := fun x : Float^[1] =>
    if x[0] < 0.00025 then (⊞[-2.0] : Float^[1]) else (⊞[0.0] : Float^[1])
  let moved := argmin objective gradient movingStart
  let reference := referenceSolve (fun x => -x)
      (fun x => if x < 0.00025 then -2.0 else 0.0) 0.0
  checkApprox "argmin rejected/doubled eta reference" 1e-12 moved[0] reference
  checkApprox "reference confirms eta doubling" 1e-12 reference 0.00028

  let peak : Float^[1] := ⊞[2.0]
  let concave := fun x : Float^[1] => -(x[0] - 1.0) * (x[0] - 1.0)
  let concaveGrad := fun x : Float^[1] => ⊞[-2.0 * (x[0] - 1.0)]
  let maximum := argmax concave concaveGrad peak
  checkApprox "argmax" 1e-5 maximum[0] 1.0
  checkApprox "maxValue" 1e-10 (maxValue concave concaveGrad peak) 0.0

end GradientDescent

end NumLean.Tests.GradBench
