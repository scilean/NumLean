module

public import Tests.GradBench.Common
public import Batteries.Util.Panic

@[expose] public section

namespace NumLean.Tests.GradBench.Gmm

/-- Number of entries in the strict lower triangle of a `d × d` matrix. -/
def triSize (d : Nat) : Nat := d * (d - 1) / 2

/-- Compute `log Γ(s / 2)` by the finite integer/half-integer recurrence. -/
def logGammaHalfNat {R : Type} [ROps R] (pi : R) (s : Nat) : R := Id.run do
  if _hs : s = 0 then
    return Batteries.panicWith (0 : R) "logGammaHalfNat requires s > 0"
  -- GAP(G6): this recurrence covers the half-integer arguments needed by GMM,
  -- but NumLean has no general computable log-gamma operation. GAP(G7): pi is explicit
  -- because ROps has no generic mathematical constants interface.
  if s % 2 = 0 then
    let mut result : R := 0
    for_all_fast hi : i in 1...(s / 2) do
      result := result + ROps.log (i : R)
    return result
  else
    let mut result := ROps.log pi / (2 : R)
    for_all_fast hi : i in 0...((s - 1) / 2) do
      let numerator : R := (2 * i + 1 : Nat)
      result := result + ROps.log (numerator / (2 : R))
    return result

/-- Wishart multivariate log-gamma for the integer degrees of freedom used by GMM. -/
def logMultiGammaWishart {R : Type} [ROps R] (pi : R) (d m : Nat) : R := Id.run do
  let mut result := ((d * (d - 1) : Nat) : R) / (4 : R) * ROps.log pi
  for_all_fast hj : j in 0...d do
    result := result + logGammaHalfNat pi (d + m + 1 - j)
  return result

/-- Expand GradBench's column-packed precision factor into a dense packed matrix. -/
def unpackQ {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (q : R^[d]) (l : R^[triSize d]) : R^[d, d] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  -- GAP(G5): dense packed storage replaces a compact triangular constructor.
  let mut Q : R^[d, d] := 0
  let mut cursor := 0
  for_all_fast hc : col in 0...d do
    Q[(col, col)] := ROps.exp q[col]
    for_all_fast hr : row in (col + 1)...d do
      -- The traversal consumes exactly triSize d entries. Checked access avoids
      -- a dependent proof about the mutable triangular cursor.
      Q[(row, col)] := l[cursor]!
      cursor := cursor + 1
  return Q

/-- Prepare a packed bank of precision factors and the sums of their log diagonals. -/
def prepareFactors {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorType Rs] [TensorRingOps Rs R]
    (q : R^[k, d]) (l : R^[k, triSize d]) : R^[k, d, d] × R^[k] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let mut factors : R^[k, d, d] := 0
  let mut sumQs : R^[k] := 0
  for_all_fast hi : i in 0...k do
    have hiLt : i < k := (Std.Rco.mem_iff.mp hi).2
    let qRow := (q[i, :]&).toView
    sumQs[i] := qRow.sum
    let Q := unpackQ qRow.extract (l[i, :]&).toView.extract
    factors := ((factors[i, [:, :]]&).set Q.toView.toView).data
  return (factors, sumQs)

/-- Compare packed matrix entries without converting their payloads. -/
def checkMatrixApprox (name : String) (tolerance : Float)
    (xs ys : Float^[m, n]) : IO Unit := do
  let mut i := 0
  while hi : i < m do
    let mut j := 0
    while hj : j < n do
      checkApprox s!"{name}[{i},{j}]" tolerance (xs[i, j]) (ys[i, j])
      j := j + 1
    i := i + 1

def run : IO Unit := do
  -- Independent references use direct log-gamma values (`math.lgamma`) and the
  -- defining recurrence Γ(x + 1) = x Γ(x), with a Float approximation to π.
  let pi : Float := 3.141592653589793
  checkApprox "logGammaHalfNat integer case" 1e-12
    (logGammaHalfNat pi 4) 0.0
  checkApprox "logGammaHalfNat half-integer case" 1e-12
    (logGammaHalfNat pi 5) 0.2846828704729196
  checkApprox "logMultiGammaWishart(2,0)" 1e-12
    (logMultiGammaWishart pi 2 0) 0.45158270528945466
  checkApprox "logMultiGammaWishart(3,1)" 1e-12
    (logMultiGammaWishart pi 3 1) 1.8809954616117746

  let q : Float^[4] := ⊞[Float.log 2, Float.log 3, Float.log 4, Float.log 5]
  let l : Float^[triSize 4] := ⊞[6.0, 7, 8, 9, 10, 11]
  let Q := unpackQ q l
  let expected : Float^[4, 4] :=
    ⊞[[2.0, 0, 0, 0], [6, 3, 0, 0], [7, 9, 4, 0], [8, 10, 11, 5]]
  -- Hand-derived from gmm.hpp's column-by-column Qtimesx traversal.
  checkMatrixApprox "unpackQ" 1e-12 Q expected
  let x : Float^[4] := ⊞[1.0, 2, 3, 4]
  checkVectorApprox "Q * x" 1e-12 (Q *ᵥ x) (⊞[2.0, 12, 37, 81] : Float^[4])

  let qs : Float^[2, 4] :=
    ⊞[[Float.log 2, Float.log 3, Float.log 4, Float.log 5],
      [Float.log 7, Float.log 8, Float.log 9, Float.log 10]]
  let ls : Float^[2, triSize 4] := ⊞[[6.0, 7, 8, 9, 10, 11], [-1, -2, -3, -4, -5, -6]]
  let (factors, sumQs) := prepareFactors qs ls
  let expectedSecond : Float^[4, 4] :=
    ⊞[[7.0, 0, 0, 0], [-1, 8, 0, 0], [-2, -4, 9, 0], [-3, -5, -6, 10]]
  checkMatrixApprox "prepareFactors component 0" 1e-12
    (factors[0, [:, :]]&).toView.extract expected
  checkMatrixApprox "prepareFactors component 1" 1e-12
    (factors[1, [:, :]]&).toView.extract expectedSecond
  -- Independently, the products of diagonal entries are 120 and 5040.
  checkVectorApprox "prepareFactors sums" 1e-12 sumQs
    (⊞[Float.log 120, Float.log 5040] : Float^[2])
  checkVectorApprox "second component matvec" 1e-12
    ((factors[1, [:, :]]&).toView *ᵥ x) (⊞[7.0, 15, 17, 9] : Float^[4])

  let singletonQ := unpackQ (⊞[Float.log 13] : Float^[1]) (0 : Float^[triSize 1])
  checkMatrixApprox "unpackQ d=1, empty l" 1e-12 singletonQ (⊞[[13.0]] : Float^[1, 1])
  checkVectorApprox "singleton matvec" 1e-12 (singletonQ *ᵥ (⊞[2.0] : Float^[1]))
    (⊞[26.0] : Float^[1])
  let (singletonFactors, singletonSums) := prepareFactors
    (⊞[[Float.log 13], [Float.log 17]] : Float^[2, 1]) (0 : Float^[2, triSize 1])
  checkApprox "prepareFactors d=1 component 0" 1e-12 (singletonFactors[0, 0, 0]) 13.0
  checkApprox "prepareFactors d=1 component 1" 1e-12 (singletonFactors[1, 0, 0]) 17.0
  checkVectorApprox "prepareFactors d=1 sums" 1e-12 singletonSums
    (⊞[Float.log 13, Float.log 17] : Float^[2])

end NumLean.Tests.GradBench.Gmm
