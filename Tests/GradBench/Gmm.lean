module

public import Tests.GradBench.Common
public import Tests.GradBench.Lse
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

/-- Log density of a Wishart prior with scale `I / gamma²` for packed factors `Q`. -/
def logWishartPrior {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (pi : R) (m : Nat) (gamma : R) (Qs : R^[k, d, d]) (sumQs : R^[k]) : R := Id.run do
  if _h : (0 : R) < gamma then
    let _ : Inhabited R := ⟨0⟩
    let nu := d + m + 1
    let normalization := (nu : R) * (d : R) *
      (ROps.log gamma - ROps.log (2 : R) / (2 : R)) -
      logMultiGammaWishart pi d m
    let mut frobeniusSum : R := 0
    for_all_fast hj : j in 0...k do
      have hjLt : j < k := (Std.Rco.mem_iff.mp hj).2
      let Qj := (Qs[j, [:, :]]&).toView.extract
      frobeniusSum := frobeniusSum + Qj.dot Qj
    return (k : R) * normalization - gamma * gamma / (2 : R) * frobeniusSum +
      (m : R) * sumQs.toView.sum
  else
    return Batteries.panicWith (0 : R) "logWishartPrior requires gamma > 0"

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

/-- Stable mixture log-likelihood with precision `QᵀQ` and prepared packed factors. -/
def logLikelihood {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (pi : R) (alpha : R^[k]) (mu : R^[k, d]) (x : R^[n, d])
    (Qs : R^[k, d, d]) (sumQs : R^[k]) (hk : 0 < k) : R := Id.run do
  let _ : Inhabited R := ⟨0⟩
  -- GAP(G2), GAP(G3): reuse LSE's packed maximum and mapped-sum scans.
  let logWeightNormalizer := Lse.primal alpha hk
  let mut total : R := 0
  for_all_fast hi : i in 0...n do
    have hiLt : i < n := (Std.Rco.mem_iff.mp hi).2
    let point := (x[i, :]&).toView
    let mut beta : R^[k] := 0
    for_all_fast hj : j in 0...k do
      have hjLt : j < k := (Std.Rco.mem_iff.mp hj).2
      -- Copy just this row into a packed buffer, then subtract a mean view.
      let centered := (point.extract.toView.toInjectiveView - (mu[j, :]&).toView).data
      -- Multiply the centered column vector once; ||Q v||² = vᵀ QᵀQ v.
      let transformed : R^[d] := (Qs[j, [:, :]]&).toView *ᵥ centered
      beta[j] := alpha[j] + sumQs[j] - transformed.dot transformed / (2 : R)
    total := total + Lse.primal beta hk
  return -(n : R) * (d : R) / (2 : R) * ROps.log (2 * pi)
    + total - (n : R) * logWeightNormalizer

/-- Complete GradBench GMM log posterior, including its Wishart prior. -/
def objective {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    [TensorRingOps Rs R] [TensorType Rs]
    (pi : R) (alpha : R^[k]) (mu q : R^[k, d])
    (l : R^[k, triSize d]) (x : R^[n, d]) (m : Nat) (gamma : R)
    (hk : 0 < k) : R := Id.run do
  if _hd : d = 0 then
    return Batteries.panicWith (0 : R) "GMM objective requires d > 0"
  let (Qs, sumQs) := prepareFactors q l
  return logLikelihood pi alpha mu x Qs sumQs hk +
    logWishartPrior pi m gamma Qs sumQs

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

  let alpha : Float^[2] := ⊞[0.2, -0.4]
  let mu : Float^[2, 2] := ⊞[[0.0, 0.5], [1.0, -0.5]]
  let likelihoodQ : Float^[2, 2] := ⊞[[0.1, -0.2], [-0.3, 0.6]]
  let likelihoodL : Float^[2, triSize 2] := ⊞[[0.7], [-0.6]]
  let observations : Float^[2, 2] := ⊞[[0.2, -0.1], [1.2, 0.8]]
  let (likelihoodFactors, likelihoodSums) := prepareFactors likelihoodQ likelihoodL
  -- Independent reference: direct normalized Gaussian-density evaluation,
  -- sum_i log(sum_j w_j * det(Q_j)/(2*pi) * exp(-vᵀ(Q_jᵀQ_j)v/2)),
  -- with w_j = exp(alpha_j)/sum_j exp(alpha_j) and v = x_i - mu_j.
  checkApprox "logLikelihood normalized Gaussian reference" 1e-12
    (logLikelihood pi alpha mu observations likelihoodFactors likelihoodSums (by omega))
    (-5.750308581643958)
  -- A common log-weight shift preserves the density, even when exp(alpha) overflows.
  let shiftedAlpha : Float^[2] := ⊞[1000.2, 999.6]
  checkApprox "logLikelihood stable log-weight shift" 1e-10
    (logLikelihood pi shiftedAlpha mu observations likelihoodFactors likelihoodSums (by omega))
    (-5.750308581643958)

  let priorQ : Float^[2, 2] := ⊞[[0.1, -0.2], [-0.3, 0.6]]
  let priorL : Float^[2, triSize 2] := ⊞[[0.7], [-0.6]]
  let (priorFactors, priorSums) := prepareFactors priorQ priorL
  -- Independent Wishart-density evaluation with V = I / gamma² and precision QᵀQ.
  -- The nonzero total q sum checks the determinant contribution m * Σ sumQs.
  checkApprox "logWishartPrior normalized reference" 1e-12
    (logWishartPrior pi 1 1.3 priorFactors priorSums) (-7.636515025335909)
  let unitPriorQ : Float^[1, 1] := ⊞[[0.0]]
  let (unitPriorFactors, unitPriorSums) := prepareFactors unitPriorQ (0 : Float^[1, triSize 1])
  checkApprox "logWishartPrior d=1 unit reference" 1e-12
    (logWishartPrior pi 0 1 unitPriorFactors unitPriorSums) (-0.5 - Float.log 2)

  -- Independent C++ objective reference, including normalized mixture density and
  -- Wishart prior; tolerance allows Float rounding in the stated decimal reference.
  checkApprox "objective complete reference" 1e-12
    (objective pi alpha mu likelihoodQ likelihoodL observations 1 1.3 (by omega))
    (-13.386823606979867)
  checkApprox "objective large-alpha stability" 1e-10
    (objective pi shiftedAlpha mu likelihoodQ likelihoodL observations 1 1.3 (by omega))
    (-13.386823606979867)
  let zeroAlpha : Float^[1] := ⊞[0.0]
  let zeroMu : Float^[1, 1] := ⊞[[0.0]]
  let zeroL : Float^[1, triSize 1] := 0
  let zeroX : Float^[1, 1] := ⊞[[0.0]]
  checkApprox "objective hand-derived scalar case" 1e-12
    (objective pi zeroAlpha zeroMu zeroMu zeroL zeroX 0 1 (by omega))
    (-2.112085713764618)

end NumLean.Tests.GradBench.Gmm
