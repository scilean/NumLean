module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.KMeans

/-- Squared Euclidean distance between one packed point and centroid. -/
def squaredDistance {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (points : R^[n, d]) (centroids : R^[k, d]) (i : Fin n) (j : Fin k) : R := Id.run do
  -- GAP(G3): fuse the squared-difference map with a packed sum reduction.
  let mut total : R := 0
  for_all_fast ht : t in 0...d do
    let dimensionIndex : Fin d := ⟨t, by
      simp only [Std.Rco.mem_iff] at ht
      exact ht.2⟩
    let delta := points[i, dimensionIndex] - centroids[j, dimensionIndex]
    total := total + delta * delta
  return total

/-- Sum each point's squared distance to its nearest centroid. -/
def cost {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (points : R^[n, d]) (centroids : R^[k, d]) (hk : 0 < k) : R := Id.run do
  let mut total : R := 0
  for_all_fast hi : i in 0...n do
    let pointIndex : Fin n := ⟨i, by
      simp only [Std.Rco.mem_iff] at hi
      exact hi.2⟩
    -- GAP(G2): initialize from the first centroid and scan for the minimum.
    let mut best := squaredDistance points centroids pointIndex ⟨0, by omega⟩
    for_all_fast hj : j in 1...k do
      let centroidIndex : Fin k := ⟨j, by
        simp only [Std.Rco.mem_iff] at hj
        exact hj.2⟩
      let candidate := squaredDistance points centroids pointIndex centroidIndex
      if candidate < best then
        best := candidate
    total := total + best
  return total

def run : IO Unit := do
  let points : Float^[4, 2] := ⊞[[0.0, 0.0], [2.0, 0.0], [5.0, 0.0], [6.0, 2.0]]
  let centroids : Float^[2, 2] := ⊞[[0.0, 0.0], [6.0, 0.0]]
  -- Hand-derived: nearest squared distances are 0, 4, 1, and 4.
  checkApprox "cost(points, centroids)" 1e-12 (cost points centroids (by omega)) 9.0
  let tiedPoints : Float^[1, 2] := ⊞[[3.0, 0.0]]
  checkApprox "cost(tie)" 1e-12 (cost tiedPoints centroids (by omega)) 9.0
  let noPoints : Float^[0, 2] := 0
  checkApprox "cost(empty points)" 1e-12 (cost noPoints centroids (by omega)) 0.0

end NumLean.Tests.GradBench.KMeans
