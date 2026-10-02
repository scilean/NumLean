module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Llsq

/-- The GradBench formula is meaningful for `n ≥ 2`; invalid counts panic. -/
def primal {R : Type u} {Rs : Nat → Type v}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
  (x : Tensor R (Fin m)) (n : Nat) : R :=
  if n < 2 then
    Batteries.panicWith (0 : R) "llsq.primal requires n >= 2"
  else Id.run do
    let mut sum : R := 0
    let mut i : Nat := 0
    while hi : i < n do
      let t := (-1 : R) + (i : R) * 2 / ((n - 1 : Nat) : R)
      let mut residual : R :=
        if 0 < t then 1 else if t < 0 then -1 else 0
      let mut power : R := 1
      let mut j : Nat := 0
      while hj : j < m do
        residual := residual - x[(⟨j, hj⟩ : Fin m)] * power
        power := power * t
        j := j + 1
      sum := sum + residual * residual
      i := i + 1
    return sum / 2

def run : IO Unit := do
  let x : Float^[1] := ⊞[0.0]
  -- Independent hand calculation: t = -1, 0, 1 and sign(t)^2 sums to 2.
  checkApprox "primal([0], 3)" 1e-12 (primal x 3) 1.0

end NumLean.Tests.GradBench.Llsq
