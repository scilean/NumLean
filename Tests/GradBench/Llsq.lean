module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Llsq

/-- The GradBench formula is meaningful for `n ≥ 2`; invalid counts panic. -/
def primal {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
  (x : R^[m]) (n : Nat) : R :=
  if n < 2 then
    Batteries.panicWith (0 : R) "llsq.primal requires n >= 2"
  else Id.run do
    let mut sum : R := 0
    for_all_fast hi : i in 0...n do
      let t := (-1 : R) + (i : R) * 2 / ((n - 1 : Nat) : R)
      let mut residual : R :=
        if 0 < t then 1 else if t < 0 then -1 else 0
      let mut power : R := 1
      for_all_fast hj : j in 0...m do
        residual := residual - x[j] * power
        power := power * t
      sum := sum + residual * residual
    return sum / 2

def run : IO Unit := do
  let x : Float^[1] := ⊞[0.0]
  -- Independent hand calculation: t = -1, 0, 1 and sign(t)^2 sums to 2.
  checkApprox "primal([0], 3)" 1e-12 (primal x 3) 1.0

end NumLean.Tests.GradBench.Llsq
