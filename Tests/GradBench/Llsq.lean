module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Llsq

def primal (x : Float^[m]) (n : Nat) : Float :=
  if n < 2 then
    panic! "llsq.primal requires n >= 2"
  else Id.run do
    let mut sum : Float := 0
    let mut i := 0
    while hi : i < n do
      let t := (-1.0 : Float) + i.toFloat * 2.0 / (n - 1).toFloat
      let mut residual : Float :=
        if 0 < t then 1 else if t < 0 then -1 else 0
      let mut power : Float := 1
      let mut j := 0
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
