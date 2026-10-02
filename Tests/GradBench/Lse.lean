module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Lse

-- GAP(G2): NumLean exposes no max reduction for packed tensors.
def maxValue (xs : Float^[n]) (hn : 0 < n) : Float := Id.run do
  let mut a := xs[(⟨0, hn⟩ : Fin n)]
  let mut i := 1
  while hi : i < n do
    let xi := xs[(⟨i, hi⟩ : Fin n)]
    if a < xi then
      a := xi
    i := i + 1
  return a

-- GAP(G3): NumLean exposes no fused elementwise-map reduction for packed tensors.
def sumExpSub (xs : Float^[n]) (a : Float) : Float := Id.run do
  let mut s := 0.0
  let mut i := 0
  while hi : i < n do
    s := s + Float.exp (xs[(⟨i, hi⟩ : Fin n)] - a)
    i := i + 1
  return s

def primal (xs : Float^[n]) (hn : 0 < n) : Float :=
  let a := maxValue xs hn
  a + Float.log (sumExpSub xs a)

def run : IO Unit := do
  let xs : Float^[2] := ⊞[1000.0, 1001.0]
  -- Independent stable reference: 1001 + log (exp (-1) + exp 0).
  checkApprox "primal([1000, 1001])" 1e-10 (primal xs (by omega)) 1001.3132616875182

end NumLean.Tests.GradBench.Lse
