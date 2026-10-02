module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Ode

/-- The packed right-hand side of the GradBench ODE system. -/
def derivative {R : Type} {Rs : Nat → Type}
    [FieldOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (x y : R^[n]) : R^[n] :=
  if hn : n = 0 then
    0
  else Id.run do
    let mut z : R^[n] := 0
    z[0] := x[0]
    for_all_fast hi : i in 1...n do
      have hiLt : i < n := by
        simp only [Std.Rco.mem_iff] at hi
        exact hi.2
      have hprev : i - 1 < n := by omega
      z[i] := x[i] * y[i - 1]
    return z

/-- Run the specified ODE from the zero vector to time two with `s` RK4 steps. -/
def primal {R : Type} {Rs : Nat → Type}
    [FieldOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (x : R^[n]) (s : Nat) : R^[n] :=
  if _hs : s = 0 then
    Batteries.panicWith (Tensor.replicate 0 : R^[n]) "ode.primal requires s > 0"
  else if _hn : n = 0 then
    0
  else Id.run do
    let h : R := (2 : R) / (s : R)
    let mut yf : R^[n] := 0
    let mut k1 : R^[n] := 0
    let mut k2 : R^[n] := 0
    let mut k3 : R^[n] := 0
    let mut k4 : R^[n] := 0
    let mut y_tmp : R^[n] := 0
    for_all_fast hstep : step in 0...s do
      k1 := derivative x yf
      for_all_fast hi : i in 0...n do
        y_tmp[i] := yf[i] + h * k1[i] / 2
      k2 := derivative x y_tmp
      for_all_fast hi : i in 0...n do
        y_tmp[i] := yf[i] + h * k2[i] / 2
      k3 := derivative x y_tmp
      for_all_fast hi : i in 0...n do
        y_tmp[i] := yf[i] + h * k3[i]
      k4 := derivative x y_tmp
      for_all_fast hi : i in 0...n do
        yf[i] := yf[i] + h * (k1[i] + 2 * k2[i] +
          2 * k3[i] + k4[i]) / 6
    return yf

def run : IO Unit := do
  let x : Float^[2] := ⊞[1.0, 2.0]
  let expected : Float^[2] := ⊞[2.0, 4.0]
  -- Hand RK4 calculation for one h = 2 step: k1=(1,0), k2=k3=(1,2), k4=(1,4).
  checkVectorApprox "primal([1,2], 1)" 1e-12 (primal x 1) expected

end NumLean.Tests.GradBench.Ode
