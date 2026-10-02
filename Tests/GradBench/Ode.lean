module

public import Batteries.Util.Panic
public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Ode

-- GAP(G4): dependent indexed tensor notation is too expensive for these repeated packed updates.
/-- The packed right-hand side of the GradBench ODE system. -/
def derivative {R : Type} {Rs : Nat → Type}
    [FieldOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (x y : R^[n]) : R^[n] :=
  if hn : n = 0 then
    Tensor.replicate 0
  else Id.run do
    let mut z : R^[n] := Tensor.replicate 0
    let zero : Fin n := ⟨0, Nat.pos_of_ne_zero hn⟩
    z := Tensor.set z zero (Tensor.get x zero)
    let mut i := 1
    while hi : i < n do
      let index : Fin n := ⟨i, hi⟩
      let previous : Fin n := ⟨i - 1, by omega⟩
      z := Tensor.set z index (Tensor.get x index * Tensor.get y previous)
      i := i + 1
    return z

/-- Run the specified ODE from the zero vector to time two with `s` RK4 steps. -/
def primal {R : Type} {Rs : Nat → Type}
    [FieldOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (x : R^[n]) (s : Nat) : R^[n] :=
  if _hs : s = 0 then
    Batteries.panicWith (Tensor.replicate 0 : R^[n]) "ode.primal requires s > 0"
  else if _hn : n = 0 then
    Tensor.replicate 0
  else Id.run do
    let h : R := (2 : R) / (s : R)
    let mut yf : R^[n] := Tensor.replicate 0
    let mut k1 : R^[n] := Tensor.replicate 0
    let mut k2 : R^[n] := Tensor.replicate 0
    let mut k3 : R^[n] := Tensor.replicate 0
    let mut k4 : R^[n] := Tensor.replicate 0
    let mut y_tmp : R^[n] := Tensor.replicate 0
    let mut step := 0
    while _hstep : step < s do
      k1 := derivative x yf
      let mut i := 0
      while hi : i < n do
        let index : Fin n := ⟨i, hi⟩
        y_tmp := Tensor.set y_tmp index
          (Tensor.get yf index + h * Tensor.get k1 index / 2)
        i := i + 1
      k2 := derivative x y_tmp
      i := 0
      while hi : i < n do
        let index : Fin n := ⟨i, hi⟩
        y_tmp := Tensor.set y_tmp index
          (Tensor.get yf index + h * Tensor.get k2 index / 2)
        i := i + 1
      k3 := derivative x y_tmp
      i := 0
      while hi : i < n do
        let index : Fin n := ⟨i, hi⟩
        y_tmp := Tensor.set y_tmp index (Tensor.get yf index + h * Tensor.get k3 index)
        i := i + 1
      k4 := derivative x y_tmp
      i := 0
      while hi : i < n do
        let index : Fin n := ⟨i, hi⟩
        yf := Tensor.set yf index
          (Tensor.get yf index + h * (Tensor.get k1 index + 2 * Tensor.get k2 index +
            2 * Tensor.get k3 index + Tensor.get k4 index) / 6)
        i := i + 1
      step := step + 1
    return yf

def run : IO Unit := do
  let x : Float^[2] := ⊞[1.0, 2.0]
  let expected : Float^[2] := ⊞[2.0, 4.0]
  -- Hand RK4 calculation for one h = 2 step: k1=(1,0), k2=k3=(1,2), k4=(1,4).
  checkVectorApprox "primal([1,2], 1)" 1e-12 (primal x 1) expected

end NumLean.Tests.GradBench.Ode
