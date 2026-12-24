/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# The kernel of a halo fill for every boundary

The shape of `fillCodes` of SciLeanAll (`SciLeanExamples/Euler/Internal/Impl/KernelsEuler.lean`): three nested tests on the
cell and the codes of the two sides choose the cell that a cell of the block reads, and `min` clamps it. Each of the runs of
`Kernel.boundsWhen` finds some thirty conditions for it, few of them common to all runs, so it is the kernel on which the
number of conditions kept is tested (`Tests/Kernel/Host/HaloFill.lean`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.HaloFill

open NumLean

variable {R Rs : Type} [RealModelOps R Rs]

/-- The cell, of `n`, that the cell `c` of the block reads (`c - 2` inside), for the codes `lo`, `hi` of the sides: `3`
periodic, `1` a mirror, else the end cell. -/
@[inline] def fillCoord (lo hi n c : Nat) : Nat :=
  min (if c < 2 then
      if lo = 3 then c + n - 2 else if lo = 1 then 1 - c else 0
    else if c < n + 2 then c - 2
    else if hi = 3 then c - 2 - n else if hi = 1 then 2 * n + 1 - c else c - 2) (n - 1)

/-- The state `y` read for a cell beyond a side: `g ⊙ y` for the code `1`, `g` for the code `2`, else `y`. -/
@[inline] def sideValue (code : Nat) (g y : R^⟦3⟧) : R^⟦3⟧ :=
  if code = 1 then ⊞ k => g[k] * y[k] else if code = 2 then g else y

/-- The state `y` read for the cell `c` of the block, along an axis of `n` cells with the codes `code s` and the data `data s`
of its sides `s`. -/
@[inline] def ghostValue (n : Nat) (code : Fin 2 → Nat) (data : Fin 2 → R^⟦3⟧) (c : Nat) (y : R^⟦3⟧) : R^⟦3⟧ :=
  if c < 2 then sideValue (code 0) (data 0) y
  else if c < n + 2 then y
  else sideValue (code 1) (data 1) y

/-- The state of the cell `c` of the block. -/
@[inline] def fillCell {n : Nat} (code : Fin 2 → Nat) (data : Fin 2 → R^⟦3⟧) (u : R^[n, 3]) (c : Fin (n + 2 + 2)) :
    R^⟦3⟧ :=
  ghostValue n code data c.val (⊞ (k : Fin 3) =>
    if h : 0 < n then u[((⟨fillCoord (code 0) (code 1) n c.val, by simp only [fillCoord]; omega⟩ : Fin n), k)] else 0)

/-- The block of `u` with two cells beyond each end, for the codes `lo`, `hi` and the data `g` of the sides: one launch for
every boundary. -/
def fill {n : Nat} (lo hi : Nat) (g : R^[1, 2, 3]) (u : R^[n, 3]) : Tensor (R^⟦3⟧) (Fin (n + 2 + 2)) :=
  Tensor.ofFnK fun c : Fin (n + 2 + 2) =>
    fillCell (fun s : Fin 2 => if s.val = 0 then lo else hi) (fun s => ⊞ (k : Fin 3) => g[((0 : Fin 1), s, k)]) u c

/-- The kernel of `fill` with the parameters and the buffers of its launch. -/
def fillLaunch {n : Nat} (lo hi : Nat) (g : R^[1, 2, 3]) (u : R^[n, 3]) :
    KernelLang.OfFnKernel R fun c : Fin (n + 2 + 2) =>
      fillCell (fun s : Fin 2 => if s.val = 0 then lo else hi) (fun s => ⊞ (k : Fin 3) => g[((0 : Fin 1), s, k)]) u c := by
  compile_ofFn

/-- `fill` by Lean's loop. -/
def fillLoop {n : Nat} (lo hi : Nat) (g : R^[1, 2, 3]) (u : R^[n, 3]) : Tensor (R^⟦3⟧) (Fin (n + 2 + 2)) :=
  Tensor.ofFn fun c : Fin (n + 2 + 2) =>
    fillCell (fun s : Fin 2 => if s.val = 0 then lo else hi) (fun s => ⊞ (k : Fin 3) => g[((0 : Fin 1), s, k)]) u c

/-- The state of the cell `c` of the block of a plane grid. -/
@[inline] def fillCell2 {n m : Nat} (code : Fin 2 → Fin 2 → Nat) (data : Fin 2 → Fin 2 → R^⟦3⟧) (u : R^[n, m, 3])
    (c : Fin (n + 2 + 2) × Fin (m + 2 + 2)) : R^⟦3⟧ :=
  ghostValue n (code 0) (data 0) c.1.val (ghostValue m (code 1) (data 1) c.2.val (⊞ (k : Fin 3) =>
    if h : 0 < n ∧ 0 < m then
      u[((⟨fillCoord (code 0 0) (code 0 1) n c.1.val, by simp only [fillCoord]; omega⟩ : Fin n),
        (⟨fillCoord (code 1 0) (code 1 1) m c.2.val, by simp only [fillCoord]; omega⟩ : Fin m), k)] else 0))

/-- The block of `u` on a plane grid, for the codes and the data of the sides of the first axis (`lo`, `hi`, `g[0, ·, ·]`) and
of the second (`lo'`, `hi'`, `g[1, ·, ·]`). -/
def fill2 {n m : Nat} (lo hi lo' hi' : Nat) (g : R^[2, 2, 3]) (u : R^[n, m, 3]) :
    Tensor (R^⟦3⟧) (Fin (n + 2 + 2) × Fin (m + 2 + 2)) :=
  Tensor.ofFnK fun c : Fin (n + 2 + 2) × Fin (m + 2 + 2) =>
    fillCell2 (fun a s => if a.val = 0 then if s.val = 0 then lo else hi else if s.val = 0 then lo' else hi')
      (fun a s => ⊞ (k : Fin 3) => g[(a, s, k)]) u c

/-- `fill2` by Lean's loop. -/
def fill2Loop {n m : Nat} (lo hi lo' hi' : Nat) (g : R^[2, 2, 3]) (u : R^[n, m, 3]) :
    Tensor (R^⟦3⟧) (Fin (n + 2 + 2) × Fin (m + 2 + 2)) :=
  Tensor.ofFn fun c : Fin (n + 2 + 2) × Fin (m + 2 + 2) =>
    fillCell2 (fun a s => if a.val = 0 then if s.val = 0 then lo else hi else if s.val = 0 then lo' else hi')
      (fun a s => ⊞ (k : Fin 3) => g[(a, s, k)]) u c

/-! ### At the floats

Here and not in the module of the test, which sets `compiler.extract_closed false`: a launch specialized there would build its
kernel, and find its code, each time. -/

/-- `fill` at `Float64`. -/
@[noinline] def fill64 {n : Nat} (lo hi : Nat) (g : Float^[1, 2, 3]) (u : Float^[n, 3]) :
    Tensor (Float^⟦3⟧) (Fin (n + 2 + 2)) :=
  fill lo hi g u

/-- `fill` at `Float32`. -/
@[noinline] def fill32 {n : Nat} (lo hi : Nat) (g : Float32^[1, 2, 3]) (u : Float32^[n, 3]) :
    Tensor (Float32^⟦3⟧) (Fin (n + 2 + 2)) :=
  fill lo hi g u

/-- `fill2` at `Float64`. -/
@[noinline] def fill2At64 {n m : Nat} (lo hi lo' hi' : Nat) (g : Float^[2, 2, 3]) (u : Float^[n, m, 3]) :
    Tensor (Float^⟦3⟧) (Fin (n + 2 + 2) × Fin (m + 2 + 2)) :=
  fill2 lo hi lo' hi' g u

end NumLean.Tests.KernelLang.Host.HaloFill
