/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# Launches inside a generic definition

The operations of a time step as a structure of functions, generic in the scalar and the size (the shape of the stage operations of
SciLeanAll): every launch stands in a lambda of `genericOps`, so whatever it builds that is no constant is built at every launch.
`handOps` has the same launches as definitions at `Float64`, one each. `VecOps` has launches whose entries are small tensors and whose
kernels are arguments of a library function (`libOps`): there the extent `m` of an entry, a part of the kernel object's type, is a
variable of the lambda, and the compiler of Lean cannot make the object a constant by itself.
-/

@[expose] public section

namespace NumLean.Benchmarks.Host.KernelLaunchBench

open NumLean NumLean.Tensor

/-- The operations of a step: a launch into a fresh tensor, a map, an update in place, and two reductions. -/
structure StepOps (R : Type) {Rs : Type} [RealModelOps R Rs] (n : Nat) where
  /-- One launch of a flux difference with a limited slope. -/
  stage : R → R^[n] → R^[n]
  /-- A map. -/
  scale : R → R^[n] → R^[n]
  /-- An update in place that reads another tensor. -/
  relax : R → R^[n] → R^[n] → R^[n]
  /-- The largest speed. -/
  speed : R^[n + 1] → R
  /-- A sum. -/
  total : R^[n] → R

variable {R Rs : Type} [RealModelOps R Rs]

/-- A limited slope. -/
@[inline] def slope (a b c : R) : R := ROps.max 0 (ROps.min (b - a) (c - b)) + ROps.min 0 (ROps.max (b - a) (c - b))

/-- The flux at a face, from its two states and their slopes. -/
@[inline] def faceFlux (a sa b sb : R) : R :=
  let l := a + sa / 2
  let r := b - sb / 2
  (l * l / 2 + r * r / 2) / 2 - ROps.max (ROps.abs l) (ROps.abs r) * (r - l) / 2

/-- One cell of a step of Burgers' equation on a periodic grid. -/
@[inline] def stageCell {n : Nat} (t : R) (u : R^[n]) (i : Fin n) : R :=
  let at' (k : Nat) : R := u[(⟨if i.val + k < n then i.val + k else 0, by split <;> omega⟩ : Fin n)]
  let a := at' 0
  let b := at' 1
  let c := at' 2
  let d := at' 3
  let e := at' 4
  c - t * (faceFlux c (slope b c d) d (slope c d e) - faceFlux b (slope a b c) c (slope b c d))

/-- **The operations, generic**: the launches are inside lambdas. -/
@[jit_precompile Float64]
def genericOps {n : Nat} : StepOps R n where
  stage := fun t u => Tensor.ofFnK fun i => stageCell t u i
  scale := fun a u => u.map fun v => a * v + 1
  relax := fun a u v => u.updateK fun j x => x + a * (v[j] - x)
  speed := fun u => u.mapMax ROps.abs
  total := fun u => u.mapSum fun v => v * v

/-- Two stages whose entries are small tensors. -/
structure VecOps (R : Type) {Rs : Type} [RealModelOps R Rs] (m n : Nat) where
  /-- One step from `u`. -/
  euler : R → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n)
  /-- A step from `v`, combined with `u`. -/
  combine : R → R → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n)

/-- **The stages of any cell function**, whose kernels are compiled where it is used. -/
@[inline, jit_unfold] def libOps {m n : Nat} (cell : R → Tensor (R^⟦m⟧) (Fin n) → Fin n → R^⟦m⟧)
    (join : R → R → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n) → Fin n → R^⟦m⟧)
    (kE : ∀ (t : R) (u : Tensor (R^⟦m⟧) (Fin n)), KernelLang.OfFnKernel R (cell t u))
    (kC : ∀ (a t : R) (u v : Tensor (R^⟦m⟧) (Fin n)), KernelLang.OfFnKernel R (join a t u v)) : VecOps R m n where
  euler := fun t u => Tensor.ofFnK _ (kE t u)
  combine := fun a t u v => Tensor.ofFnK _ (kC a t u v)

/-- A rotation of the entry by a step of `t`. -/
@[inline] def rotCell {n : Nat} (t : R) (u : Tensor (R^⟦2⟧) (Fin n)) (i : Fin n) : R^⟦2⟧ :=
  let p := u[i][(0 : Fin 2)]
  let q := u[i][(1 : Fin 2)]
  ⊞ (k : Fin 2) => if k.val = 0 then p + t * q else q - t * p

/-- The step of `rotCell` from `v`, combined with `u`. -/
@[inline] def rotJoin {n : Nat} (a t : R) (u v : Tensor (R^⟦2⟧) (Fin n)) (i : Fin n) : R^⟦2⟧ :=
  let p := v[i][(0 : Fin 2)]
  let q := v[i][(1 : Fin 2)]
  ⊞ (k : Fin 2) => a * u[i][k] + (if k.val = 0 then p + t * q else q - t * p)

/-- `libOps` at `rotCell`, generic. -/
@[jit_precompile Float64]
def genericVec {n : Nat} : VecOps R 2 n :=
  libOps (fun t u i => rotCell t u i) (fun a t u v i => rotJoin a t u v i) (by intro t u; compile_ofFn)
    (by intro a t u v; compile_ofFn)

@[noinline, jit_precompile] def handEuler {n : Nat} (t : Float) (u : Tensor (Float^⟦2⟧) (Fin n)) : Tensor (Float^⟦2⟧) (Fin n) :=
  Tensor.ofFnK fun i => rotCell t u i
@[noinline, jit_precompile] def handCombine {n : Nat} (a t : Float) (u v : Tensor (Float^⟦2⟧) (Fin n)) :
    Tensor (Float^⟦2⟧) (Fin n) :=
  Tensor.ofFnK fun i => rotJoin a t u v i

/-- The stages at `Float64`, each a definition of its own. -/
def handVec {n : Nat} : VecOps Float 2 n where
  euler := handEuler
  combine := handCombine

@[noinline, jit_precompile] def handStage {n : Nat} (t : Float) (u : Float^[n]) : Float^[n] := Tensor.ofFnK fun i => stageCell t u i
@[noinline, jit_precompile] def handScale {n : Nat} (a : Float) (u : Float^[n]) : Float^[n] := u.map fun v => a * v + 1
@[noinline, jit_precompile] def handRelax {n : Nat} (a : Float) (u v : Float^[n]) : Float^[n] :=
  u.updateK fun j x => x + a * (v[j] - x)
@[noinline, jit_precompile] def handSpeed {n : Nat} (u : Float^[n + 1]) : Float := u.mapMax ROps.abs
@[noinline, jit_precompile] def handTotal {n : Nat} (u : Float^[n]) : Float := u.mapSum fun v => v * v

/-- The operations at `Float64`, each a definition of its own. -/
def handOps {n : Nat} : StepOps Float n where
  stage := handStage
  scale := handScale
  relax := handRelax
  speed := handSpeed
  total := handTotal

end NumLean.Benchmarks.Host.KernelLaunchBench
