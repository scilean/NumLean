/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util

/-!
# Kernel functions specified at a model: `kernel_fn … at RealModelOps`

Downstream code states its functions over a model `[RealModelOps R Rs]`, as Lanyon's `Lanyon.Euler.pressure γ U`.
`pressure` and `soundSpeed` here are such functions (copies of Lanyon's, over `R^⟦3⟧`), and the specifications of
`pressureMK` and `soundSpeedMK` are those functions (a `KProcM`, `Kernel/ModelProc.lean`); `soundSpeedMK` calls
`pressureMK`, a procedure at a model calling one.

* `speedK`: a kernel that calls `soundSpeedMK`; `speedK_triple`: **its value at every model is
  `soundSpeed γ (cell)`**, by `vcgen` with the rule of `KProcM` (the recipe of the other kernels);
* `run` (the group `KernelLang.NotationModelSpecs.run`): `speedK` on the host at `Float64` against the kernel
  written out, 1000 cells.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.NotationModelSpecs

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang
open Std.WP Lean.Order

set_option experimental.vcgen true

section
variable {R Rs : Type} [RealModelOps R Rs]

/-- The pressure `(γ - 1)(E - m²/(2ρ))` of a cell `(ρ, m, E)`, over a model (as `Lanyon.Euler.pressure`). -/
def pressure (γ : R) (U : R^⟦3⟧) : R :=
  (γ - 1) * (U[2] - U[1] * U[1] / (2 * U[0]))

/-- The sound speed `√(γ p/ρ)`, over a model (as `Lanyon.Euler.soundSpeed`). -/
def soundSpeed (γ : R) (U : R^⟦3⟧) : R :=
  ROps.sqrt (γ * pressure γ U / U[0])

theorem vcomp3 (v : R^⟦3⟧) : vcomp v 0 = v[0] ∧ vcomp v 1 = v[1] ∧ vcomp v 2 = v[2] :=
  ⟨Expr.Lemmas.vcomp_vec v 0, Expr.Lemmas.vcomp_vec v 1, Expr.Lemmas.vcomp_vec v 2⟩

end

/-- The pressure, specified by the function over the model. -/
kernel_fn pressureMK (γ : real) (U : real[3]) : real at RealModelOps where
  spec := pressure γ U
  impl := return (γ - 1) * (U[2] - U[1] * U[1] / (2 * U[0]))
  correct := by
    intro R Rs _ S Γ c ρ bs xs ds
    -- the `1` of `pressure` is `((1 : ℕ) : R)` at a model (its numerals are casts), a law of the model
    simp only [Stmt.eval, kernel_eval, (vcomp3 _).1, (vcomp3 _).2.1, (vcomp3 _).2.2, pressure,
      RealModelOps.natCast_one]
    rfl

/-- The sound speed, by a call of `pressureMK`. -/
kernel_fn soundSpeedMK (γ : real) (U : real[3]) : real at RealModelOps where
  spec := soundSpeed γ U
  impl := return sqrt(γ * pressureMK(γ, U) / U[0])
  correct := by
    intro R Rs _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval, KProcM.Lemmas.eval_impl, pressureMK.spec_apply, (vcomp3 _).1]
    rfl

/-- The sound speed of every cell. -/
@[kernel_body] def speedK : ElemKernel .real := kernel% (γ : real) [u] =>
  let U := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  return soundSpeedMK(γ, U)

-- A call of a procedure at a model, as the editor prints it.
/--
info: NumLean.Tests.KernelLang.NotationModelSpecs.speedK.body_eq :
  speedK.body =
    kbody%
      let x₀ := vec(b₀[3 * gid], b₀[3 * gid + 1], b₀[3 * gid + 2])
      let x₁ := p₀
      let x₂ := x₀
      let x₃ := soundSpeedMK(x₁, x₂)
      return x₃
-/
#guard_msgs in #check speedK.body_eq

-- a `KFun` cannot call a procedure at a model (its `correct` holds at every `ROps`, where `soundSpeedMK` says
-- nothing): refused at the call
/-- error: 'soundSpeedMK' is specified at 'RealModelOps': only a kernel or a 'kernel_fn … at RealModelOps' may call it -/
#guard_msgs in
kernel_fn speedNotModelK (γ : real) (U : real[3]) : real where
  spec := γ
  impl := return soundSpeedMK(γ, U)
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    sorry

/-- The same, written out. -/
def speedLongK : ElemKernel .real := kernel% (γ : real) [u] =>
  let U := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  return sqrt(γ * ((γ - 1) * (U[2] - U[1] * U[1] / (2 * U[0]))) / U[0])

/-- **The value of a work item of `speedK` at every model.** -/
theorem speedK_triple {R Rs : Type} [RealModelOps R Rs] {eposts : EStack⟨⟩} (c : Ctx R speedK.sig) :
    Triple (Body.At.mk (c := c) speedK.body) (fun _ => True)
      (fun v _ => v = soundSpeed c.params.1
        (SmallTensor.ofFn1 ![c.bufs.1.read (3 * c.gid), c.bufs.1.read (3 * c.gid + 1),
          c.bufs.1.read (3 * c.gid + 2)])) eposts := by
  rw [speedK.body_eq]
  vcgen
  simp only [kernel_eval] at *
  simp only [*]

/-- The host launches at `Float64`: the entries that differ from the kernel written out. -/
def mismatches (n : Nat) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (3 * n) =>
    let g := Util.g64 19 i.val
    if i.val % 3 = 0 then 1.0 + 0.2 * g else if i.val % 3 = 2 then 2.5 + 0.2 * g else 0.3 * g
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  let p : Env Float64 speedK.sig.params := (1.4, ())
  mism64 (speedK.runFlat p ins [n]).data.toArray (speedLongK.runFlat p ins [n]).data.toArray

def run : IO Unit := do
  for n in [1, 7, 1000] do
    let m := mismatches n
    check (m == 0) s!"NotationModelSpecs: n = {n}: {m} entries differ from the kernel written out"

#eval run

end NumLean.Tests.KernelLang.NotationModelSpecs
