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
# Kernel functions with buffer arguments and several results

`kernel_fn f [u] (j : int) : τ` (a buffer argument) and `kernel_fn f (a b : real) : (real, real)` (two results)
declare kernel procedures (`KProc`, `IR/KProc.lean`). A kernel calls them as `f(u, j)` and `let (s, d) := f(a, b)`;
so does a kernel function (`pairK`, `normK`).

* `cell3K`: the cell `j` of a buffer of three scalars per cell, `cellAt u j`; `pairK` two cells, by two calls of it;
* `sumDiffK`: the sum and the difference; `normK` (a `KFun`) calls it;
* `stageK`: a kernel with these calls; `stageK_triple`: **its value in every model, by `vcgen`** (one rule for every
  procedure, `KProc.Lemmas.spec_impl`); `stageLongK` is the same kernel written out;
* `run` (the group `KernelLang.NotationProcs.run`): `stageK` and `stageLongK` on the host, same bits, 1000 cells.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.NotationProcs

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang
open Std.WP Lean.Order

set_option experimental.vcgen true

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The vector `(a, b, c)`. -/
def vec3Of (a b c : R) : SmallTensor R h(3) :=
  ⊞ k => if k.val = 0 then a else if k.val = 1 then b else c

omit [ROps R] in
/-- A vector literal of the kernel is `vec3Of`. -/
theorem ofFn1_eq_vec3Of (a b c : R) : SmallTensor.ofFn1 ![a, b, c] = vec3Of a b c := by
  refine SmallTensor.Lemmas.ext_nat fun k hk => ?_
  interval_cases k <;> simp [vec3Of, SmallTensor.ofFn1]

@[simp] theorem vcomp_vec3Of_zero (a b c : R) : vcomp (vec3Of a b c) 0 = a := by
  simpa [vec3Of] using Expr.Lemmas.vcomp_vec (vec3Of a b c) 0

@[simp] theorem vcomp_vec3Of_one (a b c : R) : vcomp (vec3Of a b c) 1 = b := by
  simpa [vec3Of] using Expr.Lemmas.vcomp_vec (vec3Of a b c) 1

@[simp] theorem vcomp_vec3Of_two (a b c : R) : vcomp (vec3Of a b c) 2 = c := by
  simpa [vec3Of] using Expr.Lemmas.vcomp_vec (vec3Of a b c) 2

/-- The cell `j` of a buffer of three scalars per cell. -/
def cellAt (u : BufView R .real) (j : Int) : SmallTensor R h(3) :=
  vec3Of (u.read (3 * j)) (u.read (3 * j + 1)) (u.read (3 * j + 2))

/-- The cell `j` of the buffer `u`: a buffer argument. -/
kernel_fn cell3K [u] (j : int) : real[3] where
  spec := cellAt u j
  impl := return vec(u[3 * j], u[3 * j + 1], u[3 * j + 2])
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval, ofFn1_eq_vec3Of, cellAt]

/-- The sum and the difference: two results. -/
kernel_fn sumDiffK (a b : real) : (real, real) where
  spec := (a + b, a - b)
  impl := return (a + b, a - b)
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval]

/-- The cells `j` and `j + 1`: a procedure that calls a procedure, with its buffer. -/
kernel_fn pairK [u] (j : int) : (real[3], real[3]) where
  spec := (cellAt u j, cellAt u (j + 1))
  impl := return (cell3K(u, j), cell3K(u, j + 1))
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval, KProc.Lemmas.eval_impl]

/-- The product of the sum and the difference: a kernel function (`KFun`) that calls a procedure. -/
kernel_fn normK (a b : real) : real where
  spec := (a + b) * (a - b)
  impl :=
    let (s, d) := sumDiffK(a, b)
    return s * d
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, KProc.Lemmas.eval_impl]

/-- A kernel with the calls: the cell, its sum and difference of the first two scalars, the norm of the cells `gid / 2` and
`gid / 2 + 1` (in the buffer for two cells or more). -/
@[kernel_body] def stageK : ElemKernel (.vec 3) := kernel% (n : int) [u] : real[3] =>
  let a := cell3K(u, gid)
  let (s, d) := sumDiffK(a[0], a[1])
  let (b, e) := pairK(u, gid / 2)
  return vec(s, d, a[2] + normK(b[0], e[2]))

-- The calls as the editor prints them: one result `let x := f(…)`, several `let (x, y) := f(…)`.
/--
info: NumLean.Tests.KernelLang.NotationProcs.stageK.body_eq :
  stageK.body =
    kbody%
      let x₀ := gid
      let x₁ := cell3K(b₀, x₀)
      let x₂ := x₁
      let x₃ := x₂[0]
      let x₄ := x₂[1]
      let (x₅, x₆) := sumDiffK(x₃, x₄)
      let x₇ := gid / 2
      let (x₈, x₉) := pairK(b₀, x₇)
      let x₁₀ := x₈[0]
      let x₁₁ := x₉[2]
      let x₁₂ := normK(x₁₀, x₁₁)
      return vec(x₅, x₆, x₂[2] + x₁₂)
-/
#guard_msgs in #check stageK.body_eq

/-- The same kernel written out. -/
def stageLongK : ElemKernel (.vec 3) := kernel% (n : int) [u] : real[3] =>
  let a := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  let j := gid / 2
  let b := vec(u[3 * j], u[3 * j + 1], u[3 * j + 2])
  let e := vec(u[3 * (j + 1)], u[3 * (j + 1) + 1], u[3 * (j + 1) + 2])
  return vec(a[0] + a[1], a[0] - a[1], a[2] + (b[0] + e[2]) * (b[0] - e[2]))

/-- **The value of a work item of `stageK`, in every model**, by `vcgen`: the calls are read through their
specifications (`/` of the kernel truncates, `Int.tdiv`). -/
theorem stageK_triple {eposts : EStack⟨⟩} (c : Ctx R stageK.sig) :
    Triple (Body.At.mk (c := c) stageK.body) (fun _ => True)
      (fun v _ => v = let a := cellAt c.bufs.1 c.gid
        let b := cellAt c.bufs.1 ((c.gid : Int).tdiv 2)
        let e := cellAt c.bufs.1 ((c.gid : Int).tdiv 2 + 1)
        vec3Of (vcomp a 0 + vcomp a 1) (vcomp a 0 - vcomp a 1) (vcomp a 2 + (vcomp b 0 + vcomp e 2) * (vcomp b 0 - vcomp e 2)))
      eposts := by
  rw [stageK.body_eq]
  vcgen
  simp only [kernel_eval] at *
  simp only [*, ofFn1_eq_vec3Of]

/-- error: 'sumDiffK' has 2 results: bind them with 'let (x, …) := sumDiffK(…)' -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] => return sumDiffK(u[gid], 1.0) + 1.0

/-- error: the function has 2 results: return them as a tuple, return (e₁, …) -/
#guard_msgs in
kernel_fn oneOfTwoK (a : real) : (real, real) where
  spec := (a, a)
  impl := return a
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval]

/-- `stageK` and `stageLongK` on the host at `Float64`: the entries that differ. -/
def mismatches (n : Nat) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (3 * n) => Util.g64 7 i.val
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  let short := (stageK.runFlat ((n : Int), ()) ins [n]).data.toArray
  let long := (stageLongK.runFlat ((n : Int), ()) ins [n]).data.toArray
  mism64 short long

def run : IO Unit := do
  for n in [2, 5, 1000] do
    let m := mismatches n
    check (m == 0) s!"NotationProcs: n = {n}: {m} entries differ from the kernel written out"

#eval run

end NumLean.Tests.KernelLang.NotationProcs
