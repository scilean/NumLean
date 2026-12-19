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
# A stage of a conservation law as a work-group program: faces once, in shared memory

Lanyon's K5 stage (`Lanyon/Euler/Internal/Impl/StageGroup.lean`, `eulerMinmodG`), reduced: three scalars per cell,
periodic neighbours, and the face function `faceK` in the place of the reconstruction and the Rusanov flux (a
kernel function, so the proofs read it through its specification only). `stageG L` is a group of `L` work items
that owns the cells `g (L - 1) … g (L - 1) + L - 2`:

* step 0: the work item `lid` computes the face `j = g (L - 1) + lid` from the cells `j - 2 … j + 1`;
* step 1: it stores the face at `s[3 lid … 3 lid + 2]`;
* step 2: the work item `lid < L - 1` with `j < n` stores the new cell `j`, `u_j + τ (-1/h (F_{j+1} - F_j))`, from
  the shared faces `lid` and `lid + 1`.

`stageK` is the same stage as a per-element kernel (every face computed twice), the reference of the bits.

`run`: the stores of `stageG` by the reference semantics are those of `stageK`, bit for bit, at `Float64`, on
1–17 cells and groups of 2, 3 and 8 work items.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.GroupStage

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- The face from the four cells around it (a stand-in for a numerical flux). -/
kernel_fn faceK (a : real[3]) (b : real[3]) (c : real[3]) (d : real[3]) : real[3] where
  spec := vzip RBin.sub.eval (vzip RBin.add.eval b c) (vzip RBin.sub.eval d a)
  impl := return (b + c) - (d - a)
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- The stage as a work-group program of `L` work items, each face once (module documentation). -/
def stageG (L : Nat) : Kernel := kernel% (n : int) (h τ : real) [u] -> [out] shared [s[3 * L]] items L =>
  let j := gid * ↑(L - 1) + lid
  let jm2 := (j - 2 + 2 * n) % n
  let jm1 := (j - 1 + 2 * n) % n
  let j0 := (j + 2 * n) % n
  let jp1 := (j + 1 + 2 * n) % n
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * j0], u[3 * j0 + 1], u[3 * j0 + 2])
  let d := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  let f := faceK(a, b, c, d)
  syncgroup
  s[3 * lid] := f[0]
  s[3 * lid + 1] := f[1]
  s[3 * lid + 2] := f[2]
  syncgroup
  if lid < ↑(L - 1) then
    if gid * ↑(L - 1) + lid < n then
      let fL := vec(s[3 * lid], s[3 * lid + 1], s[3 * lid + 2])
      let fR := vec(s[3 * lid + 3], s[3 * lid + 4], s[3 * lid + 5])
      let r := c + τ * (-1 / h * (fR - fL))
      out[3 * (gid * ↑(L - 1) + lid)] := r[0]
      out[3 * (gid * ↑(L - 1) + lid) + 1] := r[1]
      out[3 * (gid * ↑(L - 1) + lid) + 2] := r[2]

/-- The same stage, one work item per cell, both faces computed by the work item. -/
def stageK : ElemKernel (.vec 3) := kernel% (n : int) (h τ : real) [u] : real[3] =>
  let jm2 := (gid - 2 + 2 * n) % n
  let jm1 := (gid - 1 + 2 * n) % n
  let j0 := (gid + 2 * n) % n
  let jp1 := (gid + 1 + 2 * n) % n
  let jp2 := (gid + 2 + 2 * n) % n
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * j0], u[3 * j0 + 1], u[3 * j0 + 2])
  let d := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  let e := vec(u[3 * jp2], u[3 * jp2 + 1], u[3 * jp2 + 2])
  let fL := faceK(a, b, c, d)
  let fR := faceK(b, c, d, e)
  return c + τ * (-1 / h * (fR - fL))

/-- The number of groups of `L` work items over `n` cells, `L - 1` cells each. -/
def groupCount (L n : Nat) : Nat := (n + L - 2) / (L - 1)

/-- The stores of the reference semantics of `stageG L` against the elements of `stageK`, at `Float64`. -/
def mismatches (L n : Nat) : Nat := Id.run do
  let xs : Array Float64 := Array.ofFn fun i : Fin (3 * n) => Util.g64 5 i.val
  let u : BufView Float64 .real := { size := xs.size, get := fun j => xs.getD j 0 }
  let h : Float64 := 0.125
  let τ : Float64 := 0.01
  let ws := (stageG L).outStores (R := Float64) ((n : Int), (h, (τ, ()))) (u, ()) [groupCount L n] 0
  let want : List (Int × Float64) := (List.range (3 * n)).map fun d =>
    ((d : Int), Ty.scalar (.vec 3) (stageK.evalAt (R := Float64) ((n : Int), (h, (τ, ()))) (u, ()) (d / 3) [n]) (d % 3))
  if ws.length != want.length then return ws.length + want.length + 1
  return (ws.zip want).foldl (fun acc (w, r) => if w.1 == r.1 && w.2.toBits == r.2.toBits then acc else acc + 1) 0

def run : IO Unit := do
  for L in [2, 3, 8] do
    for n in [1, 2, 5, 17] do
      let m := mismatches L n
      check (m == 0) s!"GroupStage: L = {L}, n = {n}: {m} stores differ from the per-element stage"

#eval run

end NumLean.Tests.KernelLang.GroupStage
