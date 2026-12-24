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
# A per-element kernel on two axes that stores into a buffer it reads at `x[i, j]`

`bxK` is a half step of a Yee scheme: the work item `(i, j)` computes `bx[i, j] - ay * (ez[i, jn] - ez[i, j])`
(`jn` the next index, periodic), and the result is the storage of `bx`.

* the in-place check accepts `bx[i, j]` at the indices of the launch with the flag `ax` (`Body.ownLoads … true`), the
  check without it does not; `bx[j, i]`, or `bx[i, j]` with `i` shadowed, is refused;
* `bxUpdate`: the launch in place (`ElemKernel.runFlatInPlace`, the proof by `ElemKernel.Lemmas.inPlace_of_ownLoadsAx`,
  the extents by `rfl`);
* `run` (the group `KernelLang.InPlaceAxes.run`): on a 7 × 5 grid at `Float64` against plain Lean, bit for bit.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.InPlaceAxes

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- `bx[i, j] - ay * (ez[i, jn] - ez[i, j])`, `jn` the next index along `j` (periodic). -/
def bxK : ElemKernel .real := kernel% (ny : int) (ay : real) [bx[_bm, _bn], ez[_em, _en]] : real @[i < _nx, j < _ny] =>
  let jn := select(j + 1 < ny, j + 1, 0)
  return bx[i, j] - ay * (ez[i, jn] - ez[i, j])

/-- The transposed load: not the own element. -/
def bxT : ElemKernel .real := kernel% [bx[_bm, _bn]] : real @[i < _nx, j < _ny] =>
  return bx[j, i]

set_option linter.unusedVariables false in
/-- `i` shadowed by a local: not the index of the work item. -/
def bxS : ElemKernel .real := kernel% [bx[_bm, _bn]] : real @[i < _nx, j < _ny] =>
  let mut s : real := 0
  for i in [0 : 2] do
    s := s + bx[i, j]
  return s

example : bxK.body.ownLoads 0 1 true = true := rfl
example : bxK.body.ownLoads 0 1 = false := rfl
example : bxT.body.ownLoads 0 1 true = false := rfl
example : bxS.body.ownLoads 0 1 true = false := rfl

/-- The update of `bx`, one launch over the grid, in place. -/
def bxUpdate {R Rs : Type} [RealModelOps R Rs] {nx ny : Nat} (ay : R) (bx ez : R^[nx, ny]) :
    Tensor R (Fin (nx * ny)) :=
  bxK.runFlatInPlace ((ny : Int), ay, ()) (AnyBuf.ofTensor bx, AnyBuf.ofTensor ez, ()) [nx, ny] .here
    (ElemKernel.Lemmas.inPlace_of_ownLoadsAx bxK _ _ _ .here _ rfl rfl)

def run : IO Unit := do
  let nx := 7
  let ny := 5
  let bx : Float64^[nx, ny] := Tensor.ofFn fun (i, j) => Util.g64 1 (i.val * ny + j.val)
  let ez : Float64^[nx, ny] := Tensor.ofFn fun (i, j) => Util.g64 2 (i.val * ny + j.val)
  let ay : Float64 := 0.375
  let y := bxUpdate ay bx ez
  for i in List.finRange nx do
    for j in List.finRange ny do
      let jn : Fin ny := ⟨(j.val + 1) % ny, Nat.mod_lt _ (by decide)⟩
      let ref := bx[(i, j)] - ay * (ez[(i, jn)] - ez[(i, j)])
      let g : Fin (nx * ny) := ⟨i.val * ny + j.val, by omega⟩
      check (y[g].toBits == ref.toBits) s!"InPlaceAxes: bxUpdate at ({i}, {j}): {y[g]} and {ref}"

end NumLean.Tests.KernelLang.InPlaceAxes
