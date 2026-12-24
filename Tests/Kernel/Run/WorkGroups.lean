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
# Work-group programs: the reference semantics

`demo` is built from the IR directly; `demoN` is the same program in the notation (`kernel%` with outputs). Four
work items and one shared array `s` of four reals; the stores are ordinary statements of the steps. With
`i = 4 gid + lid` the position of the work item `lid` of the group `gid`:

* a private variable `acc := 0`;
* a step that stores `s[lid] := x[i]`;
* two steps in a uniform loop over `t = 0, 1`: `acc := acc + s[(lid + t) % 4]`;
* a last step with the store `out[i] := acc`.

So the work item `lid` of the group `g` writes `x[4 g + lid] + x[4 g + (lid + 1) % 4]`: it reads what its neighbour
stored in an earlier step, and keeps its sum in a private variable across the steps.

In a work-group program `gid` is the position of the **group**, so the programs write `gid * 4 + lid` for the
position of the work item. `demoN_outKeys` states the destinations of the scalar stores (`Write.scalarsAt`) of a
group.

The test checks the reference semantics (`Kernel.stores`) and `Kernel.run` on host tensors against plain Lean. The
printed kernel on the device, its barriers and vector loads are tested in NumLeanOpenCL.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.WorkGroups

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

def demo : Kernel where
  sig := { params := [], bufs := [.real], outs := [.real] }
  shared := [.real]
  sharedSizes := [4]
  groupAxes := [4]
  body :=
    .letMut (.litNat 0) <|
    .seq (.step (.store .here (.param .here)
      (.load (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 4)) (.param .here))))) <|
    .seq (.forRange (.litInt 0) (.litInt 2)
      (.step (.assign .here (.rbin .add (.var .here)
        (.load .here (.ibin .mod (.ibin .add (.param .here) (.param (.there .here))) (.litInt 4))))))) <|
    .step (.store (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 4)) (.param .here)) (.var .here))

/-- The same program in the notation. -/
def demoN : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  let mut acc : real := 0
  s[lid] := x[gid * 4 + lid]
  syncgroup
  for t in [0:2] do
    acc := acc + s[(lid + t) % 4]
    syncgroup
  out[gid * 4 + lid] := acc

/-! ### The launch is independent

The proof that `Kernel.run` demands, for every input and every number of groups. It does not run the program:
the steps are checked one by one (`raceFree_of_allSteps`), and the destinations of the output stores are read off
the last step. -/

section Independence

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

open NumLean.KernelLang.Prog.Lemmas

/-- Every step of `demoN` is safe: the first stores `s[lid]`, the others store to no shared array. -/
theorem demoN_stepsSafe (x : BufView R .real) (groups g : Nat) :
    demoN.body.AllSteps (fun s => Stmt.StepSafe (R := R) 4 [groups] () (x, ()) g s) := by
  simp only [demoN, Prog.AllSteps]
  refine ⟨?_, ⟨stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩,
    stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  refine stepSafe_of_disjoint _ _ _ _ _ _ ?_ ?_
  · intro δ sh ρ lid
    rw [sharedKeysAll_eq]
    simp [Stmt.writes, Var.idx]
  · intro δ sh ρ ρ' lid lid' k hk hk'
    rw [sharedKeysAll_eq] at hk hk'
    simp [Stmt.writes, Var.idx, Expr.eval, stepCtx, Env.get] at hk hk'
    have h := hk.symm.trans hk'
    simp only [Prod.mk.injEq, true_and] at h
    exact Fin.ext (by exact_mod_cast h)

/-- The destinations of the output stores of the group `g`: its four work items store at `4 g + lid`. -/
theorem demoN_outKeys (x : BufView R .real) (groups g : Nat) :
    ((demoN.evalGroup (R := R) () (x, ()) [groups] g).flatMap (Write.scalarsAt 0)).map Prod.fst
      = (List.finRange 4).map fun lid => ((g * 4 + lid.val : Nat) : Int) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
  simp only [demoN, eval_seq, out_eval_letMut, eval_skip]
  rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide)]
  simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ, axesSize,
    IBin.eval, Env.get]

/-- **The launch of `demoN` is independent**, for every input, number of groups and output size. -/
theorem demoN_independent (x : BufView R .real) (groups m : Nat) :
    demoN.Independent (R := R) () (x, ()) [groups] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (demoN_stepsSafe x groups g) () _) ?_
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g _ => ?_) (fun i _ j _ a ha b hb _ hab => ?_)
  · -- one group: four different destinations
    have hk := demoN_outKeys x groups g
    unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [hk]
    refine (List.nodup_finRange 4).map fun a b h => Fin.ext ?_
    simp only [Int.natCast_inj] at h
    omega
  · -- two groups: the destination gives the group
    have ha' : a.1 ∈ (List.finRange 4).map fun lid => ((i * 4 + lid.val : Nat) : Int) :=
      demoN_outKeys x groups i ▸ List.mem_map_of_mem ha
    have hb' : b.1 ∈ (List.finRange 4).map fun lid => ((j * 4 + lid.val : Nat) : Int) :=
      demoN_outKeys x groups j ▸ List.mem_map_of_mem hb
    obtain ⟨la, _, ea⟩ := List.mem_map.mp ha'
    obtain ⟨lb, _, eb⟩ := List.mem_map.mp hb'
    have := la.isLt
    have := lb.isLt
    omega

/-- The same through `Kernel.Lemmas.independent_of_groups`: each group on its own, and the destination of a store
gives its group. -/
theorem demoN_independent_groups (x : BufView R .real) (groups m : Nat) :
    demoN.Independent (R := R) () (x, ()) [groups] m := by
  refine Kernel.Lemmas.independent_of_groups
    (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (demoN_stepsSafe x groups g) () _) (fun g _ => ?_)
    (fun i j _ _ a ha b hb _ hab => ?_)
  · unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [demoN_outKeys x groups g]
    refine (List.nodup_finRange 4).map fun a b h => Fin.ext ?_
    simp only [Int.natCast_inj] at h
    omega
  · obtain ⟨la, _, ea⟩ := List.mem_map.mp (demoN_outKeys x groups i ▸ List.mem_map_of_mem ha :
      a.1 ∈ (List.finRange 4).map fun lid => ((i * 4 + lid.val : Nat) : Int))
    obtain ⟨lb, _, eb⟩ := List.mem_map.mp (demoN_outKeys x groups j ▸ List.mem_map_of_mem hb :
      b.1 ∈ (List.finRange 4).map fun lid => ((j * 4 + lid.val : Nat) : Int))
    have := la.isLt
    have := lb.isLt
    omega

end Independence

/--
info: 'NumLean.Tests.KernelLang.WorkGroups.demoN_independent' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms demoN_independent

/--
info: 'NumLean.Tests.KernelLang.WorkGroups.demoN_independent_groups' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
-/
#guard_msgs in #print axioms demoN_independent_groups

/-- Vector loads: from a shared array, from the input inside it (the vector `gid`), and from the input at a
vector that is outside it for the last group (`gid + 1`: its elements are zero). -/
def vdemo : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid] * 2.0
  syncgroup
  let u : real[4] := vload(s, 4, 0)
  let w : real[4] := vload(x, 4, gid)
  let z : real[4] := vload(x, 4, gid + 1)
  out[gid * 4 + lid] := (u[0] - u[1]) + u[2] * u[3] + w[3 - lid] + z[lid] * 0.5

/-- The stores of reals of a list of stores, as pairs of a destination and a value. -/
def realStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {O : List Ty}
    (ws : List (Write R O)) : List (Int × R) :=
  ws.map fun w =>
    match w with
    | { τ := .real, idx := i, val := v, .. } => (i, v)
    | { idx := i, .. } => (i, 0)

def run : IO Unit := do
  let groups := 3
  let xs : Array Float64 := Array.ofFn fun j : Fin (4 * groups) => Util.g64 5 j.val
  let x : BufView Float64 .real := { size := xs.size, get := fun j => xs.getD j 0 }
  let ws := realStores (demo.stores (R := Float64) () (x, ()) [groups])
  let want : List (Int × Float64) := (List.range (4 * groups)).map fun (i : Nat) =>
    (Int.ofNat i, (0 + xs.getD i 0) + xs.getD (i / 4 * 4 + (i % 4 + 1) % 4) 0)
  check (ws.length == want.length && (ws.zip want).all (fun (a, b) => a.1 == b.1 && a.2.toBits == b.2.toBits))
    "WorkGroups: the reference semantics of the demo program is wrong"
  -- the program written in the notation issues the same stores
  let wsN := realStores (demoN.stores (R := Float64) () (x, ()) [groups])
  check (wsN.length == ws.length && (wsN.zip ws).all (fun (a, b) => a.1 == b.1 && a.2.toBits == b.2.toBits))
    "WorkGroups: the program in the notation differs from the one built from the IR"
  -- `Kernel.run` itself, with the proof of independence, on host tensors
  let m := 4 * groups
  let xH : Float64^[m] := Tensor.ofFn fun i => xs.getD i.val 0
  let yH : Float64^[m] := demoN.run () (AnyBuf.ofTensor xH, ()) [groups] (Util.zeros m)
    (demoN_independent _ groups m)
  let y := yH.data.toArray
  check (y.size == want.length && (y.toList.zip want).all (fun (a, b) => a.toBits == b.2.toBits))
    "WorkGroups: Kernel.run differs from the reference"
  -- two axes: the tiled product with `3 x 3` work-groups on a `2 x 3` grid of groups, extents that are no
  -- multiples of the tile; the reference semantics and the launch on host tensors against the fold over `k`
  let (ts, I, J, K) := (3, 5, 7, 4)
  let gdims := [(I + ts - 1) / ts, (J + ts - 1) / ts]
  let aH : Float32^[I * K] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 31 + 7) % 23) * 0.125 - 1
  let bH : Float32^[K * J] := Tensor.ofFn fun i => Float32.ofNat ((i.val * 13 + 5) % 19) * 0.25 - 2
  let aV : BufView Float32 .real := { size := I * K, get := fun j => aH.data.toArray.getD j 0 }
  let bV : BufView Float32 .real := { size := K * J, get := fun j => bH.data.toArray.getD j 0 }
  let fold : Array Float32 := Array.ofFn fun (p : Fin (I * J)) => Gemm.entry aV bV J K (p.val / J) (p.val % J) K
  let wsG := realStores
    ((gemmTiled ts).stores (R := Float32) ((I : Int), ((J : Int), ((K : Int), ()))) (aV, (bV, ())) gdims)
  check (wsG.length == I * J && wsG.all (fun (i, v) => v.toBits == (fold.getD i.toNat 0).toBits))
    "WorkGroups: the reference semantics of the tiled product is not the fold over k"
  let cH : Float32^[I * J] := (gemmTiled ts).run ((I : Int), ((J : Int), ((K : Int), ())))
    (AnyBuf.ofTensor aH, (AnyBuf.ofTensor bH, ())) gdims (Tensor.ofFn fun _ => (0 : Float32))
    (Gemm.Lemmas.tiled_independent ts I J K _ _ _ _ _)
  let c := cH.data.toArray
  check (c.size == I * J && (c.toList.zip fold.toList).all (fun (a, b) => a.toBits == b.toBits))
    s!"WorkGroups: the tiled product on host tensors differs from the fold over k: {c}"
  -- vector loads: the reference semantics
  let xv (j : Int) : Float64 := if 0 ≤ j ∧ j < 4 * groups then xs.getD j.toNat 0 else 0
  let wantV : Array Float64 := Array.ofFn fun (p : Fin (4 * groups)) =>
    let g : Int := (p.val / 4 : Nat)
    let l : Int := (p.val % 4 : Nat)
    (xv (4 * g) * 2.0 - xv (4 * g + 1) * 2.0) + (xv (4 * g + 2) * 2.0) * (xv (4 * g + 3) * 2.0) + xv (4 * g + 3 - l)
      + xv (4 * (g + 1) + l) * 0.5
  let wsV := realStores (vdemo.stores (R := Float64) () (x, ()) [groups])
  check (wsV.length == wantV.size && wsV.all (fun (i, v) => v.toBits == (wantV.getD i.toNat 0).toBits))
    "WorkGroups: the reference semantics of the vector loads is wrong"

#eval run

end NumLean.Tests.KernelLang.WorkGroups
