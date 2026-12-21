/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Run.MultiOut
public meta import Tests.Kernel.Run.MultiOut

/-!
# Declarations with `@[jit_precompile]`, generic in the scalar

The shapes of the kernels of downstream projects, each launched by a declaration that has the attribute:

* `pointValue` (`blockValue d p` of SciLeanAMR): a per-element kernel with two static numbers, listed as pairs, whose primitive
  `floorIn` has a precondition;
* `tileProduct` (`tileFill d res G`): work-groups with a shared array whose length is a static number;
* `cellSums` (`cellRegion2`): a kernel of small arrays, its result read as a flat tensor, in an `if`;
* `ballUnion` (the same name): the dimension static, the parameters and the buffers cast along the proofs of the signature;
* `fluxes` (the face launches of Lanyon's `Euler`): a `Tensor.ofFnK` of small tensors;
* `mulLayout`: an operation of NumLean whose kernel has a number computed at run time, the rank; `xpbyVec` and `sumVec`: the same
  with the number written with a parameter of the declaration;
* `twoOutputs`, `twoOutputsFrom`: a kernel with two outputs, whose tensors a `match` takes apart (`let (u, v, ()) := …`);
* `matchValue`, `matchSucc`: a `match` on a listed value and a launch, decided by the value; `pairValue`, `pairNumber`, `levels`, `optional`,
  `pairNested`: the value in one term with a launch; `plainHelper`, `plainHelperValue`, `swapped`, `composedSteps`, `composedLets`,
  `levelIf`, `levelBif`: a level behind a function, several steps, or in a condition; `halved`, `coarserTwice`,
  `coarserIf`, `manySteps`: a level that is divided; `tooDeep`, `counted`: a number that is not computed;
  `threshold`, `largeConstants`: conditions on the size; `ifValue`: an `if`; `matchTwice`: launches used several times;
* `scaleAdd`: a family of kernels with the attribute on the family; `scaleAddTwice` two launches of it, one the operand of
  the other, through a helper with `@[jit_unfold]`.

The kernels with a `tag` are twins: the member `tag = 0` is compiled with this module, the member `1` computes the same and is not,
so its launch is the JIT's (`Tests/Kernel/Host/JitPrecompile.lean`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitPrecompile

open NumLean NumLean.KernelLang NumLean.Tensor

variable {R Rs : Type} [RealModelOps R Rs]

/-! ### `pointValue` -/

/-- The value at the point `gid` of a grid of `(B + p)^d` nodes: the cell by `floorIn[0, B]` on every axis, and `(p + 1)^d` reads
weighted by powers of the fraction. -/
def pointKernel (d p B tag : Nat) : ElemKernel .real :=
  kernel% (h : real) [x, nodes] =>
    let mut lin := 0
    let mut T : real[d, 1] := 0
    for% a in [0:d] do
      let xi := x[gid * ↑(d) + ↑(a.val)] / h
      let c := floorIn[0, (B : Int)](xi)
      lin := lin * ↑(B + p) + c
      T[↑(a.val), 0] := xi - real(c)
    let mut acc : real := 0
    for% q in [0:(p + 1) ^ d] do
      let mut w : real := 1
      let mut off := 0
      for% a in [0:d] do
        off := off * ↑(B + p) + ↑(q.val / (p + 1) ^ a.val % (p + 1))
        for% _e in [0:q.val / (p + 1) ^ a.val % (p + 1)] do
          w := w * T[↑(a.val), 0]
      acc := acc + w * nodes[lin + off]
    if gid + ↑(tag) < 0 then acc := 0
    return acc

section

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The precondition of `floorIn lo hi` of one value. -/
abbrev FloorPre (lo hi : Int) (v : R) : Prop :=
  ROps.IsFinite v ∧ lo ≤ ROps.floorInt v ∧ ROps.floorInt v < hi

/-- The launch obligation of `pointKernel`: every coordinate has its floor in `[0, B)`. -/
theorem Lemmas.pointKernel_callsPre (d p B tag : Nat) (params : Env R (pointKernel d p B tag).toKernel.sig.params)
    (bufs : Bufs R (pointKernel d p B tag).toKernel.sig.bufs) (gdims : List Nat)
    (h : ∀ g < axesSize gdims, ∀ a : Fin d,
      FloorPre 0 B (bufs.1.read ((g : Int) * (d : Int) + ((a.val : Nat) : Int)) / params.1)) :
    (pointKernel d p B tag).toKernel.CallsPre params bufs gdims := by
  refine ElemKernel.Lemmas.callsPre_toKernel _ fun g hg => ?_
  refine ⟨Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl, Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl, ?_, ?_⟩
  · refine Stmt.Lemmas.callsPre_seqOf _ _ (fun s hs ρ => ?_) _
    obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hs
    exact ⟨Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl, ⟨fun ⟨0, _⟩ => trivial, h g hg a⟩,
      Stmt.Lemmas.callsPre_of_prePrims _ _ rfl _⟩
  · refine ⟨Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl, Stmt.Lemmas.callsPre_seqOf _ _ (fun s hs ρ => ?_) _,
      Stmt.Lemmas.callsPre_of_prePrims _ _ rfl _, Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl⟩
    obtain ⟨q, rfl⟩ := List.mem_ofFn.mp hs
    refine ⟨Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl, Expr.Lemmas.callsPre_of_prePrims _ _ _ rfl,
      Stmt.Lemmas.callsPre_seqOf _ _ (fun s hs ρ => ?_) _, Stmt.Lemmas.callsPre_of_prePrims _ _ rfl _⟩
    obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hs
    refine ⟨Stmt.Lemmas.callsPre_of_prePrims _ _ rfl _, Stmt.Lemmas.callsPre_seqOf _ _ (fun s hs ρ => ?_) _⟩
    obtain ⟨e, rfl⟩ := List.mem_ofFn.mp hs
    exact Stmt.Lemmas.callsPre_of_prePrims _ _ rfl _

end

/-- The launch of `pointKernel`, with the proof that every coordinate has its floor in `[0, B)`. -/
@[jit_precompile Float32, Float64 ((d, p) := (2, 1), (3, 2)) (tag := 0)]
def pointValue (d p tag : Nat) (h : R) {m n : Nat} (x : R^[m]) (nodes : R^[n]) (k : Nat)
    (hp : (pointKernel d p 4 tag).toKernel.CallsPre (R := R) (h, ())
      (Ins.views (pointKernel d p 4 tag).sig.bufs (AnyBuf.ofTensor x, (AnyBuf.ofTensor nodes, ()))) [k]) : R^[k * 1] :=
  let K := (pointKernel d p 4 tag).toKernel
  let ins : Ins R K.sig.bufs := (AnyBuf.ofTensor x, (AnyBuf.ofTensor nodes, ()))
  let ops : KernelOps R := inferInstance
  let y : Outs R [k * 1] := (ops.launchNewPre K (h, ()) ins [k] [k * 1] false
    (ElemKernel.Lemmas.independent_toKernel (pointKernel d p 4 tag) (h, ()) (Ins.views K.sig.bufs ins) [k] _) nofun hp).val
  y.1

/-! ### `tileProduct` -/

/-- The matrix product by tiles of `ts` (`gemmTiled`): `ts²` work items and two shared arrays of `ts²` entries. -/
@[jit_precompile Float32, Float64 (ts := 2, 3)]
def tileProduct (ts I J K : Nat) (A : R^[I * K]) (B : R^[K * J]) : R^[I * J] :=
  (gemmTiled ts).run ((I : Int), ((J : Int), ((K : Int), ()))) (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ()))
    [(I + ts - 1) / ts, (J + ts - 1) / ts] (Tensor.ofFn fun _ => 0) (Gemm.Lemmas.tiled_independent ts I J K _ _ _ _ _)

/-! ### `cellSums` -/

/-- The area and the first moments of the part of a cell below a line, by `ns` pieces: `real[4]` per cell. -/
def cellKernel (tag : Nat) : ElemKernel (.vec 4) :=
  kernel% (ns : int) [vals, tbl : int] : real[4] =>
    let mut v : real[4] := vec(0.0, 0.0, 0.0, 0.0)
    let mut q : real[3] := vec(0.0, 0.0, 0.0)
    for s in [0:ns] do
      let mut cnt := 0
      for% k in [0:3] do
        let u := vals[gid * 4 + tbl[3 * s + ↑(k.val)]]
        q[↑(k.val)] := u
        cnt := cnt + select(u < 0.0, 1, 0)
      for% c in [0:4] do
        if cnt == ↑(c.val) then
          v[↑(c.val)] := v[↑(c.val)] + (q[0] * q[1] + q[2]) / 3.0
    if gid + ↑(tag) < 0 then v[0] := 0
    return v

/-- The sums of `n` cells, nothing without a cell. -/
@[jit_precompile Float32, Float64 (tag := 0)]
def cellSums (tag n : Nat) {m : Nat} (vals : R^[m]) (tbl : Int32^[6]) : R^[n * 4] :=
  if n == 0 then Tensor.ofFn fun _ => 0
  else
    let ops : KernelOps R := inferInstance
    let K := (cellKernel tag).toKernel
    let ins : Ins R K.sig.bufs := (AnyBuf.ofTensor vals, (AnyBuf.ofInt32Ranged tbl, ()))
    let y : Outs R [n * 4] := (ops.launchNew K (((2 : Nat) : Int), ()) ins [n] [n * 4] false
      (ElemKernel.Lemmas.independent_toKernel (cellKernel tag) (((2 : Nat) : Int), ()) (Ins.views K.sig.bufs ins) [n] _) nofun)
    y.1

/-! ### `ballUnion` -/

/-- The union of balls at one sample in dimension `d`: the points `src[j]`, `bptr[gid] ≤ j < bptr[gid + 1]`. -/
def ballKernel (d tag : Nat) : ElemKernel .real :=
  kernel% (cap : real) [spos, px, pr, bptr : int, src : int] =>
    let mut v : real := cap
    for j in [bptr[gid] : bptr[gid + 1]] do
      let p := src[j]
      let rp := pr[p]
      let s := sum% a in [0:d], (spos[gid * ↑(d) + a] - px[p * ↑(d) + a]) * (spos[gid * ↑(d) + a] - px[p * ↑(d) + a])
      let w := v + rp
      if w > 0.0 && s < w * w then
        v := min(v, sqrt(s) - rp)
    if gid + ↑(tag) < 0 then v := 0
    return v

/-- The parameters of `ballKernel` at every dimension. -/
theorem Lemmas.ballKernel_params (d tag : Nat) : (ballKernel d tag).sig.params = [.real] := rfl

/-- The buffers of `ballKernel` at every dimension. -/
theorem Lemmas.ballKernel_bufs (d tag : Nat) : (ballKernel d tag).sig.bufs = [.real, .real, .real, .int, .int] := rfl

/-- The launch of `ballKernel`. -/
@[inline, jit_precompile Float32, Float64 (d := 2, 3) (tag := 0)]
def ballUnion (d tag : Nat) (cap : R) (ins : Ins R [.real, .real, .real, .int, .int]) (n : Nat) : R^[n] :=
  (ballKernel d tag).run (Lemmas.ballKernel_params d tag ▸ ((cap, ()) : Env R [.real])) (Lemmas.ballKernel_bufs d tag ▸ ins)
    (Fin n)

/-! ### `fluxes` -/

/-- Three values per entry. -/
@[jit_precompile Float32, Float64]
def fluxes {n : Nat} (a : R) (x : R^[n, 3]) : (R^⟦3⟧)^[n] :=
  Tensor.ofFnK fun i => let v : R^⟦3⟧ := ⊞ k => a * x[i, k]; v + v.dot v • v

/-! ### `mulLayout` -/

/-- `y := y * x` through two layouts: the kernel is `updN .mul r`, with `r` the rank of the normalised layouts. -/
@[jit_precompile Float32, Float64 (_ := 1, 2)]
def mulLayout {q : Rank} {shape : Shape q} {n m : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) (h : ymap.Injective) : R^[m] :=
  Ops.update .mul a xs xmap ys ymap h

/-- `y := a y + x` on tensors of one axis: the rank that the launch computes is written with the parameter `n`. -/
@[jit_precompile Float32, Float64 (_ := 1)]
def xpbyVec {n : Nat} (a : R) (x y : R^[n]) : R^[n] :=
  let row : Layout h(n) h(n) := FinHTupleMap.contiguous1D 0 (by omega)
  Ops.update .xpby a x row y row (FinHTupleMap.Lemmas.injective_contiguous1D _ _)

/-- The sum by chunks, whose kernel depends on the rank too. -/
@[jit_precompile Float32, Float64 (_ := 1)]
def sumVec {n : Nat} (x : R^[n]) : R^[1] :=
  let row : Layout h(n) h(n) := FinHTupleMap.contiguous1D 0 (by omega)
  Ops.sumByChunks x row

/-! ### A family of kernels, a helper, launches in launches -/

/-- `c x + s`, the number `c` and the sign static. -/
def scaleAdd (c : Nat) (neg : Bool) : ElemKernel .real :=
  if neg then kernel% (s : real) [x] => return real(↑(c)) * x[gid] - s
  else kernel% (s : real) [x] => return real(↑(c)) * x[gid] + s

attribute [jit_precompile Float32, Float64 (c := 5, 6) (neg := false)] scaleAdd

/-- The launch of a kernel of one buffer. -/
@[jit_unfold]
def launchOn (k : ElemKernel .real) (hp : k.sig.params = [.real]) (hb : k.sig.bufs = [.real]) (s : R) {n : Nat} (x : R^[n]) :
    R^[n] :=
  k.run (hp ▸ ((s, ()) : Env R [.real])) (hb ▸ ((AnyBuf.ofTensor x, ()) : Ins R [.real])) (Fin n)

/-- Two launches, one the operand of the other, by a helper. -/
@[jit_precompile Float32, Float64 (c := 7)]
def scaleAddTwice (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let y := launchOn (scaleAdd c true) rfl rfl s x
  launchOn (scaleAdd (c + 1) true) rfl rfl s (launchOn (scaleAdd c true) rfl rfl s y)

set_option linter.numlean.jitSites false in
/-- A launch of a member of the family, whose code `scaleAdd` has. -/
def scaleAddLaunch (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd c false) rfl rfl s x

/-! ### Two outputs -/

/-- The two outputs of `MultiOut.pair`, `2 x` and `x + 1`, fresh. -/
@[jit_precompile Float32, Float64]
def twoOutputs {n : Nat} (x : R^[n]) : R^[n] × R^[n] :=
  let (u, v, ()) := MultiOut.pair.runAllNew () (AnyBuf.ofTensor x, ()) [n / 4] [n, n] (MultiOut.pair_independentAll _ _ n n)
  (u, v)

/-- The same from the initial contents `y`, `z`. -/
@[jit_precompile Float32, Float64]
def twoOutputsFrom {n : Nat} (x y z : R^[n]) : R^[n] × R^[n] :=
  match MultiOut.pair.runAll (ms := [n, n]) () (AnyBuf.ofTensor x, ()) [n / 4] (y, z, ()) (MultiOut.pair_independentAll _ _ n n) with
  | (u, v, ()) => (u, v)

/-! ### A `match` on a listed value and a launch -/

/-- The launch of `scaleAdd c false`. -/
@[jit_unfold]
def launchScale (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd c false) rfl rfl s x

/-- At `d = 1` the kernels `21`, `22`; the other alternative is not read. -/
@[jit_precompile Float32, Float64 (d := 1)]
def matchValue (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match d, launchScale 21 s x with
  | 1, y => launchScale 22 s y
  | _, y => launchScale 23 s y

/-- At `d = 2` the kernels `21`, `25`: the variable of the pattern is known. -/
@[jit_precompile Float32, Float64 (d := 2)]
def matchSucc (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match d, launchScale 21 s x with
  | 0, y => launchScale 22 s y
  | k + 1, y => launchScale (k + 24) s y

/-- The kernels `21` and `22`, although the launches are met on several paths and the pair is used twice. -/
@[jit_precompile Float32, Float64]
def matchTwice (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let p := (launchScale 21 s x, launchScale 22 s x)
  match p with
  | (a, b) => match (launchScale 21 s a, p.2, b) with
    | (c, d, e) => launchScale 22 s (Tensor.zipWith (fun u v => u + v) c (Tensor.zipWith (fun u v => u - v) d e))

/-! ### A listed value beside a launch, in one term -/

/-- At `d = 1` the kernels `21`, `22`: the value decides, although it is in a pair with a launch. -/
@[jit_precompile Float32, Float64 (d := 1)]
def pairValue (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match (d, launchScale 21 s x) with
  | (1, y) => launchScale 22 s y
  | (_, y) => launchScale 23 s y

/-- At `d = 21` the kernels `21`, `22`: the second one is that of a component. -/
@[jit_precompile Float32, Float64 (d := 21)]
def pairNumber (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let (k, y) := (d + 1, launchScale 21 s x)
  launchScale k s y

/-- A step of a method on levels: the state is the level and the tensor. -/
@[jit_unfold]
def levelStep (s : R) {n : Nat} (p : Nat × R^[n]) : Nat × R^[n] := (p.1 + 1, launchScale p.1 s p.2)

/-- At `d = 21` the kernels `21`, `22`, `23`, one for each level. -/
@[jit_precompile Float32, Float64 (d := 21)]
def levels (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match levelStep s (d, x) with
  | (k, y) => match levelStep s (k, y) with
    | (k, y) => launchScale k s y

/-- `21`, `22` at `d = 1`, `23` at any other. -/
@[jit_precompile Float32, Float64 (d := 1, 2)]
def optional (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match (if d = 1 then some (launchScale 21 s x) else none) with
  | some y => launchScale 22 s y
  | none => launchScale 23 s x

/-- One of the launches is an operand of the other; at `d = 1` the kernels `21`, `22`, `25`. -/
@[jit_precompile Float32, Float64 (d := 1)]
def pairNested (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match (launchScale 21 s x, d, launchScale 22 s (launchScale 21 s x)) with
  | (y, k + 1, z) => launchScale (k + 25) s (Tensor.zipWith (fun u v => u + v) y z)
  | (y, 0, _) => launchScale 23 s y

/-- `21` at `d = 1`, `22` at any other: a plain `if`. -/
@[jit_precompile Float32, Float64 (d := 1, 2)]
def ifValue (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := if d = 1 then launchScale 21 s x else launchScale 22 s x

/-! ### A level that is known, after functions and steps -/

/-- The next level: it launches nothing, so it has no attribute. -/
def nextLevel {n : Nat} (p : Nat × R^[n]) : Nat × R^[n] := (p.1 + 1, p.2)

/-- At `d = 21` the kernels `21`, `22`. -/
@[jit_precompile Float32, Float64 (d := 21)]
def plainHelper (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match nextLevel (d, launchScale 21 s x) with
  | (k, y) => launchScale k s y

/-- At `d = 21` the kernels `21`, `22`: a number behind the function decides the `match`. -/
@[jit_precompile Float32, Float64 (d := 21)]
def plainHelperValue (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match nextLevel (d, launchScale 21 s x) with
  | (22, y) => launchScale 22 s y
  | (_, y) => launchScale 23 s y

/-- At `d = 22` the kernels `21`, `22`. -/
@[jit_precompile Float32, Float64 (d := 22)]
def swapped (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match (d, launchScale 21 s x).swap with
  | (y, k) => launchScale k s y

/-- At `d = 21` the kernels `21`, `22`, `23`: no `match` between the steps. -/
@[jit_precompile Float32, Float64 (d := 21)]
def composedSteps (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match levelStep s (levelStep s (d, x)) with
  | (k, y) => launchScale k s y

/-- The same with the state in a `let` and its parts by projections. -/
@[jit_precompile Float32, Float64 (d := 21)]
def composedLets (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let p := levelStep s (d, x)
  let q := levelStep s p
  launchScale q.1 s q.2

/-- An `if` on the level of a state: at `d = 21` the kernels `21`, `22`, at `d = 22` the kernels `22`, `23`. -/
@[jit_precompile Float32, Float64 (d := 21, 22)]
def levelIf (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let p := levelStep s (d, x)
  if p.1 = 22 then launchScale 22 s p.2 else launchScale 23 s p.2

/-- `dite` and `bif` on the level: at `d = 21` the kernels `21`, `22`, at `d = 22` the kernels `22`, `23`. -/
@[jit_precompile Float32, Float64 (d := 21, 22)]
def levelBif (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match levelStep s (d, x) with
  | (k, y) =>
    bif k == 22 then launchScale 22 s y else if _h : k = 23 then launchScale k s y else launchScale 24 s y

/-! ### Numbers that are divided -/

/-- The level halved by a function that is not looked through. -/
def halfLevel {n : Nat} (p : Nat × R^[n]) : Nat × R^[n] := (p.1 / 2, p.2)

/-- At `d = 42` the kernels `21`, `22`: the quotient, a remainder and a logarithm behind plain functions. -/
@[jit_precompile Float32, Float64 (d := 42)]
def halved (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match halfLevel (d, launchScale 22 s x) with
  | (k, y) => launchScale (k % 5 + Nat.log2 k + 16) s y

/-- A step to a coarser level. -/
@[jit_unfold]
def coarser (s : R) {n : Nat} (p : Nat × R^[n]) : Nat × R^[n] := (p.1 / 2 + 11, launchScale p.1 s p.2)

/-- The levels are `21`, `21`, `21` at `d = 21`, and `24`, `23`, `22` at `d = 24`. -/
@[jit_precompile Float32, Float64 (d := 21, 24)]
def coarserTwice (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match coarser s (coarser s (d, x)) with
  | (k, y) => launchScale k s y

/-- At `d = 22` the kernel `22`; at `d = 24` the kernels `24`, `23`. -/
@[jit_precompile Float32, Float64 (d := 22, 24)]
def coarserIf (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let p := coarser s (d, x)
  if p.1 = 22 then launchScale 22 s p.2 else launchScale 23 s p.2

/-- A step whose next level reads the level twice, in the condition and in a branch. -/
@[jit_unfold]
def collatz (s : R) {n : Nat} (p : Nat × R^[n]) : Nat × R^[n] :=
  (if p.1 % 2 = 0 then p.1 / 2 else 3 * p.1 + 1, launchScale 21 s p.2)

/-- Fourteen steps from `d = 11` end at `1`: the kernels `21`, `22`. Each level has to be computed once: read again wherever it occurs, `d` would be read `2 ^ 14` times. -/
@[jit_precompile Float32, Float64 (d := 11)]
def manySteps (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let p := collatz s (collatz s (collatz s (collatz s (collatz s (collatz s (collatz s (d, x)))))))
  let p := collatz s (collatz s (collatz s (collatz s (collatz s (collatz s (collatz s p))))))
  if p.1 = 1 then launchScale 22 s p.2 else launchScale 23 s p.2

/-- The number of the condition is too deep to compute, and depends on the size: the kernels of both branches, `21` and `22`. -/
@[jit_precompile Float32, Float64 (d := 1000)]
def tooDeep (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let k := (List.range d).foldl (fun k i => if i < n then k + 1 else k) 0
  if k = 5 then launchScale 21 s x else launchScale 22 s x

/-! ### Conditions on the size, which is not known -/

/-- A threshold on the size: the kernels of both branches, `21` and `22`. -/
@[jit_precompile Float32, Float64]
def threshold (s : R) {n : Nat} (x : R^[n]) : R^[n] := if n + 4096 ≤ 65536 then launchScale 21 s x else launchScale 22 s x

/-- An equation with large constants, and others: the kernels `21`, `22`, `23`, `24`. -/
@[jit_precompile Float32, Float64 (d := 3)]
def largeConstants (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  if n + 100000 = 200000 then launchScale 21 s x
  else if min (n * 1000000) (2 ^ 30) < 10000000 * d then launchScale 22 s x
  else bif n - 1000000 == d then launchScale 23 s x else launchScale 24 s x

/-- `f` applied `k` times. -/
def iterated {α : Type} (f : α → α) : Nat → α → α
  | 0, a => a
  | k + 1, a => iterated f k (f a)

/-- A state that is counted up `d` times: at `d = 20` the kernels `21`, `22`; at `d = 100000` that takes too long, and the kernel `23` of the
other branch is there too. -/
@[jit_precompile Float32, Float64 (d := 20)]
def counted (d : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  let p := iterated (fun p => (p.1 + 1, p.2)) d (1, launchScale 21 s x)
  if p.1 = 21 then launchScale 22 s p.2 else launchScale 23 s p.2

end NumLean.Tests.KernelLang.Host.JitPrecompile
