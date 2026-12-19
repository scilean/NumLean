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
# A per-element kernel with three outputs: the half step of `B` of a Yee scheme

Lanyon's `subCurlEMultiG` (`Lanyon/Maxwell/Internal/Impl/StageMulti.lean`), a work-group program of `L` work items
with three outputs and its proofs of independence (≈ 60 lines) and of `InPlaceAll` (≈ 35 lines), reduced to a
per-element kernel whose element is the three components: `yeeB` computes `(bx, by, bz) - a curl E` at the cell
`gid = i ny + j` (2D TE, periodic), and `ElemKernel.runSplitInPlace` stores the component `c` into the buffer of
the component `c`.

* `yeeBStep`: the launch in place; independence is free, in place is one `decide` (each component's buffer is
  loaded at the own cell only);
* `yeeBStep_get`: its entry `g` of the output `c` is the component `c` of the element of `g`
  (`ElemKernel.Lemmas.getElem_runSplitInPlace`);
* `run` (the group `KernelLang.ElemSplit.run`): on a 7 × 5 grid at `Float64` against plain Lean, bit for bit, in
  place and into fresh outputs (`ElemKernel.runSplit`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.ElemSplit

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- The half step of `B`: `ax = a / hx`, `ay = a / hy`, periodic neighbours `iN`, `jn`. -/
def yeeB : ElemKernel (.vec 3) := kernel% (nx ny : int) (ax ay : real) [ex, ey, ez, bx, by_, bz] : real[3] =>
  let i := gid / ny
  let j := gid % ny
  let iN := select(i + 1 < nx, i + 1, 0)
  let jn := select(j + 1 < ny, j + 1, 0)
  let cx := bx[gid] - ay * (ez[i * ny + jn] - ez[gid])
  let cy := by_[gid] + ax * (ez[iN * ny + j] - ez[gid])
  let cz := bz[gid] - (ax * (ey[iN * ny + j] - ey[gid]) - ay * (ex[i * ny + jn] - ex[gid]))
  return vec(cx, cy, cz)

/-- The buffers of the three components of `B`. -/
def bVars : List (Var yeeB.sig.bufs .real) := [.there (.there (.there .here)),
  .there (.there (.there (.there .here))), .there (.there (.there (.there (.there .here))))]

/-- The other buffers are not stored to; `bx`, `by`, `bz` are loaded at the own cell only. -/
example : yeeB.body.ownLoads 2 1 = false := by decide

section Launch

variable {R Rs : Type} [RealModelOps R Rs] [KernelOps R]

/-- **The half step of `B` in place**: one launch, the three components stored into their own buffers. -/
def yeeBStep (nx ny : Nat) (ax ay : R) (ins : Ins R yeeB.sig.bufs) :
    Outs R (OutDecl.sizes ins (yeeB.splitDecls bVars)) :=
  yeeB.runSplitInPlace ((nx : Int), ((ny : Int), (ax, (ay, ())))) ins [nx * ny] bVars (by decide) (by decide)
    (by decide)

/-- The entry `g` of the output `c` of the half step is the component `c` of the element of the cell `g`. -/
theorem yeeBStep_get (nx ny : Nat) (ax ay : R) (ins : Ins R yeeB.sig.bufs)
    (c : Fin (OutDecl.sizes ins (yeeB.splitDecls bVars)).length)
    (g : Fin (OutDecl.sizes ins (yeeB.splitDecls bVars))[c.val]) (hg : g.val < nx * ny) :
    ((yeeBStep nx ny ax ay ins).get c)[g]
      = (yeeB.evalAt ((nx : Int), ((ny : Int), (ax, (ay, ())))) (Ins.views yeeB.sig.bufs ins) g.val [nx * ny])[
          (⟨c.val, ElemKernel.Internal.lt_of_sizes ins bVars (by decide) c⟩ : Fin 3)] :=
  ElemKernel.Lemmas.getElem_runSplitInPlace _ _ _ _ _ _ _ _ c g (by simpa [axesSize] using hg)

end Launch

/--
info: 'NumLean.Tests.KernelLang.ElemSplit.yeeBStep_get' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms yeeBStep_get

/-- The half step in plain Lean, the component `c` at the cell `g`. -/
def ref (nx ny : Nat) (ax ay : Float64) (f : Nat → Nat → Float64) (c g : Nat) : Float64 :=
  let i := g / ny
  let j := g % ny
  let iN := if i + 1 < nx then i + 1 else 0
  let jn := if j + 1 < ny then j + 1 else 0
  match c with
  | 0 => f 3 g - ay * (f 2 (i * ny + jn) - f 2 g)
  | 1 => f 4 g + ax * (f 2 (iN * ny + j) - f 2 g)
  | _ => f 5 g - (ax * (f 1 (iN * ny + j) - f 1 g) - ay * (f 0 (i * ny + jn) - f 0 g))

def run : IO Unit := do
  let nx := 7
  let ny := 5
  let n := nx * ny
  let f (b i : Nat) : Float64 := Util.g64 (b + 1) i
  let t (b : Nat) : AnyBuf Float64 .real := AnyBuf.ofTensor (Util.t64 n (f b))
  let ins : Ins Float64 yeeB.sig.bufs := (t 0, t 1, t 2, t 3, t 4, t 5, ())
  let ax : Float64 := 0.375
  let ay : Float64 := 0.25
  let (ox, oy, oz, ()) := yeeBStep nx ny ax ay ins
  let (fx, fy, fz, ()) := yeeB.runSplit ((nx : Int), ((ny : Int), (ax, (ay, ())))) ins [n]
  for (c, o, o') in [(0, ox.data.toArray, fx.data.toArray), (1, oy.data.toArray, fy.data.toArray),
      (2, oz.data.toArray, fz.data.toArray)] do
    let want : Array Float64 := Array.ofFn fun g : Fin n => ref nx ny ax ay f c g.val
    check (mism64 o want == 0) s!"ElemSplit: the component {c} in place differs from plain Lean"
    check (mism64 o' want == 0) s!"ElemSplit: the component {c} into a fresh output differs from plain Lean"

#eval run

end NumLean.Tests.KernelLang.ElemSplit
