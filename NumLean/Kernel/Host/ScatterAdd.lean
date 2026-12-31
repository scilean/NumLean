/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Float
public import NumLean.Interface.Host.MovementLoops
public import NumLean.Kernel.Host.Jit.KernelOps
public import NumLean.Kernel.Host.Precompiled
public import NumLean.Kernel.Host.Team
public import NumLean.Kernel.Ops.ScatterAddLemmas

/-!
# The ordered scatter-add of the host: a dispatch between NumLean's loop and the launch

`TensorScatterAddOps` (`NumLean/Interface/TensorScatter.lean`) promises **the exact result**: on the `Vector`s,
`Vector.tensorScatterAdd`, whose additions into one destination are in the order of the indices. The
launch `Ops.scatterAdd` (`Ops/ScatterAdd.lean`: one work item per destination, its contributions in order) has
that result bit for bit, so the dispatch below is **equal** to NumLean's generic instance
(`Host.Lemmas.scatterAddAuto_eq`, `Host/ScatterAddLemmas.lean`): only the code changes.

* `Host.scatterAddAuto thr`: **the dispatch**: NumLean's generic loop (`ArrayType.tensorScatterAdd`)
  below `thr` indices, and when the plan of the launch does not apply
  (`ScatterAdd.ok` of the normalised axes: more than one axis along which the destination does not move after
  the normalisation, or destination strides that `ScatterAdd.injCheck` does not accept), and for the calls the
  launch serves worse (`Host.serves`: an injective destination; a large source read across the cache) and that a team
  would not run; the launch `Ops.scatterAddWith` otherwise, on the axes that the decision computed;
* the threshold of `Float32` and of `Float64`: the floor of the key `scatterAdd` in the tuning tables of this build
  (`Host.Tuning.current`, `Host/Tuning/Built.lean`), by default the measured threshold `Host.Tuning.thresholdsOne
  .scatterAdd` (`docs/performance/host.md`). The dispatch is equal to the generic loop for
  every threshold, so a tuning file changes its speed only;
* `Host.tensorScatterAddOpsAuto32 : TensorScatterAddOps (Buffer Float32) Float32` and
  `Host.tensorScatterAddOpsAuto64 : TensorScatterAddOps (Buffer Float64) Float64`: the structures. They are **the
  code** of the instances `instTensorScatterAddOpsBufferFloat32`, `instTensorScatterAddOpsBufferFloat64`
  (`Interface/Host/Float.lean`, the generic instance under a name), attached by `@[csimp]`
  (`Kernel/Host/CsimpSwaps.lean`), as for the tensor algebra of the complex scalars: the instance stays below the
  kernel language, where every module sees the same one.

Proof obligation kept here: `Host.Lemmas.scatterAddWith_eq_loop`, the two branches of the dispatch are equal.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor KernelLang.Ops

variable {q : Rank} {shape : Shape q}

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The axis along which the destination does not move is the innermost axis of the source in memory: its source
stride is at most the source stride of every other axis. Then a work item of the launch reads consecutive or
nearby entries. -/
def redInner (A : List (Nat × List Int)) : Bool :=
  (ScatterAdd.kept A).all fun a => (ScatterAdd.redStride A).natAbs ≤ (ScatterAdd.sstr a).natAbs

/-- **The calls that the compiled launch serves better than NumLean's loop** (measured,
`docs/performance/host.md`), on the normalised axes `A` of a call of `numel` indices: a destination
receives at least two contributions (`ScatterAdd.count`; an injective scatter-add is faster in NumLean's loop,
whose load-add-store per index the C compiler of the launch does not beat), and the loop of a work item reads
nearby entries or the source is below `2 ^ 21` entries (a work item that walks a large source with a large
stride misses the cache on every entry). -/
def serves (A : List (Nat × List Int)) (numel : Nat) : Bool :=
  decide (2 ≤ ScatterAdd.count A) && (decide (numel < 2 ^ 21) || redInner A)

/-- The launch of the scatter-add is NumLean's loop. (Proof obligation of `scatterAddLarge`.) -/
theorem Lemmas.scatterAddWith_eq_loop {m n : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (hA : ScatterAdd.ok (Layout.axes2 srcMap dstMap) = true) :
    Ops.scatterAddWith src srcMap dst dstMap (Layout.axes2 srcMap dstMap) hA
      = ArrayType.tensorScatterAdd src srcMap dst dstMap := by
  apply Tensor.Lemmas.toVector_injective
  rw [Ops.Lemmas.scatterAddWith_eq, Ops.Lemmas.toVector_scatterAdd, ArrayType.toVector_tensorScatterAdd]

/-- The part of `scatterAddAuto` from the threshold on: the normalisation of the axes, the plan and the decision.
A function of its own, not inlined, so that a call below the threshold computes none of it. Whether this process has several
threads (`Host.Par.many`) decides between two equal results. -/
@[specialize, jit_unfold] def scatterAddLarge {m n : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (worth : Nat → Bool := fun _ => false) : R^[m] :=
  if hA : ScatterAdd.ok (Layout.axes2 srcMap dstMap) = true then
    (Par.many ()).lift
      (fun many =>
        if serves (Layout.axes2 srcMap dstMap) shape.numel || (worth shape.numel && many) then
          Ops.scatterAddWith src srcMap dst dstMap (Layout.axes2 srcMap dstMap) hA
        else ArrayType.tensorScatterAdd src srcMap dst dstMap)
      (by intro a b; simp only [Lemmas.scatterAddWith_eq_loop, ite_self])
  else ArrayType.tensorScatterAdd src srcMap dst dstMap

/-- **The ordered scatter-add of the host**: NumLean's generic loop below `thr` indices, where the plan of the launch does not
apply, and where the launch does not serve the call (`serves`) and several threads would not run it (`worth`: whether a call of that
many indices may be worth a team, `Host.teamWorth`); the launch of `Ops.scatterAdd` otherwise. Equal to the generic loop
(`Host.Lemmas.scatterAddAuto_eq`). -/
@[inline, jit_unfold] def scatterAddAuto (thr : Nat) {m n : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (worth : Nat → Bool := fun _ => false) : R^[m] :=
  if shape.numel < thr then ArrayType.tensorScatterAdd src srcMap dst dstMap
  else scatterAddLarge src srcMap dst dstMap worth

/-! ### The structures of the float scalars

A method is a dispatch between two definitions of the scalar: the loop (`Loops64.scatterAdd`, `Interface/Host/MovementLoops.lean`)
and the part above the threshold. The compiler specializes neither inside the instance (`docs/design/instance-methods.md`). -/

-- the kernels that it launches are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- `scatterAddLarge` at `Float32`, with its schedule of threads. -/
@[jit_unfold] def scatterAddLarge32 {m n : Nat} (src : Float32^[n]) (srcMap : Layout shape h(n)) (dst : Float32^[m])
    (dstMap : Layout shape h(m)) : Float32^[m] :=
  scatterAddLarge src srcMap dst dstMap (teamWorth (Tuning.current.f32.schedOf .axpy .fast).memory)

-- the kernels that it launches are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- `scatterAddLarge` at `Float64`, with its schedule of threads. -/
@[jit_unfold] def scatterAddLarge64 {m n : Nat} (src : Float64^[n]) (srcMap : Layout shape h(n)) (dst : Float64^[m])
    (dstMap : Layout shape h(m)) : Float64^[m] :=
  scatterAddLarge src srcMap dst dstMap (teamWorth (Tuning.current.f64.schedOf .axpy .fast).memory)

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The ordered scatter-add of `Float32` on `Buffer Float32`**: `scatterAddAuto` at the threshold of the scalar,
its kernels compiled with the library (`Host/Precompiled.lean`). The code of the instance `instTensorScatterAddOpsBufferFloat32`
(`Kernel/Host/CsimpSwaps.lean`). -/
@[instance_reducible] def tensorScatterAddOpsAuto32 : TensorScatterAddOps (Buffer Float32) Float32 where
  tensorScatterAdd {_ _ _ shape} src srcMap dst dstMap :=
    if shape.numel < Tuning.current.f32.floor .scatterAdd then Loops32.scatterAdd src srcMap dst dstMap
    else scatterAddLarge32 src srcMap dst dstMap

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The ordered scatter-add of `Float64` on `Buffer Float64`**: `scatterAddAuto` at the threshold of the scalar,
its kernels compiled with the library (`Host/Precompiled.lean`). The code of the instance `instTensorScatterAddOpsBufferFloat64`
(`Kernel/Host/CsimpSwaps.lean`). -/
@[instance_reducible] def tensorScatterAddOpsAuto64 : TensorScatterAddOps (Buffer Float64) Float64 where
  tensorScatterAdd {_ _ _ shape} src srcMap dst dstMap :=
    if shape.numel < Tuning.current.f64.floor .scatterAdd then Loops64.scatterAdd src srcMap dst dstMap
    else scatterAddLarge64 src srcMap dst dstMap

end NumLean.KernelLang.Host
