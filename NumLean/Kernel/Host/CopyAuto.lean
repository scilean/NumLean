/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Float
public import NumLean.Interface.Host.MovementLoops
public import NumLean.Interface.Host.TensorType
public import NumLean.Kernel.Host.Jit.KernelOps
public import NumLean.Kernel.Host.Precompiled
public import NumLean.Kernel.Host.Team
public import NumLean.Kernel.Ops.UpdateLemmas

/-!
# `TensorType` of the host

* `Host.copySliceAuto thr`: the dispatch of `copySlice`: NumLean's loop for a small call or one axis, the launch of
  `Ops.copySlice` (`Ops/Update.lean`) otherwise;
* `Host.tensorTypeAuto32`, `tensorTypeAuto64`: NumLean's generic `TensorType` (`Internal.instTensorTypeKs`) at `Float32`,
  `Float64` with that `copySlice`, and its laws; the threshold is the floor of the key `copySlice` in the tuning
  tables of this build (`Host.Tuning.current`; by
  default the measured threshold `Host.Tuning.thresholdsOne .copySlice`, `Host/Tuning.lean`; the dispatch is
  equal to NumLean's loop for every threshold, so a tuning file changes its speed only). They are **the code** of
  the instances `instTensorTypeBufferFloat32`, `instTensorTypeBufferFloat64` (`Interface/Host/Float.lean`),
  attached by `@[csimp]` (`Kernel/Host/CsimpSwaps.lean`; the equality: `Host/CopyAutoLemmas.lean`);
* `Host.Cx.tensorTypeAuto32`, `Cx.tensorTypeAuto64`: the same for `Complex32`, `Complex64`, NumLean's loops at every size.

The other methods (`copyGather`, `copySliceSelf`, `swapSliceSelf`) are NumLean's loops. Proof obligations kept here, for the
dispatch and the laws of the structures: `Host.Lemmas.copySliceWith_eq_loop`, `Host.Lemmas.copySliceAuto_eq`.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor

section

variable {q : Rank} {shape : Shape q}

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The launch of `copySlice` on the axes `ax` of its two layouts, which the caller has computed (`hax`). -/
@[jit_unfold] def copySliceWith {n m : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) (ax : List (Nat × List Int))
    (hax : ax = Layout.axes2 srcMap dstMap) : R^[m] :=
  Ops.Internal.updateWith .set 0 src srcMap dst dstMap hdst
    (Grid.ofAxes shape.numel ax (by subst hax; exact (Layout.grid2 srcMap dstMap).n_eq)) (by subst hax; rfl)
    ((Layout.offZ srcMap :: Axes.strides ax 0) ++ (Layout.offZ dstMap :: Axes.strides ax 1)) (by subst hax; rfl)

/-- The launch of `copySlice` is NumLean's loop. (Proof obligation of `copySliceAuto`.) -/
theorem Lemmas.copySliceWith_eq_loop {n m : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) (ax : List (Nat × List Int))
    (hax : ax = Layout.axes2 srcMap dstMap) :
    copySliceWith src srcMap dst dstMap hdst ax hax = ArrayType.copySlice src srcMap dst dstMap hdst := by
  apply Tensor.Lemmas.toVector_injective
  refine (congrArg Tensor.toVector (Ops.Internal.updateWith_eq .set 0 src srcMap dst dstMap hdst _ _ _ _)).trans ?_
  refine (KernelLang.Ops.Lemmas.toVector_copySlice src srcMap dst dstMap hdst).trans ?_
  exact (Tensor.Lemmas.toVector_ofVector _).symm

/-- The part of `copySliceAuto` from the threshold on. Whether this process has several threads (`Host.Par.many`) decides between
two equal results. -/
@[specialize, jit_unfold] def copySliceLarge {n m : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) (worth : Nat → Bool := fun _ => false) : R^[m] :=
  let ax := Layout.axes2 srcMap dstMap
  (Par.many ()).lift
    (fun many =>
      if ax.length < 2 && !(worth shape.numel && many) then ArrayType.copySlice src srcMap dst dstMap hdst
      else copySliceWith src srcMap dst dstMap hdst ax rfl)
    (by intro a b; simp only [Lemmas.copySliceWith_eq_loop, ite_self])

/-- **The `copySlice` of the host**: NumLean's loop below `thr` entries and when the
normalised axes of the two layouts are one axis (two contiguous layouts: one `memcpy`; a strided vector: NumLean's
strided loop is as fast); the launch of `Ops.copySlice` otherwise (a transpose, a block of a matrix: faster than NumLean's
loop, `docs/performance/host.md`). `worth`: whether a copy of that many entries may be worth a team (`Host.teamWorth`); one that
several threads would run takes the launch even for one axis. Equal to NumLean's loop (`Host.Lemmas.copySliceAuto_eq`). -/
@[inline, jit_unfold] def copySliceAuto (thr : Nat) {n m : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) (worth : Nat → Bool := fun _ => false) : R^[m] :=
  if shape.numel < thr then ArrayType.copySlice src srcMap dst dstMap hdst
  else copySliceLarge src srcMap dst dstMap hdst worth

/-- **The `copySlice` of the host is NumLean's loop.** -/
theorem Lemmas.copySliceAuto_eq (thr : Nat) {n m : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) {worth : Nat → Bool} :
    copySliceAuto thr src srcMap dst dstMap hdst worth = ArrayType.copySlice src srcMap dst dstMap hdst := by
  unfold copySliceAuto copySliceLarge
  split
  · rfl
  · induction Par.many () using Trunc.ind with
    | _ many => simp only [Trunc.lift_mk, Lemmas.copySliceWith_eq_loop, ite_self]

end

/-! ### The structures of the float scalars

Every method is a definition of the scalar (`Loops64.copySlice`, …, `Interface/Host/MovementLoops.lean`) or a dispatch between
two of them. The compiler does not specialize inside the instance (`docs/design/instance-methods.md`). -/

-- the kernels that it launches are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- `copySliceLarge` at `Float32`, with its schedule of threads. -/
@[jit_unfold] def copySliceLarge32 {n m : Nat} {q : Rank} {shape : Shape q} (src : Float32^[n]) (srcMap : Layout shape h(n))
    (dst : Float32^[m]) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) : Float32^[m] :=
  copySliceLarge src srcMap dst dstMap hdst (teamWorth (Tuning.current.f32.schedOf .axpy .fast).memory)

-- the kernels that it launches are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- `copySliceLarge` at `Float64`, with its schedule of threads. -/
@[jit_unfold] def copySliceLarge64 {n m : Nat} {q : Rank} {shape : Shape q} (src : Float64^[n]) (srcMap : Layout shape h(n))
    (dst : Float64^[m]) (dstMap : Layout shape h(m)) (hdst : dstMap.Injective) : Float64^[m] :=
  copySliceLarge src srcMap dst dstMap hdst (teamWorth (Tuning.current.f64.schedOf .axpy .fast).memory)

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The data movement of `Float32` on the host**: NumLean's loops, and for `copySlice` the dispatch `copySliceAuto` at the
threshold of the scalar. The code of the instance `instTensorTypeBufferFloat32`. -/
@[instance_reducible] def tensorTypeAuto32 : TensorType (Buffer Float32) where
  copyGather := Loops32.copyGather
  toVector_copyGather := ArrayType.toVector_copyGather
  copySlice {_ _ _ shape} src srcMap dst dstMap hdst :=
    if shape.numel < Tuning.current.f32.floor .copySlice then Loops32.copySlice src srcMap dst dstMap hdst
    else copySliceLarge32 src srcMap dst dstMap hdst
  toVector_copySlice src srcMap dst dstMap hdst := by
    rw [Loops32.copySlice_eq]
    exact (congrArg Tensor.toVector (Lemmas.copySliceAuto_eq _ src srcMap dst dstMap hdst)).trans
      (Tensor.Lemmas.toVector_ofVector _)
  copySliceSelf := Loops32.copySliceSelf
  toVector_copySliceSelf _ _ _ _ _ := by
    rw [Loops32.copySliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _
  swapSliceSelf := Loops32.swapSliceSelf
  toVector_swapSliceSelf _ _ _ _ _ _ := by
    rw [Loops32.swapSliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The data movement of `Float64` on the host**: NumLean's loops, and for `copySlice` the dispatch `copySliceAuto` at the
threshold of the scalar. The code of the instance `instTensorTypeBufferFloat64`. -/
@[instance_reducible] def tensorTypeAuto64 : TensorType (Buffer Float64) where
  copyGather := Loops64.copyGather
  toVector_copyGather := ArrayType.toVector_copyGather
  copySlice {_ _ _ shape} src srcMap dst dstMap hdst :=
    if shape.numel < Tuning.current.f64.floor .copySlice then Loops64.copySlice src srcMap dst dstMap hdst
    else copySliceLarge64 src srcMap dst dstMap hdst
  toVector_copySlice src srcMap dst dstMap hdst := by
    rw [Loops64.copySlice_eq]
    exact (congrArg Tensor.toVector (Lemmas.copySliceAuto_eq _ src srcMap dst dstMap hdst)).trans
      (Tensor.Lemmas.toVector_ofVector _)
  copySliceSelf := Loops64.copySliceSelf
  toVector_copySliceSelf _ _ _ _ _ := by
    rw [Loops64.copySliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _
  swapSliceSelf := Loops64.swapSliceSelf
  toVector_swapSliceSelf _ _ _ _ _ _ := by
    rw [Loops64.swapSliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _

/-- **The data movement of `Complex32` on the host**: NumLean's loops at every size, compiled once for the scalar. The code of the
instance `instTensorTypeBufferComplex32`. -/
@[instance_reducible] def Cx.tensorTypeAuto32 : TensorType (Buffer Complex32) where
  copyGather := LoopsC32.copyGather
  toVector_copyGather := ArrayType.toVector_copyGather
  copySlice := LoopsC32.copySlice
  toVector_copySlice _ _ _ _ _ := by
    rw [LoopsC32.copySlice_eq]
    exact Tensor.Lemmas.toVector_ofVector _
  copySliceSelf := LoopsC32.copySliceSelf
  toVector_copySliceSelf _ _ _ _ _ := by
    rw [LoopsC32.copySliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _
  swapSliceSelf := LoopsC32.swapSliceSelf
  toVector_swapSliceSelf _ _ _ _ _ _ := by
    rw [LoopsC32.swapSliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _

/-- **The data movement of `Complex64` on the host**: NumLean's loops at every size, compiled once for the scalar. The code of the
instance `instTensorTypeBufferComplex64`. -/
@[instance_reducible] def Cx.tensorTypeAuto64 : TensorType (Buffer Complex64) where
  copyGather := LoopsC64.copyGather
  toVector_copyGather := ArrayType.toVector_copyGather
  copySlice := LoopsC64.copySlice
  toVector_copySlice _ _ _ _ _ := by
    rw [LoopsC64.copySlice_eq]
    exact Tensor.Lemmas.toVector_ofVector _
  copySliceSelf := LoopsC64.copySliceSelf
  toVector_copySliceSelf _ _ _ _ _ := by
    rw [LoopsC64.copySliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _
  swapSliceSelf := LoopsC64.swapSliceSelf
  toVector_swapSliceSelf _ _ _ _ _ _ := by
    rw [LoopsC64.swapSliceSelf_eq]
    exact Tensor.Lemmas.toVector_ofVector _

end NumLean.KernelLang.Host
