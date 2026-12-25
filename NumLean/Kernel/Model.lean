/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.TensorAlgebraLemmas
public import NumLean.Interface.TensorType
public import NumLean.Kernel.Run.Launch
public import NumLean.Scalar.Platform
public import NumLean.Scalar.RCOpsLemmas
public import NumLean.Scalar.ROpsLemmas
public import NumLean.Storage.HostScalar

/-!
# Scalar model bundles

Tier 1. `RealModelOps R Rs` bundles a real scalar `R` with its tensor storage `Rs`: the scalar
operations `ROps`, the unsized `ArrayType` storage, the tensor ring operations, `Axpy`, and the backend
`KernelOps R` that runs the kernels of code generic in the scalar.
`ComplexModelOps R K Ks` is the complex counterpart over the real model: `RCOps R K`, the storage
`Ks` of `K` and the tensor operations. `LawfulRealModelOps` and `LawfulComplexModelOps` carry the
laws that floats break.

**Code generic in the scalar launches kernels on the backend of its model.** The model has the small tensors of the scalar
(`SmallRep`) and the backend (`toKernelOps`), so `{R Rs : Type} [RealModelOps R Rs]` maps, zips and reduces the tensors of `R` with
no binder of its own: every launch (`Tensor.map`, `Tensor.ofFnK`, `ElemKernel.run`) is the backend's, the host's at `Float32` and
`Float64` (`Kernel/Host/Jit/KernelOps.lean`, compiled code), a device's at its scalars. `toKernelOps` has no default: the instance
that a search finds for a scalar without a backend of its own is the host's, which runs a device scalar entry by entry, silently. A binder
`[KernelOps R]` beside the model is a second backend that has nothing to do with the model's: leave it out.

Code generic in the complex scalar too, with `[ComplexModelOps R K Ks]`, launches on the backend of the real model: a tensor of `K` is
the storage of its parts (`Kernel/Complex/Repr.lean`), and there is no `KernelOps K`. To map the tensors of `K` it needs
`[PairStorage R K Rs Ks]` and `[ComplexPairMapArith R K]` besides (`Kernel/Complex/Pair.lean`: the arithmetic of `K` is that of the
parts). A call at `Complex64` or `Complex32` needs neither. The kernels of a declaration are compiled with the package at the scalars of
`@[jit_precompile Float32, Float64]` (`Kernel/Host/Jit/Precompile.lean`), else at their first launch.

This file is above `Run/Launch.lean`, which has the class `KernelOps`. The instances are in `Kernel/Host/Model.lean`: `Float64`, `Float32`, `ℝ`
(real) and `Complex64`, `Complex32`, `ℂ` (complex). The default storages they use are in `Scalar/X/Storage.lean`.

`Tensor.ofReal`, `re`, `im` are the real embedding and the parts of a tensor of `K`; their laws are in `Kernel/ModelLemmas.lean`.

The model bundles fill their fields from existing instances and never write an operation again:
`RealModelOps.toAxpy := inferInstance` (so `Axpy R R` holds for every `[RealModelOps R Rs]`), and the `smul`
field of `RCOps` takes the `SMul` instance of the scalar.

Code that stores complex scalars in tensors (a Hessenberg matrix `K^[k + 1, k]`, the Givens rotations of
GMRES) takes the complex model next to the real one,
`{R Rs : Type} [RealModelOps R Rs] {K Ks : Type} [ComplexModelOps R K Ks]`, after which `K^[m, n]` needs no
further storage binders. `ComplexModelOps` extends `RCOps R K`, `ArrayType Ks K`,
`HasDefaultFlatRepr K Ks`, `TensorType Ks`, `TensorRingOps Ks K` and
`Axpy K K`. `RealModelOps R Rs` is an instance argument and not a parent, so there is no diamond and
`FieldOps R` has a single path; `R`, `Rs` and `Ks` are `outParam`s, so a call site that knows `K` infers
them. Instances: `Complex64` (storage `Buffer Complex64`), `Complex32` (`Buffer Complex32`) and `ℂ`
(`Array ℂ`, `instComplexModelOpsComplex`); `LawfulComplexModelOps` mirrors `LawfulRealModelOps` and has an
instance at `ℂ`. Tests: `Tests/Scalar/ComplexModel.lean`; `Tests/Scalar/ComplexModelDiamonds.lean` checks
the parent projections against the standalone instances and elaborates the generic signatures under a low
instance-search heartbeat limit.

There is **no real-case instance** `ComplexModelOps R R Rs`. It slows down and reroutes the existing
real-scalar instance search (the new parent projections are tried before `RealModelOps.toX`), for a feature
the model-per-scalar split does not need. So code generic in `K` needs a separate `[RealModelOps R Rs]`
version for a real `K`.
-/

@[expose] public section

namespace NumLean

/-- The real scalar `R` with its tensor storage `Rs`: the unsized `ArrayType` storage, which is also
the default storage of `R` (`HasDefaultFlatRepr R Rs`, a parent so that `TensorType Rs` and
`Tensor R I` can be stated), and the data-moving, algebraic and element-wise tensor operations on it.
The platform of `R` (`HasPlatform R`, `Scalar/Platform.lean`) is a parent, so that code generic in the
model selects by platform with `Platform.select R` and no binder of its own. -/
class RealModelOps (R : Type) (Rs : outParam Type) extends
  HasPlatform R,
  ROps R,
  -- lawful data structure operations
  ArrayType Rs R,
  HasDefaultFlatRepr R Rs,
  HasHostScalar R Rs,
  TensorType Rs,
  TensorRingOps Rs R,
  Axpy R R where
  /-- The family of the small tensors of `R` (`SmallTensorOps R SmallRep`): what the kernels of the kernel language
  take as values (`Tensor.ofFnK`, `ElemKernel.run`, `KernelOps R`), so that code generic in the scalar launches them
  with no binder beyond the model. -/
  SmallRep : {r : Tensor.Rank} → Tensor.Shape r → Type
  /-- The small tensors of `R`: the scalar's own instance (`instSmallTensorOpsFloat64`, `instSmallTensorOpsReal`). -/
  toSmallTensorOps : SmallTensorOps R SmallRep
  /-- **The backend of `R`**: it runs every launch of code generic in the model. The scalar's own instance of `KernelOps`: the host's
  (`KernelLang.Host.Jit.instKernelOpsHost`) at `Float32`, `Float64` and `ℝ`, the device's at a device scalar. No default, so that a
  backend that leaves it out is an error. -/
  toKernelOps : KernelLang.KernelOps R
  /-- **The casts of the numerals `0` and `1` are `0` and `1`.** A numeral of generic code may elaborate as a cast
  (`(γ - 1)` next to an entry of a small tensor is `γ - ((1 : ℕ) : R)`), and the kernels' literals `0` and `1` are the
  model's `0` and `1` (`KernelLang.litNatVal`); with these two laws every literal is the cast of its numeral
  (`RealModelOps.Lemmas.litNatVal_eq_natCast`). `rfl` at the floats, `Nat.cast_zero` at `ℝ`. -/
  natCast_zero : ((0 : ℕ) : R) = 0 := by first | rfl | simp
  /-- See `natCast_zero`. -/
  natCast_one : ((1 : ℕ) : R) = 1 := by first | rfl | simp
  /-- **The cast of a natural number through the integers is its cast**, for every `n`: a kernel casts integers (`real(↑n)`) and
  host code natural numbers, and with this law the same expression is one value in every model. `rfl` at the floats, whose integer
  cast is defined by the natural one (`Float.ofInt`, beyond the exact integers too), and `Int.cast_natCast` at `ℝ`. -/
  intCast_natCast : ∀ n : ℕ, ((n : ℤ) : R) = (n : R) := by intro n; first | rfl | simp

-- the small tensors of a model, at low priority: at a concrete scalar its own instance is found first, and it is
-- the same one (`Tests/Algebra/VectorSpaceDiamonds.lean`)
attribute [instance_reducible, instance low] RealModelOps.toSmallTensorOps

-- the backend of a model: above the host's instance (`instKernelOpsHost`, priority 100), which applies to every scalar, below an
-- instance of a backend for its own scalar (default priority), which is the same one (`Tests/Scalar/ModelKernelOps.lean`)
attribute [instance_reducible, instance 500] RealModelOps.toKernelOps

class LawfulRealModelOps (R : Type) {Rs : outParam Type}
    [RealModelOps R Rs] [ToReal R] : Prop extends
    LawfulROps R,
    LawfulTensorRingOps Rs R

/-- The complex-like scalar `K` over the real scalar `R` with its tensor storage `Ks`: the
complex counterpart of `RealModelOps R Rs`. It bundles the scalar operations `RCOps R K`, the
unsized `ArrayType` storage `Ks` of `K`, which is also the default storage of `K`
(`HasDefaultFlatRepr K Ks`, so that `K^[m, n]` can be stated), and the data-moving and algebraic
tensor operations on it, including `Axpy K K`.

The real scalar's model `RealModelOps R Rs` is an instance argument and not a parent, so `R`'s
arithmetic (`FieldOps R`, the argument of `RCOps R K`) has the single path
`RealModelOps.toROps → ROps.toFieldOps`. `R` is an `outParam` as in `RCOps`, so that a call site
that only knows `K` infers `R`; `Rs` is implicit, as it is determined by `R`. -/
class ComplexModelOps (R : outParam Type) {Rs : outParam Type} [RealModelOps R Rs]
    (K : Type) (Ks : outParam Type) extends
  RCOps R K,
  -- lawful data structure operations
  ArrayType Ks K,
  HasDefaultFlatRepr K Ks,
  TensorType Ks,
  TensorRingOps Ks K,
  Axpy K K where
  /-- The real embedding of a storage: element `i` is `make xs[i] 0` (imaginary parts zero). One
  pass, no fill. -/
  ofRealData (xs : Rs) : Ks :=
    ArrayType.ofFn (ArrayType.size xs) fun i => RCOps.make (ArrayType.get xs i.1 i.2) 0
  /-- The real parts of a storage: element `i` is `re zs[i]`. One pass, no fill. -/
  reData (zs : Ks) : Rs :=
    ArrayType.ofFn (ArrayType.size zs) fun i => RCOps.re (ArrayType.get zs i.1 i.2)
  /-- The imaginary parts of a storage: element `i` is `im zs[i]`. One pass, no fill. -/
  imData (zs : Ks) : Rs :=
    ArrayType.ofFn (ArrayType.size zs) fun i => RCOps.im (ArrayType.get zs i.1 i.2)
  size_ofRealData (xs : Rs) : ArrayType.size (ofRealData xs) = ArrayType.size xs := by
    intros; simp
  get_ofRealData (xs : Rs) (i : Nat) (h : i < ArrayType.size (ofRealData xs)) :
      ArrayType.get (ofRealData xs) i h =
        RCOps.make (ArrayType.get xs i (size_ofRealData xs ▸ h)) 0 := by
    intros; simp
  size_reData (zs : Ks) : ArrayType.size (reData zs) = ArrayType.size zs := by
    intros; simp
  get_reData (zs : Ks) (i : Nat) (h : i < ArrayType.size (reData zs)) :
      ArrayType.get (reData zs) i h = RCOps.re (ArrayType.get zs i (size_reData zs ▸ h)) := by
    intros; simp
  size_imData (zs : Ks) : ArrayType.size (imData zs) = ArrayType.size zs := by
    intros; simp
  get_imData (zs : Ks) (i : Nat) (h : i < ArrayType.size (imData zs)) :
      ArrayType.get (imData zs) i h = RCOps.im (ArrayType.get zs i (size_imData zs ▸ h)) := by
    intros; simp

attribute [simp] ComplexModelOps.size_ofRealData ComplexModelOps.get_ofRealData
  ComplexModelOps.size_reData ComplexModelOps.get_reData ComplexModelOps.size_imData
  ComplexModelOps.get_imData

/-- The laws of `ComplexModelOps` that floats break, mirroring `LawfulRealModelOps`. -/
class LawfulComplexModelOps {R : outParam Type} {Rs : outParam Type} [RealModelOps R Rs]
    (K : Type) {Ks : outParam Type} [ComplexModelOps R K Ks] [ToReal R] : Prop extends
    LawfulRCOps K,
    LawfulTensorRingOps Ks K

end NumLean

namespace NumLean.Tensor

/-! ## Real embedding, real and imaginary parts

`Tensor.ofReal : Tensor R I → Tensor K I`, `Tensor.re` and `Tensor.im : Tensor K I → Tensor R I`
for a complex model `ComplexModelOps R K Ks`: the storage conversions `ofRealData`, `reData`,
`imData` of the model on the data of the tensor (one pass over the storage, no boxing, no fill). Their
laws at `getElem` level are in `Kernel/ModelLemmas.lean` (`getElem_ofReal`, `getElem_re`, `getElem_im`).  -/

section RealImag

variable {R Rs : Type} [RealModelOps R Rs] {K Ks : Type} [ComplexModelOps R K Ks]
  {I : Type v} {nI : Nat} [IndexType I nI]

/-- The real embedding: element `i` is `make x[i] 0` (imaginary part zero). -/
@[inline] def ofReal (x : Tensor R I) : Tensor K I :=
  { data := ComplexModelOps.ofRealData K x.data
    size_data := (ComplexModelOps.size_ofRealData (K := K) x.data).trans x.size_data }

/-- The real parts: element `i` is `re z[i]`. -/
@[inline] def re (z : Tensor K I) : Tensor R I :=
  { data := ComplexModelOps.reData K z.data
    size_data := (ComplexModelOps.size_reData z.data).trans z.size_data }

/-- The imaginary parts: element `i` is `im z[i]`. -/
@[inline] def im (z : Tensor K I) : Tensor R I :=
  { data := ComplexModelOps.imData K z.data
    size_data := (ComplexModelOps.size_imData z.data).trans z.size_data }

end RealImag

end NumLean.Tensor
