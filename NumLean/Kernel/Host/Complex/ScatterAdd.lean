/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.MovementLoops
public import NumLean.Kernel.Complex.Repr
public import NumLean.Kernel.Host.ScatterAdd

/-!
# The ordered scatter-add of complex scalars, by the real one on their parts

A tensor of `n` complex scalars is stored as the `2 n` reals of their parts (`Cx.flatPairs`, the same bytes on
`Buffer`, `Kernel/Complex/Repr.lean`). The complex scatter-add adds parts to parts, so it is two real scatter-adds
on that storage:

* `Cx.partMap n k`: the positions `k, k + 2, …` of the `2 n` reals (`k = 0`: the real parts, `k = 1`: the imaginary
  parts); `Cx.partLayout l k`: a layout of complex entries read on the reals of the part `k`;
* `Cx.scatterAddVia scat src srcMap dst dstMap`: the real scatter-add `scat` of the real parts, then of the
  imaginary parts, on the flat storages. With a `scat` that is `Vector.tensorScatterAdd` on the `Vector`s, it is
  the complex `Vector.tensorScatterAdd` (`Cx.Lemmas.toVector_scatterAddVia`, `Host/Complex/ScatterAddLemmas.lean`):
  every destination receives the parts of its contributions in the order of the indices, and complex addition
  adds parts (`ComplexPairArith`);
* `Host.Cx.scatterAddAuto thr`: the dispatch: NumLean's complex loop for small calls and where the launch on the parts does not serve the call, `scatterAddVia` of the real `Host.scatterAddAuto`
  otherwise; `Host.Cx.tensorScatterAddOpsAuto32`, `tensorScatterAddOpsAuto64`: the structures for `Complex32`,
  `Complex64`. They are the code of the instances
  `instTensorScatterAddOpsBufferComplex32`, `…Complex64` (`Kernel/Host/CsimpSwaps.lean`).

There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Cx

/-- The positions `k + 2 j` of `2 n` reals, for `j < n` and `k < 2`: the part `k` of `n` complex scalars. -/
def partMap (n k : Nat) (hk : k < 2) : FinHTupleMap h(n) h(n * 2) where
  toHTupleMap := ⟨h(k), h(h(2))⟩
  inBounds := by
    intro i hi
    cases i with | leaf i =>
    simp only [HTuple.Lemmas.elementwiseLT_leaf] at hi ⊢
    simp [HTupleMap.eval, HTuple.dot, HTuple.dotWith]
    omega

/-- A layout of complex entries read on the reals of the part `k` of their storage. -/
def partLayout {q : Rank} {shape : Shape q} {n : Nat} (l : Layout shape h(n)) (k : Nat) (hk : k < 2) :
    Layout shape h(n * 2) :=
  (partMap n k hk).comp l

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]
  {q : Rank} {shape : Shape q}

/-- **The complex scatter-add by a real one**: `scat` of the real parts, then `scat` of the imaginary parts, on the
flat storages of the parts. -/
@[inline] def scatterAddVia
    (scat : {m n : Nat} → R^[n] → Layout shape h(n) → R^[m] → Layout shape h(m) → R^[m]) {m n : Nat}
    (src : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m)) (dstMap : Layout shape h(m)) :
    Tensor K (Fin m) :=
  let s := flatPairs (R := R) src
  let d0 := scat s (partLayout srcMap 0 (by decide)) (flatPairs (R := R) dst) (partLayout dstMap 0 (by decide))
  ofFlatPairs (scat s (partLayout srcMap 1 (by decide)) d0 (partLayout dstMap 1 (by decide)))

end Cx

namespace Host.Cx

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]
  [KernelOps R] {q : Rank} {shape : Shape q}

/-- **The ordered scatter-add of a complex scalar on the host**: NumLean's loop below `thr` indices, and where the launch on the parts does not serve the call (the plan of the launch does not apply, an
injective destination, or a source read across the cache: `Host.serves`, `Host.redInner`, which a complex call
needs, since the launch reads every complex entry twice); the launch on the real and on the imaginary
parts otherwise (`Cx.scatterAddVia` of `Host.scatterAddAuto`). `loop` is NumLean's loop, by default the generic one; the structures of
the scalars give their own (`LoopsC64.scatterAdd`), which runs one index where the two layouts are the same. -/
@[inline, jit_unfold] def scatterAddAuto (thr : Nat) {m n : Nat}
    (src : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m)) (dstMap : Layout shape h(m))
    (loop : Tensor K (Fin n) → Layout shape h(n) → Tensor K (Fin m) → Layout shape h(m) → Tensor K (Fin m) :=
      fun src srcMap dst dstMap => ArrayType.tensorScatterAdd src srcMap dst dstMap) : Tensor K (Fin m) :=
  if shape.numel < thr then loop src srcMap dst dstMap
  else
    let A := Layout.axes2 srcMap dstMap
    if ScatterAdd.ok A && serves A shape.numel && redInner A then
      KernelLang.Cx.scatterAddVia (Rs := Rs) (fun s sm d dm => Host.scatterAddAuto 0 s sm d dm) src srcMap dst dstMap
    else loop src srcMap dst dstMap

/-! ### The structures of the complex float scalars: a dispatch between two definitions of the scalar -/

-- the kernels that it launches are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- `scatterAddAuto` at `Complex32` above the threshold. A definition of its own: the compiler does not specialize inside the
instance (`docs/design/instance-methods.md`). -/
@[jit_unfold] def scatterAddLarge32 {m n : Nat} (src : Complex32^[n]) (srcMap : Layout shape h(n)) (dst : Complex32^[m])
    (dstMap : Layout shape h(m)) : Complex32^[m] :=
  scatterAddAuto (R := Float32) (Rs := Buffer Float32) 0 src srcMap dst dstMap LoopsC32.scatterAdd

-- the kernels that it launches are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- `scatterAddAuto` at `Complex64` above the threshold. A definition of its own: the compiler does not specialize inside the
instance (`docs/design/instance-methods.md`). -/
@[jit_unfold] def scatterAddLarge64 {m n : Nat} (src : Complex64^[n]) (srcMap : Layout shape h(n)) (dst : Complex64^[m])
    (dstMap : Layout shape h(m)) : Complex64^[m] :=
  scatterAddAuto (R := Float64) (Rs := Buffer Float64) 0 src srcMap dst dstMap LoopsC64.scatterAdd

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The ordered scatter-add of `Complex32` on `Buffer Complex32`**: the real dispatch of `Float32` on the parts.
The code of the instance `instTensorScatterAddOpsBufferComplex32` (`Kernel/Host/CsimpSwaps.lean`). -/
@[instance_reducible] def tensorScatterAddOpsAuto32 : TensorScatterAddOps (Buffer Complex32) Complex32 where
  tensorScatterAdd {_ _ _ shape} src srcMap dst dstMap :=
    if shape.numel < Tuning.current.f32.floor .scatterAdd then LoopsC32.scatterAdd src srcMap dst dstMap
    else scatterAddLarge32 src srcMap dst dstMap

-- the kernels that the methods launch are compiled in `Host/Precompiled.lean`
set_option linter.numlean.jitSites false in
/-- **The ordered scatter-add of `Complex64` on `Buffer Complex64`**: the real dispatch of `Float64` on the parts.
The code of the instance `instTensorScatterAddOpsBufferComplex64` (`Kernel/Host/CsimpSwaps.lean`). -/
@[instance_reducible] def tensorScatterAddOpsAuto64 : TensorScatterAddOps (Buffer Complex64) Complex64 where
  tensorScatterAdd {_ _ _ shape} src srcMap dst dstMap :=
    if shape.numel < Tuning.current.f64.floor .scatterAdd then LoopsC64.scatterAdd src srcMap dst dstMap
    else scatterAddLarge64 src srcMap dst dstMap

end Host.Cx

end NumLean.KernelLang
