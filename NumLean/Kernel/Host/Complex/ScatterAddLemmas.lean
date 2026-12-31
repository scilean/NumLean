/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Internal.ComplexScatterAdd

/-!
# The ordered scatter-add of complex scalars, by the real one on their parts: the theorems

Proved in `Host/Internal/ComplexScatterAdd.lean`:

* `Cx.Lemmas.toVector_scatterAddVia`: **the complex scatter-add by a real scatter-add that is the reference
  (`Vector.tensorScatterAdd`) is the complex reference**, for any complex scalar whose addition adds parts
  (`ComplexPairArith`);
* `Host.Cx.Lemmas.scatterAddAuto_eq`: the complex dispatch is NumLean's loop;
* `Host.Cx.Lemmas.tensorScatterAddOpsAuto32_eq`, `…64_eq`: the structures of the host are the instances
  `instTensorScatterAddOpsBufferComplex32`, `…Complex64` (the generic instance, named).
-/

@[expose] public section

namespace NumLean.KernelLang.Cx

open NumLean.Tensor

variable {q : Rank} {shape : Shape q}
variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]
  [ComplexPairArith R K]

/-- **The complex scatter-add by a real one that is the reference is the reference.** -/
theorem Lemmas.toVector_scatterAddVia
    (scat : {m n : Nat} → R^[n] → Layout shape h(n) → R^[m] → Layout shape h(m) → R^[m])
    (hscat : ∀ {m n : Nat} (s : R^[n]) (sm : Layout shape h(n)) (d : R^[m]) (dm : Layout shape h(m)),
      (scat s sm d dm).toVector = Vector.tensorScatterAdd s.toVector sm d.toVector dm)
    {m n : Nat} (src : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m))
    (dstMap : Layout shape h(m)) :
    (scatterAddVia (Rs := Rs) scat src srcMap dst dstMap).toVector
      = Vector.tensorScatterAdd src.toVector srcMap dst.toVector dstMap :=
  Internal.toVector_scatterAddVia scat hscat src srcMap dst dstMap

end NumLean.KernelLang.Cx

namespace NumLean.KernelLang.Host.Cx

open NumLean.Tensor

/-- **The complex dispatch of the host is NumLean's loop.** -/
theorem Lemmas.scatterAddAuto_eq {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks]
    [PairStorage R K Rs Ks] [ComplexPairArith R K] [KernelOps R] {q : Rank} {shape : Shape q}
    (thr : Nat) {m n : Nat}
    (src : Tensor K (Fin n)) (srcMap : Layout shape h(n)) (dst : Tensor K (Fin m)) (dstMap : Layout shape h(m)) :
    scatterAddAuto (Rs := Rs) thr src srcMap dst dstMap = ArrayType.tensorScatterAdd src srcMap dst dstMap :=
  Internal.scatterAddAuto_eq thr src srcMap dst dstMap rfl

/-- The ordered scatter-add of `Complex32` of the host is the instance of `Complex32`. -/
theorem Lemmas.tensorScatterAddOpsAuto32_eq : tensorScatterAddOpsAuto32 = instTensorScatterAddOpsBufferComplex32 :=
  Internal.tensorScatterAddOpsAuto32_eq

/-- The ordered scatter-add of `Complex64` of the host is the instance of `Complex64`. -/
theorem Lemmas.tensorScatterAddOpsAuto64_eq : tensorScatterAddOpsAuto64 = instTensorScatterAddOpsBufferComplex64 :=
  Internal.tensorScatterAddOpsAuto64_eq

end NumLean.KernelLang.Host.Cx
