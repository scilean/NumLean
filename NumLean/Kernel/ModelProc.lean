/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Model
public import NumLean.Kernel.IR.KProc

/-!
# Kernel procedures specified at a model: `KProcM`

`KProcM bufs args rets` is a kernel procedure (`KProc`, `IR/KProc.lean`) whose specification and proof are
quantified over the models `RealModelOps R Rs` (`Kernel/Model.lean`) instead of over `ROps R` and
`SmallTensorOps R Rt`: the semantics is that of the model's `ROps` and small tensors (`SmallRep`), so the
specification may be a function of code generic in the model, such as Lanyon's `Lanyon.Euler.pressure γ U`. The
implementation is the same IR as that of a `KProc`.

`kernel_fn f … at RealModelOps where …` declares one (`Notation/Syntax.lean`); a kernel and another procedure at a
model call it as they call a `KProc`. A `KFun` or `KProc` cannot call it: their proofs hold in every model of
`ROps`. The rule of `vcgen` is `KProcM.Lemmas.spec_impl` (`Kernel/ModelProcLemmas.lean`), for a kernel whose value
is proved at a model.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- A kernel procedure specified at the models `RealModelOps` (module documentation). -/
structure KProcM (bufs args rets : List Ty) where
  name : String
  spec : {R Rs : Type} → [RealModelOps R Rs] → Bufs R bufs → Env R args → Env R rets
  impl : {S : Sig} → {Γ : List Ty} → VarList S.bufs bufs → VarList Γ args → VarList Γ rets → Stmt S Γ
  correct : ∀ {R Rs : Type} [RealModelOps R Rs] {S : Sig} {Γ : List Ty} (c : Ctx R S) (ρ : Env R Γ)
    (bs : VarList S.bufs bufs) (xs : VarList Γ args) (ds : VarList Γ rets),
    (impl bs xs ds).eval c ρ = ds.setAll ρ (spec (bs.views c.bufs) (xs.vals ρ))

end NumLean.KernelLang
