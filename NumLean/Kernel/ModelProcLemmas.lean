/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.ModelProc
public import NumLean.Kernel.IR.WPLemmas

/-!
# Theorems about kernel procedures specified at a model

* `KProcM.Lemmas.eval_impl`: `correct` as a rewrite;
* `KProcM.Lemmas.spec_impl`: **the call** for `vcgen`, at a model `RealModelOps R Rs`: the results get `f.spec`
  of the views of the buffers and the values of the arguments, named with their equation (as
  `KProc.Lemmas.spec_impl`).
-/

@[expose] public section

open Std.WP Lean.Order

set_option experimental.vcgen true

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [RealModelOps R Rs] {S : Sig} {Γ : List Ty} {bufs args rets : List Ty}

namespace KProcM.Lemmas

/-- `correct` as a rewrite. -/
theorem eval_impl (f : KProcM bufs args rets) (c : Ctx R S) (ρ : Env R Γ) (bs : VarList S.bufs bufs)
    (xs : VarList Γ args) (ds : VarList Γ rets) :
    (f.impl bs xs ds).eval c ρ = ds.setAll ρ (f.spec (bs.views c.bufs) (xs.vals ρ)) :=
  f.correct c ρ bs xs ds

variable {c : Ctx R S} {eposts : EStack⟨⟩} {Q : Unit → StAt R S Γ → Prop}

/-- **The call of a kernel procedure specified at a model**, for every number of buffers, arguments and results. -/
@[spec] theorem spec_impl (f : KProcM bufs args rets) (bs : VarList S.bufs bufs) (xs : VarList Γ args)
    (ds : VarList Γ rets) :
    Triple (Stmt.At.mk (c := c) (f.impl bs xs ds))
      (fun σ => ∀ ys : KProc.Results R rets, ys = f.spec (bs.views c.bufs) (xs.vals σ.ρ) →
        Q () ⟨ds.setAll σ.ρ ys, σ.ws ++ (f.impl bs xs ds).writes c σ.ρ⟩) Q eposts :=
  Triple.iff.mpr fun σ h => by
    rw [Stmt.Lemmas.wp_eq, f.correct]
    exact h _ rfl

end KProcM.Lemmas

end NumLean.KernelLang
