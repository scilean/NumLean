# `vcgen` on kernels: triples at a fixed model

How a theorem about the value of a kernel is proved with Lean's verification-condition generator (`Std.WP`, the
tactic `vcgen`), and why the API is shaped the way it is. The case that drove it is Lanyon's K5 (the hand-written
stage kernels of the Euler 1D run, `docs/design/kernel-proofs.md` there): `vcgen` walked a real kernel body, but the
condition it left lived in the model of the state (`σ.M.R` under nested record updates), printed as 3600 lines,
and did not close in 300 s, so every value proof went by evaluation.

## Decisions

* **The model and the context are in the program, not in the state.** `Std.WP.WP Prog Value Pred EPosts` has
  `Pred` as an `outParam`: the type of the program alone fixes the type of the assertions. A triple at a fixed
  model therefore needs a program type that carries the model: `Stmt.At c Γ` and `Body.At c Γ τ`, structures
  around a statement and a body, with the context `c : Ctx R S` (parameters, buffers, position of the work item;
  read-only while the work item runs) as a parameter of the type. The state is `StAt R S Γ`: the locals and the
  stores issued so far. A triple in every model is a theorem `∀ R … (c : Ctx R S), Triple …`.
* **A body's value is the returned value.** `WP (Body.At c Γ τ) (τ.denote R) …`: a postcondition is
  `fun v σ => v = …`, no result slot in the locals.
* **The every-model triples are gone.** The previous API (`St` with the model as a field, `Assn`, `St.at`) is
  replaced; its tests are ported (`Tests/Kernel/IR/Vcgen.lean`).

## The `shareCommon` failure: a bug of Lean

A `@[spec]` whose binder has the type of a *stuck reducible application* makes `vcgen` fail with "internal error,
expression has loose bound variables at `shareCommon`". Reduced to `Std` alone:

```lean
import Std.WP
import Std.WP.Triple.SpecLemmas
open Std.WP Lean.Order
set_option experimental.vcgen true

@[reducible] def Tup : List Unit → Type
  | [] => Unit
  | _ :: ts => Nat × Tup ts

structure Prog where
  {ts : List Unit}
  xs : Tup ts

instance : WP Prog Unit (Nat → Prop) EStack⟨⟩ where
  trans _ := PredTrans.mk (fun Q _ n => Q () n) fun hQ _ _ h => hQ () _ h

@[spec] theorem spec_prog {ts : List Unit} (xs : Tup ts) {Q : Unit → Nat → Prop} :
    Triple (Prog.mk xs) (Q ()) Q (⟨⟩ : EStack⟨⟩) := by
  sorry

example : Triple (Prog.mk (ts := [()]) (1, ())) (fun _ => True) (fun _ _ => True) (⟨⟩ : EStack⟨⟩) := by
  vcgen   -- error: internal error, expression has loose bound variables at `shareCommon`  Tup #0
```

Cause (Lean v4.37.0-rc2): `Pattern.shareCommon` (`Lean/Elab/Tactic/VCGen/SpecDB.lean`) runs the checked
`Sym.shareCommon` on the pattern's `varTypes`, which are open terms by construction (the type of a binder refers
to earlier binders). The check flags the reducible constant `Tup` (it does not unfold while `ts` is a variable),
and `repairAndShare` (`Lean/Meta/Sym/SymM.lean`) throws on an open term before it could admit it. The same check
rejects a `@[vcgen_simp]` lemma with such a binder (`ρ : Env R Γ`, `x : τ.denote R`).

In NumLean the binder is `xs : Vars Γ args` of a call `f.impl xs d` of a kernel function (`Vars`, `Env`,
`Ty.denote`, `Bufs` are reducible). Workarounds taken:

* the call rule `KFun.Lemmas.spec_impl` is stated for every `args`, and registered as `@[spec]` at `0 … 12`
  arguments (`spec_impl₀` … `spec_impl₁₂`): with a list literal the type unfolds;
* `Vars` not reducible was tried: then `simp [KFun.correct]` stops matching tuples `(a, b, ())` in existing proofs
  (they have the type `Var × Var × Unit`, which is `Vars Γ [τ₁, τ₂]` only by unfolding), so it was rejected;
* the evaluation of the condition is an ordinary `simp only [kernel_eval]` after `vcgen`, not `vcgen`'s own
  `@[vcgen_simp]` set.
