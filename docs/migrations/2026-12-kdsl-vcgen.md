# `vcgen` at a fixed model (December 2026, for downstream packages)

What changes for code written against the triples of the kernel IR before this node (`docs/design/kernel-vcgen.md`).
The programs of `vcgen` carry the model and the context: a triple is about `Stmt.At.mk (c := c) s` (or
`Body.At.mk (c := c) b`) with `c : Ctx R S`, and an assertion is about `StAt R S Γ` (the locals `σ.ρ` and the stores
`σ.ws`). A triple in every model is a theorem `∀ R … (c : Ctx R S), Triple …`. Nothing changes a value or the
semantics (`Stmt.eval`, `Stmt.writes`, `Body.eval`).

| Was (`IR/WP.lean`, `IR/WPLemmas.lean`) | Is | What to do |
|---|---|---|
| `structure Model` (`R`, `Rt`, the instances) | gone: the model is a variable of the theorem | bind `{R : Type} [ROps R] {Rt …} [SmallTensorOps R Rt]` |
| `structure St S Γ` (`M`, `c`, `ρ`, `ws`) | `structure StAt R S Γ` (`ρ`, `ws`); the context is in the program | `σ.M.R` → `R`, `σ.c` → `c`, `σ.ρ`, `σ.ws` stay |
| `Assn S Γ` (`St S Γ → Prop`) | `StAt R S Γ → Prop` | write the type |
| `instance : WP (Stmt S Γ) …` (a triple about `s : Stmt S Γ`) | `WP (Stmt.At c Γ) …`, `WP (Body.At c Γ τ) (τ.denote R) …` | `Triple s P Q` → `Triple (Stmt.At.mk (c := c) s) P Q` |
| `St.at c φ` (an assertion about one model and context) | not needed: `fun σ => φ σ.ρ σ.ws` | write the assertion on `σ.ρ`, `σ.ws` |
| `St.push σ x`, `St.pop σ` | `⟨(x, σ.ρ), σ.ws⟩`, `⟨σ.ρ.2, σ.ws⟩` | write the structure |
| `Stmt.Lemmas.at_mk` | not needed (no `St.at`) | drop it from `simp` sets |
| `Stmt.Lemmas.wp_stmt s σ` | `Stmt.Lemmas.wp_eq s Q σ` (`s : Stmt.At c Γ`); for bodies `Body.Lemmas.wp_eq` | rename |
| `Stmt.Lemmas.of_triple h c ρ hP` (`hP` at the state `{ M, c, ρ }`) | `Stmt.Lemmas.of_triple h ρ hP` (`hP : P ⟨ρ, []⟩`; `c` from the triple) | drop `c` |
| `Stmt.Lemmas.of_triple_at h hP` | `Stmt.Lemmas.of_triple h ρ hP` | rename |
| `LoopInv S Γ`, `StagedInv S Γ` | `LoopInv R S Γ`, `StagedInv R S Γ` | add the model |
| `spec_letMut`: the rest at the locals `(e.eval …, ρ)` | the rest at `(x, ρ)` for every `x = e.eval c σ.ρ` (a hypothesis after `vcgen`) | after `vcgen`: `simp only [kernel_eval] at *; simp only [*]` |
| `spec_ite`: `bif k.eval … then wp t … else wp e …` | `(k.eval c σ.ρ = true → wp t …) ∧ (k.eval c σ.ρ = false → wp e …)` | nothing after `vcgen`; a hand use of the precondition splits it |
| no rule for a call of a kernel function | `KFun.Lemmas.spec_impl₀ … spec_impl₁₂` (`@[spec]`), `spec_impl`, `spec_impl_named` | nothing |

New: `ElemKernel.Lemmas.evalAt_of_triple` (from a triple about `k.body` to `k.evalAt`), the simp set `kernel_eval`,
`f.spec_apply` for every `kernel_fn f`, `@[kernel_body]` (`k.body_eq`), the IR printed in the kernel notation
(`pp.kernelIR`). Lanyon's `Spec/BodyWP.lean` (a stand-in outside its import closure) uses `Model`, `St`, `Assn`,
`St.at`, `St.push`, `St.pop`, `wp_stmt` and `of_triple_at`: it is replaced by these rules.
