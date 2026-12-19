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
* **The every-model triples are gone.** The previous API (`Model`, `St` with the model as a field, `Assn`,
  `St.at`, `St.push`, `St.pop`, `Stmt.Lemmas.wp_stmt`, `of_triple_at`, `at_mk`) is replaced; its tests are ported
  (`Tests/Kernel/IR/Vcgen.lean`), and the renames are in `docs/migrations/2026-12-kdsl-vcgen.md`.
* **A `let` and a call name their value.** The rules `spec_letMut` (statements and bodies) and `spec_impl₀ …
  spec_impl₁₂` have the precondition `∀ x, x = e.eval c σ.ρ → …` with the locals `(x, σ.ρ)` after them; `vcgen`
  introduces `x` and its equation. With the value in the locals instead (the first version), the locals after `n`
  `let`s hold every value, each value the locals it was evaluated in: a term shared in memory but exponential when
  traversed. On the Euler stage (about 80 locals with the temporaries of the calls) `simp` reached its maximal
  recursion depth. With the names, the condition is one hypothesis per local and linear in size.
* **A branch is two implications.** `Stmt.Lemmas.spec_ite` has the precondition
  `(k.eval c σ.ρ = true → wp t …) ∧ (k.eval c σ.ρ = false → wp e …)`. With `bif k.eval c σ.ρ then wp t … else wp e …`
  (the first version) `vcgen` walks neither branch when the condition is not decided: a branch in a loop
  (`k < m` at the index `k`) was left as `if … then wp … else wp …` after `simp`.
  **Its cost:** the rest of the body is the postcondition of both branches, so `k` sequential branches whose
  conditions are not decided give `2^k` goals (a probe of the review with 8 such branches: 512 goals, about 6.5 min).
  The acceptance kernels branch by `select` (an expression), one goal. Around it: `select` for a value chosen by a
  condition; for a statement-level branch, `Stmt.Lemmas.triple_ite` under a stated mid-condition, composed by
  `spec_seq` (the join by hand).
* **The condition is evaluated by an ordinary simp set**, `kernel_eval` (`IR/KernelEvalLemmas.lean`): the
  evaluation of the IR (`Expr.eval`, `Env.get`, `Env.set`, `Vars.vals`, `Bufs.get`), the integer operators and
  comparisons as Lean's (`min`, `max`, `Int.tmod`, `decide`), `select` as `if`, `vec(a, b, c)` as
  `SmallTensor.ofFn1 ![…]`, the vector operations as those of `SmallTensor` (`+`, `-`, `a • y`), and a call as
  the specification of the kernel function at its arguments: `kernel_fn f` declares `f.spec_apply`. Its tuple of
  arguments is not indexed (`no_index`): the type of the tuple is `Ty.denote R τ × …`, which the simp set keys as
  the `match` of the reducible `Ty.denote` while the goal is keyed reduced, so an indexed tuple never matches.
* **The body of a kernel as an equation** (kernel-unfold): `@[kernel_body] def k : ElemKernel τ := kernel% …`
  declares `k.body_eq : k.body = b` (`IR/Internal/KernelBodyAttr.lean`), `b` the body with the signature `k.sig` in
  place of the record `{ params := …, bufs := … }` that `kernel%` writes. The statement is about
  `c : Ctx R k.sig`; after `rw [k.body_eq]` the signature in the program and in the context is the same term, and
  `simp` unifies `S` at reducible transparency. `unfold k; dsimp only` also lets `vcgen` walk the body, but the
  signature of the IR is then the record and that of `c` is `k.sig`: `simp only [kernel_eval]` does not match a
  lemma whose `S` it must unify with both (seen on the face-speed kernel: `Expr.eval c ρ (Expr.ofFn1 ![…])` left
  unevaluated). K5 found `simp only [k]` to exceed the recursion depth on the 2D kernels.
* **The IR is printed in the kernel notation** (`Notation/Delab.lean`): `kbody% let x₀ := select(p₁ == 1, …) …
  return x₁[0] + x₅`, one statement per line; locals `x₀ x₁ …` by level (outermost first, so one local has one
  name in the whole body), parameters `pₖ`, input buffers `bₖ`, writable buffers `oₖ`, a call `f(x, y)`. The type
  of a value introduced by `vcgen` (`Ty.denote` unfolded to a `match` on a constructor) is printed reduced. A
  non-reducible alias `Val R τ` as the type of the binder was tried: the types print well but the simp set stops
  matching (its lemmas are stated at `SmallTensor R s`, `ℤ`), so it was rejected.

## A proof about a kernel

```lean
@[kernel_body] def eulerMinmodK : ElemKernel (.vec 3) := kernel% (n per : int) (γ h τ : real) [u] : real[3] => …

theorem eulerMinmodK_triple (c : Ctx R eulerMinmodK.sig) :
    Triple (Body.At.mk (c := c) eulerMinmodK.body) (fun _ => True) (fun v _ => v = eulerCellOf c) eposts := by
  rw [eulerMinmodK.body_eq]
  vcgen                          -- one hypothesis `x = Expr.eval c (…) e` per local, `e` printed as `kexpr% …`
  simp only [kernel_eval] at *   -- each hypothesis evaluated in the model
  simp only [*]                  -- the values put in the returned value
  rfl                            -- the target unfolded
```

`ElemKernel.Lemmas.evalAt_of_triple` turns the triple into `k.evalAt params bufs i odims = x`. The target
(`eulerCellOf c`, `Tests/Kernel/IR/VcgenEuler.lean`) is written with the specifications of the kernel functions
(`minmodSlopeOf`, `rusanovOf`, `fluxOf`, `maxSpeedOf`), the cells `cellAt B j` of the buffer and the neighbour index
`nbr n per g d` of the kernel.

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

## Measurements

On this machine under load (a load average of about 20 on 20 cores, other builds running), `lake env lean` on the
test file with one theorem removed at a time (the imports and definitions alone: 4.4–5.5 s):

| Theorem (`Tests/Kernel/IR/VcgenEuler.lean`) | Time | Proof |
| --- | --- | --- |
| `faceSpeedK_triple` (K5's `faceSpeedMinmodK`) | 1.5–2 s | 5 tactic lines |
| `eulerMinmodK_triple` (K5's `eulerMinmodK`) | 6.5–7.5 s | 5 tactic lines |

The condition `vcgen` leaves on the Euler kernel has 81 locals (with the temporaries of the calls), each a value
and its equation.

The profile of the Euler proof: `vcgen` 1.5–2.2 s, the two `simp`s about 3–4 s together (in one run of the scratch
version: 3.9 s), `rfl` 0.3 s, the kernel's check of the proof 1.2–1.4 s. The variant with `subst_vars` in the place
of `simp only [*]` took about 33 s (8.6 s of `subst_vars`, 17 s of sharing, preprocessing and kernel check of the
larger proof).

**The comparison with K5 is not like for like.** K5's evaluation proofs (Lanyon
`Euler/Internal/Spec/StageKernel.lean`, read at 527a169): about 40 s for three kernels, 15 lines of `simp only`
per kernel and about 110 lines of shared helpers (`eval_cell3`, `cellAt_periodic`, `flag_periodic`, …),
`maxRecDepth 20000`. The 40 s include the bridge to the tensor level; the 2 s and 7 s here do not, and the part of
K5's time spent in its evaluation steps alone was not measured. The two are not the same theorem. K5 states the value at the tensor
level (`… = eulerCell (law γ) .minmod bc h τ u i`, with the boundary as a `SystemBoundary`), so its proof also does
the bridge from the reads of the buffer to the rows of the tensor (`cellAt_periodic`, `cellAt_outflow`,
`readCell_fin`). The theorems here stop at the value in the model of the context, with the target written with the
neighbour index of the kernel (`nbr`) and the cells of the buffer (`cellAt`). They do what the evaluation part of
K5's proofs does (its first five `simp only`s); the bridge is not done here, and how long it takes on top of them
is not measured. The targets `faceSpeedOf` and
`eulerCellOf` are 10 and 22 lines; `cellAt` and `nbr` are 6 lines.

## The gaps of the brief and their tests

| Gap | What closes it | Test |
| --- | --- | --- |
| vcgen-model | `Stmt.At`, `Body.At`, `StAt` (`IR/WP.lean`); the rules of `IR/WPLemmas.lean` | `Tests/Kernel/IR/Vcgen.lean` (`sum_loop`, `staged_stores_writes`) |
| body-wp | `WP (Body.At c Γ τ) (τ.denote R) …`, `Body.Lemmas.spec_ret/letMut/seq`, `ElemKernel.Lemmas.evalAt_of_triple` | `Tests/Kernel/IR/Vcgen.lean` (`scaleK_evalAt`) |
| kfn-vcgen-call | `KFun.Lemmas.spec_impl` and `spec_impl₀ … spec_impl₁₂`; `f.spec_apply` of `kernel_fn` | `Tests/Kernel/IR/Vcgen.lean` (`scaleK_triple`), `VcgenEuler.lean` (calls of 2, 3 and 6 arguments) |
| kernel-unfold | `@[kernel_body]`, `k.body_eq` (`IR/Internal/KernelBodyAttr.lean`) | `Tests/Kernel/IR/Vcgen.lean` (`scaleK_triple`), `VcgenEuler.lean` |
| ir-delab | `Notation/Delab.lean` | `Tests/Kernel/Notation/Delab.lean` |
| acceptance | the two kernels by `vcgen` + `kernel_eval` in every model, at the level of the kernel's context (the buffer reads `cellAt`, the index `nbr`); **the tensor-level statement of K5 is open** | `Tests/Kernel/IR/VcgenEuler.lean` (`faceSpeedK_evalAt`, `eulerMinmodK_evalAt`) |
| (loops and branches in a body) | `spec_ite` as two implications, so that `vcgen` walks both branches under an undecided condition | `Tests/Kernel/IR/Vcgen.lean` (`count_below`) |

## Open

* A join rule for `Stmt.ite`: a rule that takes an intermediate assertion after the branch (as the join points of
  Lean's `mvcgen` for an `if` in `do`), so that sequential branches cost one goal each, not a product. Until then,
  the routes of "A branch is two implications".
* The upstream report of the `shareCommon` failure (the reproducer above); with it fixed, the generic
  `KFun.Lemmas.spec_impl` can be the `@[spec]` and the per-arity rules go.
* The names of the hypotheses: `vcgen` introduces `x✝`, while the IR prints the locals as `x₀ x₁ …`. A rule cannot
  choose the name of the binder `vcgen` introduces.
* Loops in a body: `spec_forRange` needs an invariant (`vcgen invariants`); the acceptance kernels have none.
  Work-group programs (`Prog`) have no `WP`.
* The bridge from `cellAt`/`nbr` to the rows of a tensor and the boundary of Lanyon (`cellAt_periodic`, …) is not
  in NumLean; with it, K5's tensor-level statements follow from the theorems here.
