# Kernel functions: buffers, several results, components, function arguments, fragments

What a kernel function may take and return beyond `KFun args ret` (`IR/KFun.lean`), how a piece of a kernel body
is shared, and what each form asks of a proof. The acceptance case is Lanyon's K5 (`~/scilean/Lanyon`, main
527a169): the Euler 1D and 2D stage kernels, in which a cell load is written out fifteen times per kernel, the
neighbour index four times, a reconstruction leaves `b ∓ σ/2` in every caller, and the flux and speed are one
function per axis. `docs/design/kernel-vcgen.md` is how a kernel's value is proved; this note adds the forms.

## The forms

| form | written | IR | obligation (`correct`) | `vcgen` rule |
| --- | --- | --- | --- | --- |
| buffer arguments | `kernel_fn cell3 [u] (j : int) : real[3]` | `KProc [.real] [.int] [.vec 3]` | `(impl bs xs ds).eval c ρ = ds.setAll ρ (spec (bs.views c.bufs) (xs.vals ρ))` | `KProc.Lemmas.spec_impl` (one rule, every arity) |
| several results | `kernel_fn faces (a b c : real[m]) : (real[m], real[m])` | `KProc [] [.vec m, .vec m, .vec m] [.vec m, .vec m]` | the same; `spec` is the tuple of the results | the same |
| a computed component | `U[1 + a]` for `a : int` | `Expr.comp` (already there) | none (an expression) | `Expr.eval` (`vcomp`) |
| static function arguments | `kernel_fn thetaK {pressure : KFun [.vec 3] .real} …` | a family of `KFun`/`KProc` | stated once for every argument (`pressure.correct`) | the rule of the instance |
| fragments | `kernel_frag loads5 (n per : int) [u] => …`, `splice% loads5(n, per, u)` | the statements, spliced | none: the fragment is syntax | the rules of its statements |
| Lean-built IR | `ir%(t : τ)(e₁, …)`, `kernel_expr% (x : real) : real => …` | the term `t` applied | none (an expression) | `Expr.eval` |
| specs at a model class | `kernel_fn f … at RealModelOps where …` | `KProcM bufs args rets` | at every `RealModelOps` model | `KProcM.Lemmas.spec_impl` |

**One new function type for buffers and several results.** `KProc bufs args rets` has the input buffers it reads
as arguments (`bufs`, element types), the values it takes (`args`) and the results it writes (`rets`):

* `spec : Bufs R bufs → Env R args → Env R rets`: the results from the views of the buffers and the values of the
  arguments, in every model;
* `impl : VarList S.bufs bufs → VarList Γ args → VarList Γ rets → Stmt S Γ`: the buffers are buffers of the caller's
  signature, the arguments and the results locals of the caller;
* `correct`: running `impl bs xs ds` sets the results `ds` (in order) to `spec` and changes nothing else.

`KFun args ret` stays as it is (the library, the complex functions and Lanyon use it): it is the case `bufs = []`,
`rets = [ret]` with a simpler type. Rejected: changing `KFun` itself (every `spec` and `correct` would take a tuple
of views, a migration of every kernel function for two features), and two new types (one per feature, each with its
own rules and notation).

**`VarList`, not `Vars`.** The tuples of `KProc` are a non-reducible inductive list of variables. With `Vars Γ ts`
(a reducible nested tuple) the specification of a call cannot be stated for a variable list of types: Lean's
`vcgen` fails with "loose bound variables at `shareCommon`" (the bug of `docs/design/kernel-vcgen.md`), which is
why `KFun` has a rule per arity. With `VarList` and the named results of type `KProc.Results R rets` (a plain
definition of `Env R rets`, not reducible) one rule serves every number of buffers, arguments and results. Checked
first (`.agentcall/kdsl-functions/KProcProbe.lean`): with `∀ ys : Env R rets` the same failure, with `Results` none.

**A call** is `f(u, a, b)` with the buffer arguments first (names of buffers of the kernel or of the function
around), then the arguments; `let (x, y) := f(…)` binds several results. As for `KFun`, every argument is a local
of the caller (computed once) and the results are new locals: the front end writes `kproc% (x, y) := f[u](t₀, t₁)`.
The implementation the notation builds computes every result into a local of its own and assigns the destinations
at the end, so `correct` holds whatever the destinations are (also when one is an argument).

**A computed component.** `U[a]` with `a : int` is `Expr.comp U a` (zero out of bounds), which the notation, the
semantics and the C lowering already had; K5 did not know. Its value is `vcomp U a`; at a literal or a natural
number it is the component (`Expr.Lemmas.vcomp_natCast`).

**Static function arguments.** A static binder of `kernel_fn` may be a kernel function (`{g : KFun [.vec 3]
.real}`), called in the implementation as `g(b)`; the specification uses `g.spec` and the proof `g.correct`. The
instance is a Lean application, `thetaK (pressure := pressureK)`, made when the kernel is built and named by a
definition (`def thetaPK : KFun … := thetaK (pressure := pressureK)`), which a kernel calls as `thetaPK(…)`; a
kernel under a binder `(p : KFun …)` calls `p(…)` directly. The functions a `kernel_fn` calls are looked up under
its static binders, and `spec_apply` names them (`f (g := g)`), as they are not found by unification. Rejected: a
syntax for static arguments at a call (`f{g := h}(…)`): the definition of the instance is one line and is the
name a proof unfolds.

**Fragments** are syntax. `kernel_frag loads5 (n per : int) [u] => let jm2 := …; let a := …` records the statements
(checked once as a kernel body with those parameters and buffers), and `splice% loads5(n', per', v)` in a kernel
body, a work-group step or a kernel function puts them there, with the names of the header replaced by the given
ones; the locals the fragment declares are in scope after it. The arguments are names (a `let` first for an
expression), and the replacement is of every occurrence of a header name, so a header name that the fragment binds
names a result at the splice: `kernel_frag nbrs5 (n per q qm2 qm1 q0 qp1 qp2 : int) => let qm2 := …` gives
`splice% nbrs5(nx, per, i, xm2, xm1, x0, xp1, xp2)`. A fragment may splice another. The fragment is kept as syntax
in an environment extension under a marker constant (found as a constant, through namespaces and `open`); the
spliced code is reported at the splice, a substituted name at its own place.

The replacement has no hygiene, so a name given at the splice may not be a local of the fragment (a name it binds
in a `let`, `let mut`, `let (…)`, a loop or a `sum%`/`vec%`/`mat%`, and that is not in its header): with
`kernel_frag addOne (x : real) => let t := 1.0; let r := x + t`, `let t := u[gid]; splice% addOne(t)` would compute
`1.0 + 1.0`, the fragment's `t` taking the place of the caller's, and is refused ("'t' is a local of the fragment
'addOne': give it another name"). For the same reason a name given for a header name that the fragment binds (a
result) may not be given for another header name too: `kernel_frag addTo (x y : real) => let y := 2.0; let r := x + y`
with `splice% addTo(a, a)` would read `2.0` for `x`, and is refused ("'a' is given for both 'x' and 'y', and the
fragment 'addTo' binds 'y'"); names read only may repeat. A Lean term bounding a range (`sum% k in [0:n]`) is not a
local of the fragment. Rejected: renaming the fragment's locals hygienically, as its locals are in scope
after it under their names. A fragment is checked as a kernel body: one meant for a `kernel_fn` that uses what only
a kernel has (`gid`) is accepted at `kernel_frag` and refused at its splice, where the error is reported. Rejected: a kernel function with several results for the same purpose (the
loads are calls then, and a proof sees a specification per fragment, which is the point of `KProc`; a fragment is
for sharing text, not for abstraction).

**Lean-built IR.** `ir%(t)(e₁, …, eₙ)` is the Lean term `t : Expr S Γ τ₁ → … → Expr S Γ τ` applied to the
expressions `eᵢ` at the place of the splice (no arguments: `t : Expr S Γ τ`), and the same as a statement for
`t : … → Stmt S Γ`. The type of the expression is written, `ir%(t : real)(…)` (the front end types an expression
before Lean elaborates `t`). `kernel_expr% (x : real) (v : real[n]) : real => e` is such a `t` written in the
notation: `fun (x : Expr S Γ .real) (v : Expr S Γ (.vec n)) => …` at the `S`, `Γ` of the expected type, or
`fun {S Γ} …` without one. Its names are its binders (no locals, parameters or buffers), and it calls no kernel
function (a call is a statement). With the two, a recursion at build time is written in the notation: the steps of a
Lean recursion over a size are `kernel_expr%`s (`Tests/Kernel/Notation/LeanBuiltIR.lean`: a determinant by Laplace
expansion, the same IR as the one written out).

**Specs at a model class.** A `KFun`'s specification holds in every model of `ROps` and `SmallTensorOps`, because
the semantics is stated there. Downstream functions are stated over `[RealModelOps R Rs]`, so a specification that
is such a function does not typecheck, and every specification was a copy with a bridge lemma. `KProcM` is
`KProc` with `spec` and `correct` quantified over `RealModelOps` models (the semantics at the model's `ROps` and
small tensors); a kernel whose value is proved at a `RealModelOps` model uses its rule. Rejected: a model class as a
parameter of `KProc` (the instances of a rule would be projections of a metavariable, which instance unification
does not solve) and an instance `SmallTensorOps` from `RealModelOps` alone (the model already has one, and the
specification would still need the model). `kernel_fn f … at RealModelOps where` declares one (always a
`KProcM`, its results a tuple as for a `KProc`); a kernel and another `KProcM` call it as a `KProc`, a `KFun` or a
`KProc` cannot (their proofs hold at every `ROps`): such a call is refused at the call (`'f' is specified at
'RealModelOps': only a kernel or a 'kernel_fn … at RealModelOps' may call it`), not left to an unprovable
`correct`. Its calls print as those of a `KProc`, `let x := f(…)`. At a model the numerals of a function over the model are casts
(`((1 : ℕ) : R)`), so a proof of `correct` uses the model's laws `RealModelOps.natCast_one`, `natCast_zero`
(`Tests/Kernel/Notation/ModelSpecs.lean`: a copy of Lanyon's `pressure` and `soundSpeed` as specifications, the
value of a kernel by `vcgen` at every model). The names of the expansion are `mkCIdent`s, as `KProcM` and
`RealModelOps` are above the notation.

## What a proof meets

* The buffer list of a call is written over `S.bufs` (an ascription in the front end), so that `kernel_body` writes
  `k.sig` in it; even then a `Var.here` in it is over the list `k.sig.bufs` reduces to, so `head_cons` does not
  apply (simp does not unfold `k` when it instantiates a variable): two `dsimproc`s in `kernel_eval`
  (`VarList.Lemmas.reduceHead`, `reduceTail`) take the head and the tail of a `cons` without that check.
* `setAll_eq` does not apply to a result named at `KProc.Results` (a plain definition): `setAll_results` does.
* The recipe of `docs/design/kernel-vcgen.md` is unchanged: `rw [k.body_eq]; vcgen; simp only [kernel_eval] at *;
  simp only [*]` (`Tests/Kernel/Notation/Procs.lean`, `EulerStage.lean`, `ModelSpecs.lean`).

## The acceptance

`Tests/Kernel/Notation/EulerStage.lean`: K5's Euler 1D and 2D stage kernels (seven kernels and K5's per-axis
functions copied) against short forms with the fragments `nbrs5`, `cell3`, `cell4`, `loads5`, `loads2`, the
procedure `facesK` (both face states), and the flux, the wave speed and the face flux along an axis (`fluxAK`
keeps K5's operations by `F[1 + a] := F[1 + a] + p`). The kernels are 59 lines against 153; with the fragments
and functions they share, 129 against 189. The same bits on the host at `Float64` (1D 5 and 1000 cells, 2D 5 × 6
and 48 × 40, periodic and outflow), and `eulerShortK_triple`: the value of `eulerShortK` is that of K5's
`eulerMinmodK` (`eulerCellOf`), by `vcgen`. The run time (`Benchmarks/EulerStageBenchmark.lean`, 2D Euler and Heun,
`64²`, `512²`, `1024²`, both boundaries, 1 thread, load 16–20 on 20 cores on 2026-12-20): 400–760 ns per cell for
both forms, with the order of the two changing from row to row (at `1024²` Euler 568 against 583 ns outflow, 642
against 632 periodic): the computed component along an axis given as a literal at the call costs nothing that this
load can show.

## Open

* A call of a `KProcM` is refused in a `KFun` or `KProc` when it is written in the notation; a `KProcM.impl`
  spliced with `ir%(t)(…)` is not seen (the term is Lean's), and the `correct` of the function is then unprovable
  without a clear error.
* A result of a procedure that is not used is still named (`_bL`): `let (…)` takes names, not `_`.
* A spec `SmallTensor.ofFn1 ![a, b, c]` does not compile (`inline` on `Fin.cases`, the Lean compiler), so a
  specification writes a vector by a helper (`vec3Of`, as Lanyon) and the proof rewrites the literal to it.
* `KFun` keeps its rules per arity; with a `Results`-like binder (and `VarList` locals) it could have one rule as
  `KProc` has. Not done: it changes the type of every `KFun` implementation.
