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
| Lean-built IR | `ir%(t)(e₁, …)`, `kernel_expr% (x : real) => …` | the term `t` applied | none (an expression) | `Expr.eval` |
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
instance is a Lean application, `thetaK (pressure := pressureK)`, made when the kernel is built.

**Fragments** are syntax. `kernel_frag loads5 (n per : int) [u] => let jm2 := …; let a := …` records the statements
(checked once as a kernel body with those parameters and buffers), and `splice% loads5(n', per', v)` in a kernel
body or a kernel function puts them there, with the names of the header replaced by the given ones; the locals the
fragment declares are in scope after it. Rejected: a kernel function with several results for the same purpose (the
loads are calls then, and a proof sees a specification per fragment, which is the point of `KProc`; a fragment is
for sharing text, not for abstraction).

**Lean-built IR.** `ir%(t)(e₁, …, eₙ)` is the Lean term `t : Expr S Γ τ₁ → … → Expr S Γ τ` applied to the
expressions `eᵢ` at the place of the splice (no arguments: `t : Expr S Γ τ`), and the same as a statement for
`t : … → Stmt S Γ`. Its type is read off the Lean type of `t`. `kernel_expr% (x : real) (v : real[n]) => e` is such
a `t` written in the notation: `fun {S Γ} (x : Expr S Γ .real) (v : Expr S Γ (.vec n)) => …`. With the two, a
recursion at build time is written in the notation: the body of a Lean recursion over a size is a `kernel_expr%`
that splices the recursive call with `ir%`.

**Specs at a model class.** A `KFun`'s specification holds in every model of `ROps` and `SmallTensorOps`, because
the semantics is stated there. Downstream functions are stated over `[RealModelOps R Rs]`, so a specification that
is such a function does not typecheck, and every specification was a copy with a bridge lemma. `KProcM` is
`KProc` with `spec` and `correct` quantified over `RealModelOps` models (the semantics at the model's `ROps` and
small tensors); a kernel whose value is proved at a `RealModelOps` model uses its rule. Rejected: a model class as a
parameter of `KProc` (the instances of a rule would be projections of a metavariable, which instance unification
does not solve) and an instance `SmallTensorOps` from `RealModelOps` alone (the model already has one, and the
specification would still need the model).

## Open

* `KFun` keeps its rules per arity; with a `Results`-like binder (and `VarList` locals) it could have one rule as
  `KProc` has. Not done: it changes the type of every `KFun` implementation.
