# Kernel-DSL fixes of the K5 gaps (December 2026, for downstream packages)

What changes for code and proofs written against NumLean before these fixes (`docs/design/kernels.md`, "Kernel-DSL
fixes of the K5 gaps").

## Terms of the notation

| Was | Is | What to do |
|---|---|---|
| `vec(a, b, c)` elaborated to `Expr.vofFn ![a, b, c]` | `Expr.ofFn1 (n := 3) ![a, b, c]` | restate lemmas on `Expr.vofFn ![…]` on `Expr.ofFn1 ![…]`; rewrite with `Expr.Lemmas.eval_ofFn1` (`Kernel/Complex/Internal/Strip.lean`, `ofFlat_eval_pair`, is an example) |
| `[[a, b], [c, d]]` | `Expr.ofFn2 (m := 2) (n := 2) ![![a, b], ![c, d]]` | the same, with `eval_ofFn2` |
| `x[i, j]` at the launch indices `@[i < m, j < n]` loaded at `var i * dim(x, 1) + var j` | loaded at `gaxis 2 0 * dim(x, 1) + gaxis 2 1` (same value; the C of every two-axis per-element kernel that reads so changes) | a proof that unfolds the body and matches the index syntactically sees `Expr.gaxis`; `simp [Expr.eval]` gives `axisIndex …` |
| a call of a kernel function inside `vec%`, `sum%`, `mat%` was refused | lowered to a `let mut` vector (matrix) filled by staged loops before the statement | nothing; the IR of such a kernel has the extra statements |
| `let x : τ := e` took the type of `e` | `e` is elaborated at `τ` | nothing, unless code relied on the declared type being ignored |

## Classes and functions

* `RealModelOps` has two fields, `natCast_zero : ((0 : ℕ) : R) = 0` and `natCast_one : ((1 : ℕ) : R) = 1`, with the
  default `by first | rfl | simp`. An instance where neither closes them writes them out.
* `Expr.ownLoads`, `Stmt.ownLoads`, `Body.ownLoads` take a flag `(ax : Bool := false)` after `w`. Source code is
  unchanged; meta code that builds the application with `mkAppN` passes one more argument (`Bool.false` for the old
  check; `Kernel/Map/Compile.lean` does so).
* `@[jit_precompile]` writes out, before it evaluates a kernel, the definitions that the interpreter may not run
  (`Host.Jit.inlineUncompiled`): a kernel function of a package needs no `meta import` of its module anymore.

## `simp`

* `HTuple.Lemmas.numel_leaf`, `numel_unit`, `numel_prod` are proved by a rewrite, not `rfl`. `simp` still rewrites
  `h(n).numel`, `h().numel`, `(prod ns ms).numel` where they stand alone, but no longer inside dependent positions (the
  implicit extent of `Tensor.ofFn f : Tensor (R^⟦m⟧) I`, the type of a `Fin h(n).numel`). A proof that relied on that
  adds `HTuple.numel` to its `simp` set (its equations are `rfl`), as five proofs of NumLean now do.
* `Ty.Lemmas.scalar_vec` (`@[simp high]`) turns `Ty.scalar (.vec n) v k` into `v[k]`; `scalar_arr` gives
  `SmallTensor.getFlat v ⟨c, _⟩` for other arrays.

## Proofs about launches

* A kernel whose launch a proof rewrites with `ElemKernel.Lemmas.getElem_run`/`getElem_runArr` on a literal parameter
  tuple is declared `@[reducible] def` (`Tests/Kernel/Run/LaunchLemmas.lean`).
