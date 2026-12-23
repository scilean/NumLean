# The kernel-DSL branch (`kdsl`): what it changes

A summary of `main..kdsl` for the pull request, December 2026. The decisions and measurements are in
`docs/design/kernels.md` (and `kernel-vcgen.md` and `kernel-functions.md`); what downstream code changes is in
`docs/migrations/2026-12-kdsl-*.md`. The branch closes most of the kernel-language gaps that Lanyon's K5 and SciLeanAMR
recorded. All of it builds on the kernel launch of `main` (the JIT, `@[jit_precompile]`, `KernelOps` in the models).

## By node

| node | what it adds | design | migration |
| --- | --- | --- | --- |
| `kdsl-fix` | `kernel_fn` with hygienic binders; `vec(…)`/`[[…]]` type-correct at instance transparency; calls inside `vec%`/`sum%`/`mat%`; the literals `0`, `1` of a model; launch lemmas on literal tuples; the in-place check on two axes; `@[jit_precompile]` through a package's kernel functions; `numel_leaf` & co. as rewrites | kernels.md, "Kernels that proofs read" | `2026-12-kdsl-fix.md` |
| `kdsl-vcgen` | `vcgen` at a fixed model (`Stmt.At`, `Body.At`), one rule per statement and call arity, `simp only [kernel_eval]`, `@[kernel_body]`, the IR printed as `kernel%` notation | `kernel-vcgen.md` | `2026-12-kdsl-vcgen.md` |
| `kdsl-group` | the value of a work-group program of the shape *compute, share, use* (`Prog.Lemmas.out_eval_share`), tile independence, per-element kernels with several outputs (`ElemKernel.runSplit`), `Kernel.memo` of a family | kernels.md, "Work-group programs that proofs read" | `2026-12-kdsl-group.md` |
| `kdsl-loud` | no silent fall-backs: interpreted and tested launches counted and reported, a strict mode, `Tensor.ofFnKVerdict`, `@[jit_at_launch]`, `kernels_of%` | kernels.md, "No silent fall-backs" | `2026-12-kdsl-loud.md` |
| `kdsl-functions` | kernel procedures (`KProc`: buffer arguments, several results), components along an axis, function arguments, fragments (`kernel_frag`, `splice%`), IR built by Lean (`ir%`), specifications at `RealModelOps` | `kernel-functions.md` | (additive) |
| `kdsl-lang` | `if%`, `x ^ k` and `prodPow`, copies of shared arrays for read-then-store steps, `floorInt` compiled at the floats, the `let` of a pair in `compile_ofFn` | kernels.md, "The language of `kernel%`" | (additive) |
| `kdsl-offn` | `compile_ofFn` with `Bool` conditions, closed numbers as literals, decided branches, kernels over a function argument; `Tensor.updateK`, `ofFnK₂`/`ofFnK₃`, `ofWindowK`; `cexp` in complex maps | kernels.md, "`Tensor.ofFnK`", "The forms of a launch" | (additive) |
| `codegen-small-loops` | range loops in blocks (no recomputed bounds per row), direct stores into an output that no input shares, bounds of clamped and wrapping neighbours | kernels.md, "The loops of a host launch" | (none) |
| `kdsl-bounds` | natural subtraction under a guard, residues by a parameter without guards, `Prim.picks`, facts kept past an assignment, independence by groups, outputs of 1 MB and more staggered on huge pages, `Tensor.sumRows` | kernels.md, "Tables, natural subtraction, residues, huge pages" | (additive) |
| `kdsl-jit` | groups of axes `@[ib < nb, i[d] < e]`; a launch is one call (not inlined); registrations by SHA-256 digest; the `@[jit_precompile]` collector decides matches and conditions on known values, with a time limit per value | kernels.md, "Finding compiled code", "Groups of axes"; `host-jit.md` | `2026-12-kdsl-jit.md` |
| `kdsl-polish` | corrections of the docs (what was measured, the analysis of four runs, the expression `if%`), a test that could not fail made to (Vcgen), a random test that did not reach `2⁶³` made to (ExactFloor), this summary | — | — |

## Gaps closed, with their tests

| gap | test |
| --- | --- |
| kfn-arg-d | `Tests/Kernel/Notation/FnArgNames.lean` |
| notation-vofFn-type | `Tests/Kernel/Notation/VecTerms.lean` |
| kfn-in-staged | `Tests/Kernel/Notation/StagedCalls.lean` |
| kernel-literal-one | `Tests/Kernel/Run/LaunchLemmas.lean` |
| inplace-own-axes (rank 2) | `Tests/Kernel/Run/InPlaceAxes.lean` |
| jit-kfn | `Tests/Kernel/Host/JitPrecompile/KFunCall.lean`, `KFunDecl.lean` |
| tensor-flatrepr | `Tests/SmallTensor/RowsGeneric.lean` |
| vcgen-model, body-wp, kfn-vcgen-call, kernel-unfold | `Tests/Kernel/IR/Vcgen.lean`, `VcgenEuler.lean` |
| ir-delab | `Tests/Kernel/Notation/Delab.lean` |
| group-value, tile-independent, launch-memo-param | `Tests/Kernel/Run/GroupStage.lean` |
| elem-several-outs | `Tests/Kernel/Run/ElemSplit.lean` |
| lny-silent-interp, lny-bounds-verdict, lny-kernels-of, nf-cpu-supports (pinned) | `Tests/Kernel/Host/Fallbacks.lean` |
| amr-129 (the per-definition silencer) | `Tests/Kernel/Host/JitPrecompile.lean` |
| kfn-buffer-args, kfn-several-results | `Tests/Kernel/IR/KProc.lean`, `Tests/Kernel/Notation/Procs.lean` |
| kfn-axis-param, kfn-function-args | `Tests/Kernel/Notation/StaticFns.lean` |
| notation-splice | `Tests/Kernel/Notation/Fragments.lean`, `LeanBuiltIR.lean` |
| kfn-spec-model-classes | `Tests/Kernel/Notation/ModelSpecs.lean`; acceptance `EulerStage.lean` |
| amr-29 (`if%`) | `Tests/Kernel/Notation/StagedIf.lean` |
| amr-47 (powers) | `Tests/Kernel/Notation/Powers.lean` |
| amr-104 (1), amr-63 (NumLean's part) | `Tests/Scalar/ExactFloor.lean` |
| amr-124 (1), amr-30, amr-66, amr-37 (1) (vector locals) | `Tests/Kernel/Notation/VecLocals.lean` |
| amr-37 (2) (read-then-store steps) | `Tests/Kernel/Host/StoreOrder.lean` |
| amr-35 (a function of a position vector) | `Tests/Kernel/Notation/PosShapes.lean` |
| lny-let-pair-kernel | `Tests/Kernel/OfFn/PairLet.lean` |
| amr-39 (pinned) | group `KernelLang.Host.JitGeneric.run` |
| lny-ofFn-bool, lny-closed-nat-literal, lny-kernel-fnarg, lny-ofFnK-inplace | `Tests/Kernel/OfFn/FrontEnd.lean` |
| the range loop on a short inner axis, late stores (codegen-small-loops) | `Tests/Kernel/Host/JitCore.lean` (the flag of phase 1), `Benchmarks/OfFnKBench.lean`; Lanyon's Euler rows measured |
| launch-bounds-select, launch-bounds-flat | `Tests/Kernel/Machine/InBounds.lean`, `Tests/Kernel/Host/Fallbacks.lean` (`nextN`) |
| lny-nat-sub-bounds | `Tests/Kernel/Machine/Neighbours.lean` |
| lny-residue-hoist | `Tests/Kernel/Codegen/Text.lean`, `Tests/Kernel/Codegen/HostCheck.lean` |
| lny-smalltensor-ext-nat | `Tests/SmallTensor/Convert.lean` |
| lny-hugepage-aliasing | `Tests/Kernel/Host/OutputOffsets.lean` |
| amr-31 (axes generic in `d`) | `Tests/Kernel/Notation/AxisGroups.lean` |
| amr-126 (inlined launches) | `Tests/Kernel/Host/LaunchCode.lean` |
| amr-127 (digest keys) | `Tests/Kernel/Host/Digest.lean` |
| amr-128 (the collector) | `Tests/Kernel/Host/JitPrecompile.lean`, `JitPrecompile/Kernels.lean` |

The gap lists of the downstream projects are not edited by this branch: they still list these gaps as open.

## Gaps left partly open

* **amr-21** (bounds of table-driven kernels): facts past an assignment are kept, (b); open: monotone CSR pointers (a),
  a negative sentinel (c), a residue by a table entry (e), relations between integers (f).
* **amr-23** (independence of table-driven stores): `Kernel.Lemmas.independent_of_groups`; open: the lemmas for stores
  at disjoint ranges that tables give, and SciLeanAMR's row loop.
* **amr-28**, the rest: `Kernel.bound` follows integers through an `int[d]`, the bounds analysis does not, so a load at
  such an index keeps its test.
* **lny-smalltensor-runtime-size**: not done. Lean's compiler does not specialise on a literal `m`, so `R^⟦m⟧` code
  generic in `m` stays loops and heap objects (argued, not probed); the route is a launch at the literal `m`.
* Also partly: launch-lemmas (one axis only; the two-axis lemmas are open), lny-multi-output-host (scalar outputs
  only), lny-window-2d (no peeling of the edges), group-step-split (the lemma is there; the speed-up is not shown),
  amr-27 (group-uniform values, not started), amr-37 (3) and amr-10 (not judged), amr-129 (one attribute for a whole
  namespace). Each is under "Open" in `docs/design/kernels.md`.

## What downstream code needs

The migration notes, in the order of the branch: `2026-12-kdsl-fix.md`, `2026-12-kdsl-vcgen.md`,
`2026-12-kdsl-group.md`, `2026-12-kdsl-loud.md`, `2026-12-kdsl-jit.md` (the others' changes are additive).

**Lanyon at `527a169` does not build against this branch.** Found when its Euler rows were measured
(codegen-small-loops); the scratch copy then patched the three places, so the exact cause of each was not isolated:

* `Lanyon/Euler/Internal/Impl/StageFns.lean`, `vzip_mul_const`: the `simp` call leaves `c * y[…] = c * y[…]`, which
  `rfl` closes (probably because the extent of a small tensor is no longer rewritten inside implicit arguments,
  `2026-12-kdsl-fix.md`; not checked).
  `SmallTensor.Lemmas.ext_nat` is the extensionality that Lanyon's `vec_ext'` stands in for.
* The `evalAt_*` theorems of `Euler/Internal/Spec/StageKernel.lean`, `StagePositive.lean` and
  `Euler2D/Internal/Spec/StageKernel.lean`: `Env R k.sig.params` no longer matches the unfolded signature in the
  `simp only [ElemKernel.evalAt, …]` proofs. The route that replaces them is `vcgen` with `simp only [kernel_eval]` and
  `ElemKernel.Lemmas.evalAt_of_triple` (`2026-12-kdsl-vcgen.md`); K5's face-speed and minmod kernels are proved this way in
  `Tests/Kernel/IR/VcgenEuler.lean`.
* `LanyonTests/Maxwell.lean`, `kernelVerdicts`: the parameter tuples copied by hand from `#print …ofFnK_1` are no longer
  those that `compile_ofFn` builds (the parameters of the kernels changed). Replace the copy by
  `Tensor.ofFnKVerdict f c` (`2026-12-kdsl-loud.md`), which takes the function of the call site, not the tuple.

The kernels and the benchmark code of Lanyon built unchanged. Lanyon's own node replaces its stand-ins with the library's
forms.
