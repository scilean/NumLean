# No silent fall-backs (December 2026, for downstream packages)

What changes for code written against NumLean before this node (`docs/design/kernels.md`, "No silent fall-backs").
Nothing changes a value; what changes is what a program reports and what a test can ask.

## At run time

| Was | Is | What to do |
|---|---|---|
| a launch of at most `semanticsSmall` work items without compiled code, or whose numbers the host refuses, ran the interpreter with no message | the same, counted per description: `NumLean.KernelLang.interpretedLaunches : BaseIO (List (String × Nat))`; a line on standard error at the first one of each under `NUMLEAN_JIT=warn`; **a stop** under `NUMLEAN_STRICT_COMPILED=1` (unless `NUMLEAN_ALLOW_SEMANTICS=1`) | a test that must run compiled code asserts `(← interpretedLaunches) = []` after the run, or runs its child with `NUMLEAN_STRICT_COMPILED=1`. Lanyon's `kernels` stand-in and SciLeanAMR's `Impl.compiledKernel` can stay; the strict mode also catches a small launch whose integers the host refuses |
| a launch of compiled code whose bounds conditions failed ran the C with bounds tests, silently | counted per kernel: `NumLean.KernelLang.Host.Jit.testedLaunches : BaseIO (List (String × Nat))`; a line at the first one under `NUMLEAN_JIT=warn` | a benchmark asserts `(← Host.Jit.testedLaunches) = []`; Lanyon's tuples copied from `#print` can go |
| the stop of a large launch said "… which the interpreter runs silently" | "… up to which the interpreter runs without a stop" | a test that matched the old words |
| `defaultWhy k gdims : Unit → String` | `defaultWhy : Unit → String` (the size is added by `runSemanticsLarge`) | nothing, unless code called it |
| the stop of a large launch of the default `KernelOps` said "a launch of a kernel by the default `KernelOps`" | "the kernel X (the default `KernelOps`)", `X` as the host names a kernel | a test that matched the old words |
| `Host.Jit.whyRefused` ended with the size of the launch | the reason only; `runSemanticsLarge` adds the size to a stop | nothing |
| a cell of the JIT had 8 slots | 9: slot `8` counts the launches with bounds tests | nothing |

The entry text of every kernel that launches on operands stores its verdict (`hk_c[1] = hk_res;`): the cache of the JIT
compiles each such kernel once more, and modules with `@[jit_precompile]` rebuild.

## At elaboration

* `Tensor.ofFnKVerdict f (c := by compile_ofFn) : Host.Verdict` (`Kernel/Host/OfFnVerdict.lean`): the verdict of a
  `Tensor.ofFnK f` call site, from its function. `#guard Tensor.ofFnKVerdict (fun i : Fin n => …) == .i64In`.
* `@[jit_at_launch]`: the kernels of the definition are meant to compile at their first launch; the linter
  `linter.numlean.jitSites` passes over it. An error at a definition that launches no kernel of its own. The warning of
  the linter names it.
* `kernels_of% p without q r : List (Lean.Name × Kernel)` (`Kernel/Host/Jit/KernelsOf.lean`): the closed kernels that
  the declarations under `p` launch, each once; a declaration whose kernels cannot be read closed is an error that names
  it. **Lanyon** has a `kernels_of%` of its own (`LanyonTests/Kernels.lean`, by the names `<decl>.ofFnK_<i>`) with the
  same syntax: syntax is not scoped by namespaces, so the two are ambiguous in a module that imports both. On the bump,
  delete Lanyon's and map this one into its entries: `(kernels_of% Lanyon without Lanyon.Spec …).map fun (n, k) =>
  entry n.toString k` (its kernels are then also those launched by hand).
* `Host.Jit.cpuSupports : String → BaseIO Bool` already (since `e71a802c`): no change.
