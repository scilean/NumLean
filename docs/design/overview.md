# NumLean: design overview

The conventions and the architecture of the library: the naming convention, how the class families fit together,
integer indices, sparse formats, kernels and backends, and the layout of the files. The decisions behind the kernel
language are in `docs/design/kernels.md`; the rounding bounds in `docs/design/finite-precision.md`.

## Naming convention

  - `XOps A` means that type `A` provides the same operations as `X`
  - `XArrayOps As` means that `As` provides array bulk `X` operations
  - `XTensorOps As` means that `As` provides tensor bulk `X` operations
  - `XOps` classes carry the data and only the laws of the data, stated literally with default
    proofs `by intros; rfl`, like `ArrayType`, which has no `LawfulArrayType` (e.g.
    `RCOps.re_make`, `ROps.im_eq_zero`). Laws of arithmetic functions are never fields of an
    `XOps` class, even where they hold literally: they fix an evaluation, and signed zeros make
    them differ between real and complex scalars.
  - `LawfulXOps A` classes carry the arithmetic laws of an exact model, order, and anything NaN or
    `±∞` breaks (e.g. `LawfulRCOps.toComplex_mul`). `LawfulRoundingXOps A` classes carry the
    laws of floating-point evaluation, including the ones that hold exactly (e.g.
    `LawfulRoundingRCOps.re_add`, `LawfulRoundingROps.star_eq`).
  - Laws that hold for every instance of a subfamily go in a small Prop mixin, e.g.
    `ComplexPairOps` (`im (make a b) = b`, true for complex pairs, false on real scalars).
  - A law is never a hypothesis of a theorem: if a theorem needs it, it belongs in one of the
    classes above.

## How the class families fit together

* **Programs take `XOps`** (`ROps`, `RCOps`, `TensorRingOps`, …): the data and the literal laws that hold at floats.
* **`ToReal R`** is the noncomputable `toReal : R → ℝ`. It is a parameter of the law classes, never a parent, so
  a program never depends on it.
* **`LawfulXOps`** is the exact model: `toReal` is a bijective homomorphism (`LawfulROps`, `LawfulRCOps`), and
  `LawfulTensorRingOps` says that every method computes its `Vector` specification in the order of the
  specification. Instances exist at `ℝ`, `ℂ` and `Array` storage (`instLawfulTensorRingOpsArray`), never at float
  storage. The complex compiled kernels do compute the specification exactly (`Host.Cx.Lemmas.lawfulTensorRingOps`),
  so the tensor algebra of `Buffer Complex64` and `Buffer Complex32` gives the same bits whichever branch of its
  dispatch runs; the real ones fuse and reorder (see `# Kernels and backends`).
* **`LawfulRoundingXOps`** holds the laws of float evaluation: bounds against `toReal`, plus the operations that
  are exact. The exact models are rounding models with `u = η = 0` (`LawfulROps.toLawfulRoundingROps`), so a
  bound stated under `LawfulRoundingROps` covers `ℝ` as well as the floats.
* **`LawfulTensorScatterAddOps`** is lawful at the float storages too: its law only fixes the order: every
  destination adds its contributions in the order of the indices.
* **`ElementaryFnAccuracy R`** (`exp`, `log`, `sin`, …) is an assumption a theorem takes as an instance
  hypothesis. It has no float instance, because core calls libm; at `ℝ` its budget is `0`.

| class | instances |
|---|---|
| `LawfulROps` | `ℝ` |
| `LawfulRCOps` | `ℝ`, `ℂ` |
| `LawfulTensorRingOps` | `Array` storage |
| `LawfulRoundingROps` | `Float64`, `Float32`, and every `LawfulROps` |
| `LawfulRoundingRCOps` | `Complex64`, `Complex32`, `ℂ` |
| `LawfulRoundingTensorRingOps` | `Buffer Float64`, `Buffer Float32`, `Array ℝ` |
| `LawfulRoundingComplexTensorRingOps` | `Buffer Complex64`, `Buffer Complex32`, `Array ℂ` |
| `LawfulTensorScatterAddOps` | `Array` storage, `Buffer Float64`, `Buffer Float32`, `Buffer Complex64`, `Buffer Complex32` |

**What a float fact may say.** It must hold for every IEEE evaluation, in any order, with or without FMA: bounds
against `toReal`, the exactness of `neg`, `abs`, `max`, `min`, the comparisons, `floor`, `ceil`, `round` and
`0 + a`, the single rounding of a written `ROps.fma`, and finiteness. Never an identity that fixes the evaluation,
not even `axpy a x y = a * x + y` (the classes of the previous paragraph, whose law is the order itself, are the
exception). The finite-precision chapter of the manual is `docs/design/finite-precision.md`.

**Binders.** A program, an exact theorem and a bound:

```lean
def prog {R : Type} [ROps R] (x : R) : R := ...                           -- computation only
theorem exact {R : Type} [ROps R] [ToReal R] [LawfulROps R] ...          -- exact at ℝ
theorem bound {R : Type} [ROps R] [ToReal R] [LawfulRoundingROps R] ...  -- floats and ℝ
```

## Integer indices

`Fin n` is the default index type (`R^[n]`). `Idx lo hi` is an `Int` with `lo ≤ i < hi`, so a tensor can be indexed
by a range that does not start at `0` (`R^[Idx lo hi]`, `R^[Idx (-1) (n + 1), Idx 0 m]`). `Idx.equivFin` is the
bijection with `Fin`, and `Idx.sum_eq_sum_fin` and `Idx.sum_eq_sum_Ico` move sums over `Idx` to `Fin` and to `Finset.Ico`.

`Idx64 lo hi` and `Idx32 lo hi` are the notations for `IdxOf Int64 lo hi` and `IdxOf Int32 lo hi`. They are indices
*into* tensors, not index types (there is no `IndexType`), and they are unboxed (`u64`, `u32`).

`x[·]` accepts raw indices through `UntypedIndex`:
* on `Fin n`: `Nat`, `Int`, `Int64`, `Int32`, `USize`;
* on `Idx lo hi`: `Int`, `Nat`, `Int64`, `Int32`;
* an `Idx` or `IdxOf` of other bounds, through its value.

The bounds are proved by `get_elem_tactic` through `idx_bounds`. Overflow is a hypothesis of the signature
(`n < 2^63`), never part of the type. The simp normal form is raw `Nat` on `Fin` tensors and raw `Int` on `Idx`
tensors; a tensor's own typed index stays typed.

There are two loops over integer ranges (`Loop/Range/Idx.lean`). Form 1, `for_all (i : Idx64 lo hi) in a...b`, has a
static proof `hfits` that the range fits the width. Form 2, `for_all (i : Idx lo hi) in a...b`, does one run-time check.

Run-time advice:
* write reverse access as `x[n.toInt64 - 1 - i]` or `x[i.rev]`, not `x[i.rev64]`: each `rev64` call computes
  `lo + hi - 1` in `Int` and is about 2.6× slower;
* a read of an `Idx`-indexed tensor computes its offset in `Int`;
* element access by integer index is for code that is index arithmetic by nature (stencils, assembly); whole-array
  work stays in the kernels.

Files to read: `Index/Idx.lean`, `Index/Idx/Machine.lean`, `Index/Idx/InstancesLemmas.lean`,
`Index/UntypedIndex.lean`, `Tactic/IdxBounds.lean`, `Loop/Range/Idx.lean`, and the tests
`Tests/Index/Idx.lean`, `Tests/Index/RawIndex.lean`, `Tests/Loop/IdxForAll.lean`, `Tests/IR/IdxIR.lean`.

## Sparse formats

`NumLean/Sparse/` has the sparse vectors, tensors and matrices. Each format has a dense meaning (`toDense`) and its operations are
checked against it (the `getElem_…` theorems).

* **The files** (each has its lemma file `XLemmas.lean`, with the theorems in `T.Lemmas`). `SparseVector.lean` and
  `SparseVector/Pattern.lean`: `SparseVector X I` and its positions `SparseVector.Pattern n` (strictly increasing, bounded).
  `CooTensor.lean`: a list of entries, duplicates allowed, that `compress` sums and sorts. `Compressed.lean`: the compressed layout
  of `Tensor/Compressed.lean` (`CompressedPattern`, `CompressedLayout`) read as sparse vectors. `SparseMatrix.lean`:
  one type `SparseMatrix o X I J`, that layout read by rows (`CsrMatrix`) or by columns (`CscMatrix`), with the three arrays of SuiteSparse (the pointers are a `Tensor.Offsets`, the indices a `Tensor.LookupMap`). `Operations.lean`, in sections: `transpose`, `toCsc`,
  `toCsr`; `diagonal`; `submatrix`; `IsSymmetric`, `symmetryDefect`. `LinAlg.lean`, in sections: the products `A *ᵥ x`, `x *ᵥ A`,
  `A *ᵥ B`, and those of a block matrix `CsrMatrix R^⟦m, n⟧ I J`; each product is written once, one call of a segmented operation per orientation of `Tensor.Ragged` on `A.layout.toRagged` (`segmentGatherDot`, `scatterAddScaled` in `Tensor/Indirect.lean`, kernels in `Tensor/Internal/Ragged/`; the block forms in `SmallTensor/Ragged.lean`). `Bridge/` (tier 2): a sparse matrix as a Mathlib matrix.
* **The index arrays.** `IndexArray n` (`Storage/IndexArray.lean`) is the only index storage of the host: the table of a `LookupMap`
  (with its bound), of an `Offsets` (the offsets of `Ragged` and `Bucketed`, the pointers of a compressed pattern), the keys of
  `bucket?` and `radixSort?`, and the indices of the sparse formats. Its entries are in 32-bit words, 64-bit words or `Nat`s, chosen
  from the bound, and the width stays hidden: a kernel is written once over `IndexInteger` (`Storage/IndexInteger.lean`) and an
  operation splits on the storage once, at its top level (`Storage/Internal/IndexArray/WithStorage.lean`). Foreign code wraps or reads
  the words with `IndexArray.ofBuffer`, `toBuffer` and `toBuffer64Wrapping`.
  These are binding design decisions:
  1. **The width stays hidden.** `IndexArray n` is the quotient over the 32-bit, 64-bit and `Nat` storages; no type
     gets a width parameter and the logic never sees a width. A fast implementation splits on the storage once, at
     the top level of the operation, runs a kernel written once over `IndexInteger`, and proves that the result does
     not depend on the representative: the template of `WithStorage.lean` (`withStorage`, a cold named formula, a
     `@[specialize]` kernel, its `_eq`, one call per branch). No kernel reads entries through `x[i]` in its loop.
  2. **`IndexArray` is the only index storage of the host.** `LookupMap m n` is an `IndexArray m` with a bound;
     the tables of `Ragged` and `Bucketed` and the arrays of the sparse patterns are `IndexArray`s; there is one
     `OffsetsValid`. (A per-element accessor pays one branch on the storage; a hot loop is written as a kernel.)
  3. **The right long-term form wins over churn.** No type, signature, name or statement is kept as it is to spare
     other code, here or downstream: where a better form exists (a size in the type instead of a field, a hypothesis
     that is no longer needed, one type instead of two, a clearer name), it is taken.
* **Element access.** `A[i, j]` and `v[i]` are a binary search, compiled through `getImpl` (`@[csimp]`): machine-word indices, one
  match per index array, a bisection on `USize` positions, no allocation, and the matrix only read, so a `for_all` loop over `A[i, j]`
  counts no references to it (`Tests/IR/SparseAccessIR.lean`; `Tensor/Internal/Compressed/Get.lean`). The sizes are tested by
  `fitsWord`, as the reads of a `Tensor` do. An element loop pays a search per entry: whole-matrix work stays in the kernels.
* **Shared machinery in other topics.** `Tensor.radixSort?` (`Tensor/RadixSort.lean`), the lookup maps `LookupMap m n` on an
  `IndexArray` and their composition `LookupMap.comp` (`Tensor/Lookup.lean`), `Tensor.countOffsets` and `Tensor.bucket?` (one counting kernel, `Tensor/Internal/Bucket/`), the segments of an
  `Offsets` (`Offsets.segment`, `Offsets.segmentOf`, `Offsets.positions`, the search in one segment, the segmented
  selection: `Tensor/Internal/Offsets/`), the runs of equal keys (`Tensor/Internal/Runs/`) and the gather through a
  `LookupMap`, `Tensor.gather` (`Tensor/Indirect.lean`; its dispatch `Tensor.Internal.gatherBlocks`, `Tensor/Internal/Gather/`), the scatters `ArrayType.scatterBlocks` and `scatterAddBlocks` (`Storage/Scatter.lean`), and the
  segment walk `Tensor.Offsets.Internal.segmentWalk` (`Tensor/Internal/Offsets/Walk.lean`).
* **The kernel rule.** The definition is the formula (the entry-wise or fold definition, which is what a reader checks). The kernel is
  attached by `@[csimp]` to its run-time body `…Impl`, proved equal; there is no `implemented_by`, and the IR tests (`Tests/IR/`) check
  that the compiled code is the kernel. The only trusted code is `IndexArray.unsafeStorage`; `python3 -I scripts/check_trusted.py`
  checks the generated list of the trusted sites, `scripts/trusted_sites.txt`.
* **The internal family.** An `Internal/` folder has `Kernels.lean` (the loops), `KernelsSpec.lean` (what they compute),
  `Dispatch.lean` (the dispatch on the storage, with the equation `…_eq` that tier 1 restates) and `Formula.lean` (the logical
  definition, if it is not in tier 1). A folder with several families prefixes each file with its family (`RowsKernels`,
  `ScatterDispatch`, `MergeFormula`); the other files are named by their subject (`Segment`, `FoldLaws`, `WithStorage`).
  `Storage/Internal/IndexArray/WithStorage.lean` has the template of an operation.
* **Tests and benchmarks.** The tests are in `Tests/Sparse/` (run-time), `Tests/IR/` (generated code), `Tests/Storage/` and
  `Tests/Tensor/`, registered in `Tests.lean` and run by `lake test`. The benchmarks `sparseBenchmark` and `sparseIndexBench` run
  through `scripts/bench_sparse.sh <spmv|bsrmv|select|access>` against the C baselines of `Benchmarks/CBaseline/sparse/`.

## Kernels and backends

**What runs.** A tensor operation is a method of a class of `Interface/` (`TensorRingOps`,
`TensorScatterAddOps`, `TensorType`), resolved at the storage and the scalar of the tensor. The generic structures
(`Interface/Host/`) are NumLean's loops, written once for every `ArrayType`; at `ℝ`, `ℂ` and `Array` storage they
are what runs. The generic `TensorRingOps` is a definition (`instTensorRingOpsOfArrayType`), declared an instance
per scalar (`ℝ`, `ℂ`, the complex floats), so a storage and a scalar have one instance of it. At the float scalars on `Buffer` storage the code that runs is **the host backend of the kernel
language** (`Kernel/Host/`): the operations written as kernels (`Kernel/Ops/`, with their proofs), launched by `KernelOps`. Their kernels are compiled to C
with the library at `Float32` and `Float64` (`Kernel/Host/Precompiled/`); a user's kernel is compiled when it is first launched or, with
`@[jit_precompile]`, with its module (`docs/design/host-jit.md`). A launch is
logically the reference semantics of the kernel; the one trusted statement is `Host.Jit.launchWith`.

**The size-aware dispatch.** A launch has a fixed cost, so the float instances choose per call between NumLean's
loops and the compiled kernels, by the size of the call and the class of its layouts:

* `TensorRingOps (Buffer Float64) Float64` and `… Float32` **are** the dispatches `Host.tensorRingOpsAuto64`,
  `…32` (`Kernel/Host/Auto.lean`). The compiled kernels fuse (`fma`) and sum in the order of their chunks, so the
  two branches differ in the last bits: **on the real floats only the rounding laws are promised**
  (`LawfulRoundingTensorRingOps`), and both branches satisfy them. They are the only instances at the real floats: a
  module below `Kernel/Host/Auto.lean` has none, and instance search for the class at a float fails there
  (`Tests/Scalar/FloatTensorRingOpsDiamonds.lean`).
* The other float instances (the complex `TensorRingOps`, `TensorScatterAddOps`, `TensorType`, the real action on
  `Complex64` tensors) are the generic instances under names (`Interface/Host/Float.lean`), and their code is
  replaced by `@[csimp]` with dispatches **proved equal** to them (`Kernel/Host/CsimpSwaps.lean`): the complex kernels
  compute the specification exactly, so there the choice changes no bit.

**The maps and their reductions** (`Tensor.map`, `zipWith`, `mapSum`, `mapMax`, `Kernel/Map.lean`) are no methods of a class.
`compile_map` translates the function to a per-element kernel, at real and complex scalars and for small tensors as entries, and a
call is a Lean loop below `KernelOps.loopBelow` entries and one launch of the kernel from there on. The two are proved equal, and
the reductions keep the order of their left fold.

**Tuning.** The thresholds of the dispatch are a tuning table (`Kernel/TuningFiles.lean`, `Kernel/Host/Tuning.lean`),
**fixed when NumLean is built**, like a compiler flag: `Host.Tuning.current` (`Kernel/Host/Tuning/Built.lean`) is a
literal constant that an elaborator makes from the built file `.lake/numlean-tuning/host.txt`, which the
`lakefile.lean` (target `numleanTuningHost`) writes from the setting: the environment variable
`NUMLEAN_TUNING_HOST`, else `NUMLEAN_TUNING`, at `lake build`: unset or `default` (the measured default tables),
`native` (the file of this CPU in the cache of the user, written by `lake exe numleanTune`), or a path. The content
of the built file is the trace of the library of the table (`NumLeanTuningBuilt`), so a new setting rebuilds the
table and every module that imports it, and two modules of two settings are never imported together
(`Tests/Kernel/Host/tuning-build.sh`); a table read when a program starts allowed a proof of `False` by
`native_decide` from two modules built under two settings (NumLeanNativeFalse, `tuning/two-settings/f64`). One
build computes the same bits in every run; two builds may differ in the last bits, within the bounds. A file cannot
make a result wrong: the dispatch is lawful for every table.

**Threads.** A launch on the host runs its groups on NumLean's pool of threads (`c/numlean_par.c`, `Kernel/Host/Par.lean`): every group exactly once,
on one thread, the groups of an independent launch (`Kernel.Independent`) in any order, so **the bits do not depend
on the threads** (the assumption of `Host.Jit.launchWith`). How many threads a launch may use is a schedule of the tuning
table (`Host.Tuning.Sched`: a floor of operations and a team relative to the machine, two end points, compute-bound and
memory-bound; for the memory-bound kernels the floor is the work per thread, so the team grows with the work), compared with the
operations of the launch that the entry computes (`Kernel.work`), capped when the program runs by `NUMLEAN_THREADS` (unset: the performance cores; `1`: no thread),
the allowed CPUs and the threads that are free. `NUMLEAN_THREADS` is inert: it changes the speed, never a result.

**Fall-backs to the semantics.** A launch that has no compiled code for its numbers could run the reference
semantics of the kernel language (`Kernel.evalTensor`, the interpreter): the same value, orders of magnitude
slower. **Such a launch stops the program above `semanticsSmall` (`2 ^ 16`) work items** (a smaller one runs the interpreter, counted in `interpretedLaunches`, a line under `NUMLEAN_JIT=warn`, a stop under `NUMLEAN_STRICT_COMPILED=1`: `docs/design/kernels.md`, "No silent fall-backs") (`runSemantics`, `Kernel/Run/Semantics.lean`), with a message on
standard error that names the launch (the kernel by its declaration or its text, a kernel on a
device) and the reason: the grid has more axes than the code serves; a buffer of integers is not stored as the code
reads it; the integers of the launch are not below `2 ^ 63` or the kernel has no integer bound; no compiled code at
that scalar (no C compiler, `NUMLEAN_JIT=off`); a codegen issue by name (`Kernel.codegenIssues`: a user primitive,
…); on a device also a work-group larger than the device allows. **The opt-in**: `NUMLEAN_ALLOW_SEMANTICS=1` (read at every
fall-back, at run time) runs the semantics instead, with a line on standard error: sound and slow. The logic does
not change: `runSemantics` is `f ()` for the logic, and its code returns `f ()` or ends the process; an evaluation
that does not return proves nothing, so the variable cannot make two modules see two values. The default
`KernelOps` instance (no backend at a scalar: the interpreter is the backend) runs small launches (counted as above) and stops
from `semanticsSmall` (`2 ^ 16`) work items. Not gated: the size dispatch of the host (`Host/Dispatch.lean`), which
runs NumLean's generic loops (compiled Lean, fast) below a tuned size. Under the elaborator (`#eval`, `#guard`,
`native_decide`) a fall-back ends the `lean` process with the message: give the opt-in to `lake build` (or to the
editor) to evaluate such a term. On the host, a kernel with a codegen issue or without an integer bound is also an
error of `kernel_precompile`. Tests: `Tests/Kernel/Host/SemanticsStop.lean` (every
reason in a child process, with and without the opt-in); the test groups that run the semantics on purpose run in
a child with the opt-in (`semanticsGroups` in `Tests.lean`).

**Primitives with preconditions; proof-carrying launches.** A primitive may have a precondition (`Prim.pre?`,
`Kernel/IR/Basic.lean`): its meaning stays total, and its range rule and the text of its library operation are
sound under the precondition. The one in the library is **`floorIn lo hi x`** (`Kernel/Lib/Floor.lean`, the sugar
`floorIn[lo, hi](x)` in `kernel%`): the floor `⌊x⌋` of a real whose floor the caller proves to be in `[lo, hi)`,
compiled to one truncating conversion `(int)x` (`lo ≥ 0`) or a conversion and a correction (`lo < 0`), no clamp; its
result has the literal range `[lo, hi − 1]`, so a load `tile[base + floorIn[0, B](ξ) …]` runs without bounds tests.
**The launch obligation** of a kernel that calls one is `Kernel.CallsPre` (`Kernel/Machine/CallsPre.lean`: every
call of every work item satisfies its precondition, both sides of a `select` counted; a call that holds only on some
inputs goes under a statement `if`). The launches without a proof (`KernelOps.launch`, `launchNew`) run the semantics
for such a kernel, with the reason; **the launches with a proof** are
`KernelOps.launchPre` and `launchNewPre`, with `hp : k.CallsPre …` (`Kernel.Lemmas.callsPre_of_hasPre` for a kernel without
preconditions). Where the proofs come from: for an argument computed in the kernel the author proves a short lemma from
`ElemKernel.Lemmas.callsPre_toKernel`, unfolding staged loops by `Stmt.Lemmas.callsPre_seqOf` and the rest by
`callsPre_of_prePrims` (the G2P example `g2pA_callsPre`, `Benchmarks/Kernel/Host/CellIndexBenchmark.lean`, 14
lines); a fact about the inputs can also be decided once at run time (`Machine/InBoundsDecidable.lean` for the
in-bounds propositions). Decisions: `docs/design/kernels.md`, "Primitives with preconditions".

**`#eval`.** The library is built with `precompileLibrary := true`: Lake compiles it into a shared library and
loads it for every module that imports it, so `#eval` and `#guard` run the same compiled kernels, with the same
decisions, as a program (`Tests/Kernel/Host/EvalCompiled.lean`).

**No hand-written C.** Every run-time body is Lean or C that NumLean prints from a kernel. The C is
compiled with `-mfma -ffp-contract=off`; the rounding bounds cover the `fma`s that a kernel writes, and nothing
else may be fused (`docs/README.md`: downstream packages set the same flags).

**Devices.** A backend implements the class `KernelOps R` (the launches of a kernel, `Kernel/Run/Launch.lean`),
whose laws say that a launch is the reference semantics. NumLeanOpenCL does so on OpenCL devices with the OpenCL
printer `Kernel.toOpenCL`, and takes NumLean's structures over it: `tensorRingOpsByLanes` (`Kernel/Ring/`) and
`Cx.tensorRingOpsLanes` (`Kernel/Complex/`), with their rounding theorems. Element-wise kernels written as lambdas
are `Tensor.ofFnK` (`compile_ofFn`, `Kernel/OfFn/`), launched through `KernelOps` at any scalar; at
the float scalars the code is the JIT's, or compiled with the module by `@[jit_precompile]`.

**Trusted code.** The overview of the trusted run-time code and of the tests that pin it is `docs/TRUSTED.md`;
the assumption of a trusted declaration is in its docstring. `python3 -I scripts/check_trusted.py` checks the
generated list of the trusted sites, `scripts/trusted_sites.txt`, and that each trusted declaration has a docstring. The current state and the open items of the kernel language are in
`docs/design/kernels.md`.

## Layout

NumLean is organised by topic. A folder `NumLean/<Topic>/` holds everything the library offers on that
topic, in three tiers, and `NumLean/<Topic>.lean` imports all of it. The file map is `docs/STRUCTURE.md`, generated
by `scripts/lint-layout.sh --structure`.

### The three tiers

* **Tier 1, to read: `X.lean`, and `X/Y.lean`.** The classes, types, definitions and notation of one topic, with the
  statements that say what they mean or guarantee. There is no hard size limit; a file past about
  1000 lines deserves a look and one past 2000 most likely wants splitting. Reading tier 1 is
  enough to know what a topic offers; each file starts with what it offers and where its lemmas are.
  A type whose API spans several files has a folder named after it next to its core file, as in
  Mathlib: `Index/HTuple.lean` is the type, `Index/HTuple/Algebra.lean` builds on it.
* **Tier 2, to search: `XLemmas.lean`** next to `X.lean` (a folder `XLemmas/` when it grows too
  large, usually past about 2000 lines). Public lemmas used by name or by `simp`, and routine instances. Another tier-2 form is the
  folder `Bridge/` (connections to Mathlib's structures).
* **Tier 3, not to read: `Internal/`.** Proofs, loop bodies and their invariants, unsafe and native
  run-time code, proof toolkits, per-type tables. It can be imported and reused, but nothing there is
  needed to understand the API.

`scripts/lint-layout.sh` prints the tier of each file by these rules, the files over the size limits, and
the lines per topic.

### What goes where

* A tier-1 theorem with a long proof keeps its statement and docstring in tier 1 and reads
  `:= Internal.<name> …`; the proof is a theorem of the same name in `Internal/`.
* The logical definition of an operation is in tier 1; its run-time body (`@[implemented_by]`, `@[extern]`,
  unsafe code) is in `Internal/`. Generated code is checked by the IR tests and `scripts/codegen_check.py`.
* Tier 1 lists, in one line each, the instances a reader should know about (a scalar satisfies a contract,
  `Tensor` is a module); the constructions are in tiers 2 and 3.
* Theorems about a type are in the namespace `<Type>.Lemmas`, with nested types below it
  (`Tensor.Lemmas.getElem_ofFn`, `Tensor.Lemmas.View.getElem_extract`), so that `x.` completion offers the
  functions to call, not the theorems; `open NumLean.Tensor.Lemmas` gives back the short names. A tier-1
  file keeps only the theorems its own definitions need (bounds, `@[csimp]`, `@[grind]` side conditions),
  also in `Lemmas`. `Tensor/` is the model: its tier-1 files `Basic`, `Operations`, `Indirect`, `LinAlg`, `View`,
  `Lookup`, `NDArray` hold the functions, each `…Lemmas.lean` next to them the theorems.
  The full rules and a rubric to check a folder against are in `docs/skills/code-structure/SKILL.md`.
* Imports follow the folders, not the tiers: any file may import an `Internal/` file.
* `scripts/fix-imports.sh` generates the umbrella `Topic.lean` of each topic, which imports every module
  of the folder, and `NumLean.lean`, which imports the topics. Import `NumLean` or a topic umbrella.

### The folders

* `Algebra/`: the operation classes of groups, rings, fields, modules, norms and matrix products, and their
  bridges to Mathlib.
* `Scalar/`: the scalar classes (`ROps`, `RCOps`, `ToReal`, the model bundles) and the scalar types:
  `Float64`, `Float32`, `Complex64`, `Complex32`, `ℝ`, `ℂ`, the integers, `DoubleDouble`, `AdaptiveFloat`.
* `Rounding/`: all rounding material, the laws of floating-point evaluation and the error bounds, so that
  the rest of the library reads as exact arithmetic. The IEEE layer is in `Rounding/Internal/IEEE/`.
* `Index/`: index types, hierarchical tuples (`HTuple`), shapes, layouts, ranges and orders, and the integer
  indices `Idx`, `Idx64`, `Idx32`.
* `Loop/`: the `Fold` class, range folds, the `for_all` loop notation and loops over integer index ranges.
* `Storage/`: packed arrays of scalars: `ByteRepr`, `HasFlatRepr`, `Buffer`, `SetElem`, `CopyInto`, and the index
  arrays `IndexArray` and `IndexInteger`, and the scatter of blocks (`Scatter.lean`).
* `Interface/`: the contract between `Tensor` and an implementation of storage and compute: `ArrayType`,
  `TensorType`, `TensorAlgebra`, `TensorScatter`. `Spec/` has the `Vector` reference
  definitions that the laws are stated against; `Host.lean` lists the host CPU instances, which are in
  `Host/Internal/`, and `Host/Float.lean` the named instances of the float scalars. A class belongs here only if
  the author of an implementation has to provide or read it.
* `Kernel/`: the kernel language (namespace `KernelLang`): kernels as typed trees with a meaning in every model,
  their integer analysis, the C and OpenCL code generator, the operations of the tensor classes written as
  kernels with their proofs, `Tensor.ofFnK` with `compile_ofFn`, the tuning tables, and the host backend that
  compiles kernels to C (see `# Kernels and backends`). It is above `Tensor/` in the import order.
* `Tensor/`: `Tensor`, its notation, views, reshapes, gathers, scatters, maps and reductions, linear
  interpolation, `logsumexp` and `softmax`, the compressed layout of CSR and CSC (`Compressed.lean`) and the
  radix sort of `IndexArray` keys (`RadixSort.lean`, with `RadixSortLemmas.lean`), and under `Algebra/` its module and normed structures.
* `SmallTensor/`: tensors of static shape that live in registers, with determinant, permanent and cross
  product.
* `Sparse/`: sparse vectors, COO tensors and the one sparse matrix type `SparseMatrix o X I J`, read by rows (`CsrMatrix`) or by columns (`CscMatrix`), with `Operations` (conversions, diagonal,
  submatrices, symmetry) and `LinAlg` (products, block products), each file with a lemma file, and the Mathlib bridge in
  `Bridge/` (see `# Sparse formats`).
* Not tiered: `Mathlib/` (results that Mathlib does not have, in Mathlib's folder structure and with no
  NumLean type), `Meta/` (metaprogramming helpers) and `Tactic/` (tactics).
