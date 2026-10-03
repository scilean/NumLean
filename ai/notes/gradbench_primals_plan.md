# GradBench primal programs as NumLean examples

Workflow-allowed-paths: Tests/GradBench/, Tests.lean

## Goal

Write the primal (non-differentiated) program of every [GradBench](https://github.com/gradbench/gradbench)
eval in NumLean, the way a NumLean user would want to write it, to **surface missing or awkward
API**. The examples are probes, not products: it is expected that some of them cannot be finished
with today's NumLean. Every place where the natural code cannot be written is recorded in the gap
log below, precisely enough to design the missing API from it. Improving NumLean is a later plan
built on that log; this plan does not change the library.

Later (not in this plan): the same programs become the GradBench tool for NumLean (protocol
wrapper, timings, a gradbench fork) and the benchmark and test suite of NumLeanAD.

## Sources

A checkout of GradBench is at `~/projects/gradbench` (read-only reference):

- `evals/<eval>/README.md`: the specification, input and output of each eval.
- `cpp/gradbench/evals/<eval>.hpp`: plain C++ reference implementations of the primal functions;
  the closest thing to a specification in code.
- `tools/manual/<eval>.cpp`, `python/gradbench/gradbench/tools/*/`: other implementations.
- `tools/scilean/`: the old SciLean versions of hello, llsq, kmeans, gmm, lstm (for comparison).

The primal functions: `hello.square`, `lse.primal`, `llsq.primal`, `det.primal`, `ode.primal`,
`kmeans.cost`, `gmm.objective`, `lstm.objective`, `ba.objective`, `ht.objective`. `particle` and
`saddle` have no plain primal (every function variant uses derivatives); here they get
hand-written derivatives.

## Rules for every eval

1. **Where.** One module per eval, `Tests/GradBench/<Eval>.lean` (shared helpers in
   `Tests/GradBench/Common.lean`), each imported by `Tests.lean`. Nothing else changes: no file
   under `NumLean/`, no lakefile. If NumLean lacks something, that is a gap, not a library edit.
2. **Natural code first.** Write it as close to the mathematics and to the reference as NumLean
   allows, with NumLean's types (`Tensor`, `R^[n]`, `NDArray`, `Float`/`Float64`, …) and
   operations (maps, folds, GEMM/GEMV, broadcasting, slicing, gather/scatter), runtime-computable
   and reasonably fast (no conversion of whole payloads to `Array`, no per-element boxing).
   **Generic scalars are required**: each primal is written over a scalar type with NumLean's
   operation classes (`RealOps`/`FieldOps` style), and only instantiated at `Float`/`Float64` to run
   and test it, because NumLeanAD will differentiate these same programs (dual numbers, reverse
   mode). Whatever the classes lack for that (an operation such as `logGamma`, `max`,
   comparisons, conversions from literals or integers) is a gap: log it and keep the program
   generic, taking the missing operation as an explicit parameter if needed. The scalar is
   `{R : Type}`: **no universe polymorphism** (`Type u` is not needed for these examples and gets in
   the way of `Nat`-indexed loops); prefer `for_all_fast`/native ranges over lifting machinery.
   The examples' own declarations are not a public API: a later step may change their signatures
   when the plan or a review comment calls for it.
3. **Every friction is a gap.** Whenever the natural code cannot be written, or only awkwardly,
   or only slowly, add an entry to the gap log (next section) *and* keep going:
   - a missing primitive becomes a local helper in the example, marked `-- GAP(G<n>)`, or an
     explicit parameter of the program (e.g. `(logGamma : Float → Float)`) when it cannot be
     written reasonably here;
   - if the eval cannot be finished at all, implement it as far as possible (the parts that can
     be written, built and tested), and record in the gap log exactly where and why it stops.
     **A documented stop is a successful outcome of the step**, not a blocker.
4. **Correctness.** Each finished primal is checked on at least one small input against an
   independent reference value (from the C++ reference, from Python/NumPy, or computed by hand),
   with a tolerance, in the style of the existing `Tests/` modules; the test states where its
   reference value comes from. A stopped eval tests the parts it has.
5. No `sorry`, `admit`, `axiom`, `native_decide`. Proofs are not the point of this plan; do not
   write any unless trivial.

## Gap log

### Ranked summary

Ranking rule: compare current breadth first (the number of distinct evals with a live workaround),
then severity/workaround cost (blocked functionality, dense or repeated work, then ergonomic
workarounds). Theme counts below are unions of eval names, so an eval hit by multiple gaps is
counted once per theme. Per-gap counts likewise count distinct evals, not helper occurrences.
Historical evidence and resolved cases are excluded. G13–G14 are NumLeanAD work, not missing
NumLean primal APIs.

1. **Reductions — 4 evals in the union (`lse`, `kmeans`, `gmm`, `lstm`).** G2 (4 evals; workaround:
   packed extremum scans) wants packed `Tensor.View.max`/`min` and tensor conveniences. G3 (4 evals;
   workaround: fused local loops) wants unary `sumMap` and binary `sumMap2` reductions, with axis
   variants where needed. The breadth ties construction; fused map-reduction ranks ahead on
   repeated per-element work, then extrema scans. Existing sum and dot APIs remain usable.
2. **Construction — 4 evals in the union (`ba`, `ht`, `saddle`, `particle`).** G10 (4 evals;
   workaround: direct packed writes, with `Tensor.ofFn` already avoiding boxing) proposes ergonomic
   fixed-size constructors such as `Tensor.of2` and common-shape siblings. The boxed Float path of
   flat `⊞[...]` literals is a separate performance observation. G1 is not part of this active
   count: its `FloatArray` helper in `Common.lean` is unused and `hello` is scalar.
3. **Small or structured linear algebra — 3 evals in the union (`gmm`, `ba`, `ht`).** G5 (1 eval,
   `gmm`; dense storage and traversal) proposes packed `LowerTriangularFactor.ofLogDiag` and
   `matVecMul`. G9 (1 eval, `ba`; direct packed local helper) proposes `Tensor.cross` for length
   three. G11 (1 eval, `ht`; local validated wrapper) proposes packed `Tensor.ParentMap` with a
   parent-before-child invariant. G12 (1 eval, `ht`; dense `b × v` traversal/storage where sparse
   CSR is wanted) proposes fused sparse weighted application over packed CSR data. G11 and G12
   share `ht`, so this theme's union is 3, not 4.
4. **NumLeanAD — 2 evals in the union (`saddle`, `particle`).** G13 (1 eval, `saddle`; handwritten
   optimizer callbacks, with general optimizer differentiation still a design question) calls for
   executable gradients usable by optimizer callbacks. G14 (1 eval, `particle`; handwritten higher
   derivatives and runtime sensitivity propagation) calls for packed gradient/JVP support, runtime
   loop sensitivity, and terminal interpolation differentiation under a stable crossing schedule.
   The shared executable derivative operator requirement is stated once below; these remain
   distinct follow-up scopes. Their union is two evals. This ties the scalar theme on breadth;
   NumLeanAD ranks first because its workaround replaces automatic differentiation with handwritten
   derivative propagation, while the scalar gaps each have bounded explicit-operation workarounds.
5. **Scalar functions and constants — 2 evals in the union (`gmm`, `lstm`).** G6 (1 eval, `gmm`;
   restricted positive half-integer recurrence) proposes operation-only `LogGammaOps.logGamma`.
   G7 (1 eval, `gmm`; explicit approximation threaded through calls) proposes
   `MathConstantsOps.pi`. G8 (1 eval, `lstm`; explicit specialized parameter) proposes generic
   `tanh` in `ROps` or a dedicated operation class. These are separate scalar requirements; G6/G7
   share an eval, hence the union is 2. This theme ranks after NumLeanAD in the breadth tie because
   each scalar workaround is bounded to an explicit operation or restricted recurrence.
6. **Notation — 1 eval (`lstm`).** G4 (1 eval; generic compound-index elaboration workaround via
   `Tensor.get`/`set`) wants a narrow fast path for dependent compound finite indices. The `det`
   and `ode` observations are resolved historical cases, not active evals.

Entries are added by the phases, in this format (ids `G1`, `G2`, … in order of discovery; one
entry per distinct missing thing; later evals that hit an existing gap add themselves to its
`Seen in`):

```
### G<n>: <short title>
- Seen in: <evals>
- Kind: missing API | awkward API | missing instance/coercion | performance | missing math
  function | elaboration/notation problem
- Severity: blocks the eval | needs a workaround | cosmetic
- Wanted: <the code one would like to write>
- Exists: <what NumLean has instead, with names and files>
- Workaround: <what the example does now, with its location>
- Suggested API: <a concrete proposal: names, signatures, classes>
```

### G1: Packed runtime float-vector constructor
- Phase-1 discovery: `hello`, `lse`, `llsq`; current affected evals: none
- Kind: missing API
- Severity: needs a workaround
- Wanted: `Tensor.ofFloatArray (xs : FloatArray) (h : xs.size = n) : Float^[n]` (or an equivalently discoverable `Float64Vector` constructor used by `Tensor`).
- Exists: `NumLean.Float64Vector` exposes packed storage through its `data : FloatArray` and `size_data` fields in `NumLean/Data/Scalars/Float64/Float64Vector.lean`; `NumLean.Tensor.mk` accepts that representation, while `Tensor.ofVector` in `NumLean/Data/Tensor/Basic.lean` takes a boxed `Vector` and `Float64Vector.VectorType.fromVector` converts through `Vector.toArray` in `NumLean/Data/Scalars/Float64/VectorType.lean`.
- Workaround: `NumLean.Tests.GradBench.vectorFromFloatArray` in `Tests/GradBench/Common.lean` retains the concrete signature `(xs : FloatArray) (h : xs.size = n) : Float^[n]` and constructs the `Float64Vector` and enclosing `Tensor` directly from packed data. A repository search finds no callers of this helper; `Hello.square` is scalar and does not construct a vector. `⊞[...]` remains convenient for fixed fixtures, while computed scalar coordinates and boxed literal behavior are a separate construction question in G10.
- Suggested API: add `Tensor.ofFloatArray` (or `Float64Vector.ofFloatArray` plus a corresponding tensor constructor) with the packed `FloatArray` input and size proof above, preserving the payload without an intermediate `Array`/`Vector`.

### G2: Packed tensor max and minimum reductions
- Seen in: `lse`, `kmeans`, `gmm`, `lstm`
- Kind: missing API
- Severity: needs a workaround
- Wanted: packed max and minimum reductions such as `xs.toView.max` and `xs.toView.min` (or `Tensor.max xs` / `Tensor.min xs`), returning the extremal scalar entry.
- Exists: `Tensor.toView` and `Tensor.View.sum` in `NumLean/Data/Tensor/View.lean` expose packed sum reduction backed by `TensorRingOps.tensorSum`; `Tensor.dot`/view dot products use `TensorRingOps.tensorDot`. These existing sum and dot operations do not provide max or minimum reductions. `Float64Vector` exposes packed element indexing through `Float64Vector.data` and `GetElem` in `NumLean/Data/Scalars/Float64/Float64Vector.lean`.
- Workaround: `Lse.maxValue` in `Tests/GradBench/Lse.lean` uses a local left-to-right `for_all_fast` packed-index scan, initializing from `xs[0]` under an explicit nonempty proof. `KMeans.cost` in `Tests/GradBench/KMeans.lean` initializes the nearest distance from centroid zero (using `hk : 0 < k`) and scans remaining centroids with `ROps` comparisons; `KMeans.squaredDistance` is the per-candidate distance computation. `Gmm.logLikelihood` in `Tests/GradBench/Gmm.lean` reuses `Lse.primal` for both each observation's component scores and the mixture log-weight normalizer, with `hk : 0 < k`. `Lstm.logSumExpPlusTwo` in `Tests/GradBench/Lstm.lean` reuses `Lse.maxValue` and includes zero in the stability shift for the additive constant. These are actual workarounds for the missing extremum reductions. The `qRow.sum` in `Gmm.prepareFactors`, `sumQs.toView.sum` in `Gmm.logWishartPrior`, and `Tensor.dot` calls for Frobenius and transformed-vector norms remain available sum/dot APIs.
- Suggested API: add `Tensor.View.max` and `Tensor.View.min` with packed implementations and nonempty-input APIs (and corresponding `Tensor.max` / `Tensor.min` conveniences).

### G3: Fused packed map-reduction
- Seen in: `lse`, `kmeans`, `gmm`, `lstm`
- Kind: missing API
- Severity: needs a workaround
- Wanted: `xs.toView.sumMap (fun x => Float.exp (x - a))` and analogous mapped reductions over tensor axes, without materializing an intermediate tensor.
- Exists: `Tensor.View.sum` and `TensorRingOps.tensorSum` reduce existing packed entries in `NumLean/Data/Tensor/View.lean` and `NumLean/Interfaces/TensorAlgebra.lean`; `Tensor.dot`/`TensorRingOps.tensorDot` provide packed dot products. Neither applies a scalar map during reduction. Keep the existing reductions as available APIs.
- Workaround: `Lse.sumExpSub` in `Tests/GradBench/Lse.lean` performs `exp (x - a)` and accumulation in one left-to-right `for_all_fast` packed-storage loop. `KMeans.squaredDistance` in `Tests/GradBench/KMeans.lean` calculates `(points[i,t] - centroids[j,t])²` and accumulates it in one local scan, so the proposed fusion must accept two aligned inputs (or a binary map), not only map one tensor. `Gmm.logLikelihood` reuses the fused LSE scan through both calls to `Lse.primal`; the transformed-vector squared norm uses existing packed `Tensor.dot`, without a squared-entry tensor. `Lstm.logSumExpPlusTwo` reuses `Lse.sumExpSub` and adds the shifted `2 * exp (-a)` term in the stable formula.
- Suggested API: add unary `Tensor.View.sumMap`/`Tensor.sumMap` and a binary mapped reduction (for example `sumMap2 xs ys (fun x y => ...)`), including axis reductions where needed, with fused packed backends and `Float` specializations suitable for transcendental and polynomial functions.

### G4: Dependent packed tensor indexing elaboration
- Current affected eval: `lstm`; historical observations: `det`, `ode`.
- Kind: elaboration/notation problem
- Severity: needs a workaround for generic compound indices
- Wanted: concise direct indexed packed reads and writes such as `y_tmp[i] := yf[i] + ...` in dependent loops, including a generic layer `Fin l` and loop-coordinate `Fin b` in compound tensor indices.
- Exists: `Tensor.get` and `Tensor.set` in `NumLean/Data/Tensor/Basic.lean` provide packed scalar access and updates; simpler vector and matrix indexing notation works directly in the determinant and ODE examples.
- Workaround: the historical `Det` expressions `A[0, column]` and `minor[(row, col)] := ...`, and `Ode` expressions `x[i]`, `yf[i]`, `k1[i]`, and `y_tmp[i] := ...`, are direct-index cases that compile in the current examples and are not active impacts. Current `Lstm.lstmModel` uses `Tensor.get`/`Tensor.set` for compound indices containing `Fin l`, `Fin 2`, `Fin 4`, and `Fin b`. A focused temporary probe of `state[layer, (hiddenRow, coord)]` with the same generic shapes failed at the default 200000-heartbeat elaboration limit (`timeout at whnf`); this supports keeping the LSTM case active. The probe was removed after checking. ODE's `i - 1` read needs only a short local bound derived from range membership.
- Suggested API: investigate a narrow indexing elaboration fast path for generic compound finite indices; retain `Tensor.get`/`Tensor.set` as the packed accessors.

### G5: Compact lower-triangular precision factors
- Seen in: `gmm`
- Kind: missing API
- Severity: needs a workaround
- Wanted: construct a precision factor from `q : R^[d]` and column-packed strict-lower `l : R^[d * (d - 1) / 2]`, with diagonal `exp(q)`, and multiply it by a packed vector without allocating or traversing the zero upper triangle. `l` contains entries in column order: for each column `col`, rows `col + 1` through `d - 1`; it contains neither the diagonal nor upper triangle.
- Exists: `Tensor.matVecMul` and `*ᵥ` in `NumLean/Data/Tensor/Algebra/VMul.lean` provide dense packed matvec backed by `TensorRingOps.tensorGemv`. `Tensor.View.matVecMul` in `NumLean/Data/Tensor/View.lean` multiplies a matrix view directly. `Tensor.View.sum`, `Tensor.View.extract`, and `Tensor.InjectiveView.set` supply row reductions, packed slice copies, and writes into a bank. No compact triangular factor representation or triangular matvec operation was found; the existing dense matvec and view matvec remain usable alternatives.
- Workaround: checked `Gmm.unpackQ` fills a zero-initialized dense packed `R^[d,d]`, writes `exp q[col]` on the diagonal, then visits strict-lower entries by columns and assigns `l[cursor]!` at `(row,col)`. Its checked mutable cursor avoids a dependent triangular counting proof. `Gmm.prepareFactors` stores these factors in a dense `R^[k,d,d]` bank, computes `qRow.sum` with the existing row-view sum, and uses packed row `.extract` plus view `.set`; it needs no new row-sum API. `Gmm.logLikelihood` multiplies each matrix view by a centered vector through existing view matvec (`*ᵥ`). In `Gmm.logWishartPrior`, each `Qs[j, [:, :]]&` matrix slice is extracted to packed `Qj`, then its Frobenius contribution is `Qj.dot Qj`; the final `sumQs.toView.sum` also uses the existing sum. `Gmm.objective` prepares the dense factors and passes them to the likelihood and prior. Minor slice syntax friction remains (`hiLt`, right-associated `factors[i, [:, :]]&`, and `Q.toView.toView` for `.set`); direct scalar matrix indexing compiles normally, so this is not an indexing-performance gap.
- Suggested API: a packed `LowerTriangularFactor R d` holding `diag : R^[d]` and strict-lower `lower : R^[d * (d - 1) / 2]`, with `LowerTriangularFactor.ofLogDiag q l` and `LowerTriangularFactor.matVecMul factor x : R^[d]`; preserve the column-major packing above. Provide view-aware construction for batched parameter rows to avoid copying them. If backend operations use a `TriangularOps` class, keep its mathematical laws in a separate `LawfulTriangularOps` class. Checked status: this is a storage/traversal gap; row sums, slice operations, and view matvecs already exist.

### G6: General computable log-gamma
- Seen in: `gmm`
- Kind: missing math function
- Severity: needs a workaround
- Wanted: a scalar-generic computable `logGamma : R → R` for the real arguments in the GMM Wishart prior.
- Exists: `ROps` in `NumLean/Interfaces/Algebra/RCLike/Basic.lean` provides `log`, but no general computable log-gamma operation.
- Workaround: checked `Gmm.logGammaHalfNat` computes `log Γ(s/2)` only for positive natural `s`, using `log Γ(1) = 0`, `log Γ(1/2) = log(pi)/2`, and a finite recurrence over integer or half-integer cases. `Gmm.logMultiGammaWishart` calls it at `s = d + m + 1 - j` for `0 ≤ j < d`, and `Gmm.logWishartPrior` uses that multivariate term in its normalization; these arguments are positive under the objective's supported dimensions. This is a restricted-domain implementation, not a general real `logGamma`.
- Suggested API: add an operation-only `LogGammaOps R` class containing `logGamma : R → R`; keep mathematical laws in a separate `LawfulLogGammaOps` class. Checked status: `ROps` has `log` but no `logGamma`; the GMM recurrence covers exactly its positive half-integer inputs, as shown by `logGammaHalfNat` tests and the calls in the Wishart normalization.

### G7: Generic mathematical constants
- Seen in: `gmm`
- Kind: missing API
- Severity: needs a workaround
- Wanted: a generic scalar constant `pi : R` for the Wishart multivariate gamma formula and the half-integer log-gamma base.
- Exists: checked `ROps` in `NumLean/Interfaces/Algebra/RCLike/Basic.lean` provides arithmetic and scalar functions, but no generic π constant.
- Workaround: `Gmm.logGammaHalfNat`, `Gmm.logMultiGammaWishart`, `Gmm.logLikelihood`, `Gmm.logWishartPrior`, and `Gmm.objective` take `pi : R` explicitly along their call chain; the Float checks supply a Float approximation to π. This keeps the computation scalar-generic while exposing the missing constant parameter.
- Suggested API: add an operation-only `MathConstantsOps R` class with a `pi : R` field, with any properties or laws in a separate `LawfulMathConstantsOps` class. Checked status: explicit `pi` is currently threaded from `objective` through both likelihood and prior and through the half-integer recurrence; no generic constant is supplied by `ROps`.

### G8: Generic hyperbolic tangent
- Seen in: `lstm`.
- Kind: missing math function
- Severity: needs a workaround
- Wanted: a generic scalar operation `tanh : R → R` available to the LSTM primal.
- Exists: checked `ROps` in `NumLean/Interfaces/Algebra/RCLike/Basic.lean` provides `exp` but no hyperbolic tangent.
- Workaround: `Lstm.lstmModel`, `Lstm.lstmPredict`, and `Lstm.objective` in `Tests/GradBench/Lstm.lean` accept `(tanh : R → R)` explicitly and thread it through the change gate and new-cell output. Each function is marked `@[specialize tanh]`; generated Float C has direct `tanh(double)` calls in the gate loop, without per-coordinate Float boxing or generic application.
- Suggested API: add `tanh : R → R` to operation-only `ROps` (or a dedicated operation class), with any mathematical laws in a separate lawful class such as `LawfulTanhOps`. Checked status: the existing examples already remain generic through the explicit function parameter, and specialization preserves the Float runtime path; only a standard scalar operation is missing.

### G9: Packed three-dimensional cross product
- Seen in: `ba`
- Kind: missing API
- Severity: needs a workaround
- Wanted: `Tensor.cross {R : Type} {Rs : Nat → Type} [RingOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs] (a b : R^[3]) : R^[3]`, computing `(a₁b₂-a₂b₁, a₂b₀-a₀b₂, a₀b₁-a₁b₀)` directly in packed storage.
- Exists: checked packed vector algebra includes `Tensor.dot`, scalar/vector arithmetic, and related operations, but no three-dimensional cross product.
- Workaround: `Ba.cross3` in `Tests/GradBench/Ba.lean` writes the three coordinate results directly into a zero-initialized packed vector and allocates no boxed coordinate array. `Ba.rodriguesRotatePoint` uses it in both Rodrigues branches, retaining `point + cross3 rot point` in the zero branch for AD. Rotation uses existing `Tensor.dot` through `TensorRingOps`; `ROps` supplies the required `sqrt`, `sin`, `cos`, and Boolean equality. Thus the gap is the missing packed vector operation, not supporting scalar or vector primitives.
- Suggested API: add the `Tensor.cross` signature above, with a packed length-three implementation and no intermediate boxed coordinate array. Checked status: `Ba.cross3` already supplies this computation locally, while the general packed tensor API has no cross product. No separate law-bearing operation class is needed for this direct tensor function; if a dispatch class is introduced, put its laws in a distinct lawful class.

### G10: Packed construction from runtime scalar coordinates
- Seen in: `ba`, `ht`, `saddle`, `particle`
- Kind: awkward API (literal allocation is a separate performance case)
- Severity: needs a workaround
- Wanted: construct a small fixed-shape packed tensor from computed scalar entries without first creating a boxed `Array`/`Vector`, as in the two-coordinate perspective vector and principal point in `Ba.project`.
- Exists: `Tensor.ofFn` in `NumLean/Data/Tensor/Basic.lean` constructs a tensor by initializing packed storage and setting each index from a function. Its function notation `⊞ i => f i` in `NumLean/Data/Tensor/Notation.lean` elaborates to `Tensor.ofFn`; this is distinct from the flat tensor literal `⊞[...]`, whose Float-specialized path builds a boxed Lean array (`lean_mk_empty_array_with_capacity`, `lean_box_float`, `lean_array_push`) before converting to packed storage. Generated `Ba.project` code showed that literal allocation twice per observation. Thus computed values can be produced without a boxed coordinate array, while the function form can be more cumbersome than naming the few scalar coordinates.
- Workaround: `Ba.project` initializes both the perspective vector and principal point directly in packed storage. Ht uses direct packed writes throughout its matrix constructors, skinning, and residual path. `Saddle.primal` writes its four runtime output coordinates directly into packed storage. `Particle.chargeDisplacements` writes both runtime charge coordinates directly into packed vectors; `Particle.objective` writes initial position and velocity directly; and `Particle.primal` writes its singleton optimization start and gradient directly. The generated `.lake/build/ir/Tests/GradBench/Ht.c` uses packed `lean_float_array_fset` updates and has no whole-payload conversion to `Array`; its specialized Float objective uses direct `double` arithmetic and transcendental calls. Remaining Float boxing in angle-axis is one norm value for `ROps.instDecidableLT` at the global-rotation cutoff, not a per-coordinate cost.
- Suggested API: consider small fixed-shape packed constructors such as `Tensor.of2 (x y : R) : R^[2]` (and analogous common shapes) as ergonomic aliases over direct packed writes; the underlying no-box construction capability already exists through `Tensor.ofFn`/`⊞ i => ...`.

### G11: Validated packed parent hierarchies
- Seen in: `ht`
- Kind: missing API
- Severity: needs a workaround
- Wanted: a reusable packed parent map for a forest in parent-before-child order, with roots and a proof that every decoded nonroot parent precedes its child.
- Exists: checked `Tensor.LookupMap b (b + 1)` in `NumLean/Data/Tensor/Lookup.lean` validates packed table length and a uniform code bound. `decidableForallFin` supports stack-safe validation of an extra position-dependent condition, but there is no reusable parent-map type enforcing hierarchy order. Existing loops, `Tensor.View.matMul`, and `Tensor.InjectiveView.set` already provide packed transform accumulation and slice updates.
- Workaround: `Ht.ParentMap.mk?` in `Tests/GradBench/Ht.lean` wraps a `LookupMap` and adds `code[i] ≤ i`. Codes use `0` for a root and `p + 1` for parent `p`, so this additional invariant is exactly what makes every decoded nonroot parent satisfy `p < i`; `ParentMap.parent_lt` proves that bound. LookupMap's uniform bound `code < b + 1` alone allows self or forward references and is insufficient. `Ht.relativesToAbsolutes` traverses bones in order, copies a root transform or multiplies its already-processed parent view by the relative view with `Tensor.View.matMul`, then writes through view `.set` into packed storage.
- Suggested API: add `Tensor.ParentMap (b : Nat)` with packed codes, `ParentMap.mk? (b : Nat) (table : USizeArray) : Option (ParentMap b)`, and `ParentMap.parent (parents : ParentMap b) (i : Fin b) : Option (Fin i.val)`; `none` represents a root. Use code `0` for a root and `p + 1` for parent `p`; the dependent parent index exposes the sequential dependency. Checked status: current alternatives validate the packed table and perform matrix/view operations, but only the GradBench wrapper validates the hierarchy invariant.

### G12: Sparse packed bone-weight application
- Seen in: `ht`
- Kind: missing API
- Severity: needs a workaround
- Wanted: apply per-vertex sparse bone weights to transformed positions in `O(nnz)` using packed CSR offsets, packed weight values, and packed bone indices, without expanding weights to a dense `b × v` matrix.
- Exists: checked `Tensor.Ragged` in `NumLean/Data/Tensor/Ragged.lean` stores packed values and validated CSR offsets and exposes zero-copy segment views; `Tensor.LookupMap` validates packed non-affine indices. `Tensor.scatterAdd`/`Tensor.View.scatterAdd` accumulate through affine `Layout` maps, including repeated destinations. `Tensor.View.matMul` and related view matrix operations already produce each transformed position bank. These pieces do not fuse a ragged vertex segment, its non-affine bone indices, its weights, and the corresponding transformed vertex coordinates into sparse weighted application.
- Workaround: `Ht.linearBlendSkinning` in `Tests/GradBench/Ht.lean` takes dense packed weights `R^[b,v]`, computes one `4 × v` transformed-position matrix per bone through `Tensor.View.matMul`, then visits every `(bone, vertex)` pair and accumulates all three output coordinates. This is a dense `b × v` traversal and storage cost even when most weights are zero; it is not an existing CSR path.
- Suggested API: pair CSR offsets and packed weight values (for example `Tensor.Ragged`) with a packed `LookupMap` of bone indices, then provide a fused sparse weighted application over transformed packed vertex positions that visits only nonzeros and preserves generic scalar/packed storage. If implemented through an operation class such as `SparseWeightedApplyOps`, keep its laws in a separate `LawfulSparseWeightedApplyOps` class. Checked status: CSR segmentation, packed non-affine indices, scatter-add, and view matrix multiplication are available separately; the fused join/application is missing.

### G13: Automatic differentiation through nested optimization
- Seen in: `saddle`
- Kind: NumLeanAD follow-up (automatic gradients; broader optimizer semantics remain a design question)
- Severity: needs a workaround
- Wanted: executable scalar-to-packed gradients usable as callbacks for the existing runtime `GradientDescent.argmin`, `argmax`, and `maxValue` solvers in `Tests/GradBench/Common.lean`. The saddle example demonstrates the need for objective gradients, not a need to differentiate through optimizer internals.
- Exists: these solvers execute with caller-supplied gradients but do not produce them automatically. `NumLean.Mathlib.Calculus.TDeriv` supplies derivative propositions and `FiberedAddTorsor.tderiv`, a noncomputable specification delegating to `fderiv`; it is not an executable NumLeanAD gradient operator.
- Workaround: `Saddle.gradientY` in `Tests/GradBench/Saddle.lean` hand-writes the objective gradient in `y`, `-2 • y`, for `innerMaximum` and the final `argmax`. `Saddle.gradientX` hand-writes `2 • x` for the outer `argmin`. Since the objective is separable, `||x||² - ||y||²`, maximizing over `y` changes only the y-dependent term, so the outer gradient is analytically `2 • x`; this primal does not differentiate the inner optimizer or its runtime branches. As an illustrative callback shape only, executable AD could supply `gradient (fun y' => objective x y') y` for the inner callback. The outer callback here remains the analytic `2 • x`.
- Suggested API: in NumLeanAD, provide executable generic gradients usable by the existing optimizer callbacks (shared requirement with G14; see the NumLeanAD derivative note below). Treat differentiation through arbitrary nested iterative optimizers—including explicit-gradient callbacks, rejected steps, and data-dependent stopping—as a separate follow-up design question. A general case may instead need a user-supplied implicit or analytic derivative of the optimized value. Checked status: the current saddle eval is complete with hand-written callbacks; it establishes the callback gradient gap and analytic outer-gradient workaround, not a need to differentiate optimizer internals.

### G14: Automatic differentiation of the particle potential and trajectory
- Seen in: `particle`
- Kind: NumLeanAD follow-up (higher derivatives and runtime sensitivity propagation)
- Severity: needs a workaround
- Wanted: remove the particle path's handwritten derivatives using executable NumLeanAD operations: derive the spatial gradient of `Particle.potential`, differentiate acceleration with respect to position and moving-charge parameter, propagate sensitivity through the runtime Euler loop, and differentiate terminal interpolation on the selected crossing branch. This remains distinct from G13's optimizer-callback question.
- Exists: `ROps` and packed dot products execute the potential and force arithmetic, but NumLean provides no executable packed gradient or directional-derivative operator. `NumLean.Mathlib.Calculus.TDeriv` contains noncomputable derivative specifications based on `fderiv`, not runtime gradient/JVP code.
- Workaround: `Particle.chargeDisplacements` supplies the two charge-relative vectors. `Particle.potentialGradient` hand-writes `∇ₓ potential = -(dM / rM³ + dF / rF³)`; `Particle.acceleration` negates it for unit-mass force. `Particle.chargeForceSensitivity` hand-writes the directional derivative of `d / |d|³` in direction `u` as `u/r³ - (3 dot(d,u)/r⁵) • d`. `Particle.accelerationSensitivity` adds the force-term derivatives using `uM = sx + (0,1)` (position sensitivity plus moving-charge dependence on `w`) and `uF = sx`; this is the acceleration Jacobian applied to the state/parameter direction and contains the required second and mixed derivatives of the potential. `Particle.objectiveWithDerivative` propagates `sxNext = sx + dt • sv`; on continuing steps it propagates `svNext = sv + dt • accelerationSensitivity w x sx`, with right-hand sides using the old state. At crossing, `Particle.intersectionSquaredWithDerivative` differentiates `tau = -X[1]/v[1]` as `tau' = -(S[1]*v[1] - X[1]*sv[1])/(v[1]*v[1])`, then `z = X[0] + tau*v[0]` as `z' = S[0] + tau'*v[0] + tau*sv[0]`, returning packed `[z*z, 2*z*z']`; `X,S` are proposed position and sensitivity, while `v,sv` are pre-step velocity and sensitivity. `Particle.objectiveDerivative` selects the derivative component, and `Particle.primal` uses it as the one-coordinate packed gradient callback. This derivative assumes a locally stable crossing schedule (the crossing-step count is unchanged nearby), excludes singular charge locations, and adds no softening or clipping.
- Suggested API: share the executable scalar-to-packed gradient requirement with G13 rather than duplicating it (see the NumLeanAD derivative note below). Illustrative call shapes, not existing declarations, are `gradient (fun x => potential w x) x` for `potentialGradient` and `jvp (fun (w', x') => acceleration w' x') (w, x) (1, sx)` for `accelerationSensitivity`; the JVP must include both the position-Jacobian action and explicit parameter derivative. NumLeanAD must also propagate sensitivities through runtime Euler loops and differentiate terminal interpolation, including its time contribution, under a locally stable crossing-step schedule. Use the resulting derivative for the callback in `Particle.primal` and retain current formulas as reference tests. Checked status: all listed handwritten derivatives remain in the executable particle path; higher force derivatives, runtime propagation, and the branch-stability contract are NumLeanAD follow-up work.

**Shared NumLeanAD derivative requirement (G13/G14).** These examples need executable, scalar-generic derivative operators for packed NumLean values, with illustrative shapes such as `gradient (fun x => f x) x` and directional `jvp (fun z => f z) z dz`. These are examples, not existing APIs. Keep this shared operator requirement here rather than duplicating it in each gap: G13 adds optimizer callback and semantics questions, while G14 adds force higher derivatives, runtime propagation, and terminal-time differentiation. Existing noncomputable derivative specifications such as Mathlib `fderiv` and `FiberedAddTorsor.tderiv` express mathematical derivatives but do not supply executable operations. Both evals remain completed with hand-written derivative workarounds; the proposed executable derivative machinery belongs to NumLeanAD.

## Phase 1: Conventions and the simple evals [done]

`hello` (`square`), `lse` (`primal`: log-sum-exp, numerically stable), `llsq` (`primal`).
Set up `Tests/GradBench/Common.lean` with what the examples share (approximate comparison of
floats and arrays, constructing small test inputs). These evals are mostly elementwise maps and
reductions over vectors, so they probe the basics: creating vectors of runtime size from data,
`max`/`exp`/`log`, sums, and how pleasant the code reads.

Exit criterion: the three primals implemented and tested (or stopped and documented), the shared
module in place, and the gap log has an entry for every friction met.

Completed:
- [x] `Tests/GradBench/Common.lean` provides `check`, `approxEq`, `checkApprox`,
  `checkVectorApprox`, and the packed `vectorFromFloatArray (xs : FloatArray) (h : xs.size = n)
  : Float^[n]` test-input workaround; it and all three eval modules are imported by `Tests.lean`.
- [x] `Hello.square` is `square {R} [RingOps R] (x : R) : R`, checked at `3.5² = 12.25`.
- [x] `Lse.primal` is generic over `ROps`, `VectorType`, and `HasDefaultFlatRepr`, takes a
  nonempty packed `R^[n]` plus `hn : 0 < n`, and uses packed `for_all_fast` scans for the stable
  max/subtract/exp/sum computation; `[1000, 1001]` is checked against the stable reference.
- [x] `Llsq.primal` has the same generic packed-vector assumptions, takes `R^[m]`, and computes
  directly with nested `for_all_fast` scans; its specified precondition is runtime-checked, with
  `n < 2` panicking. The hand-derived `([0], 3) ↦ 1` case is checked.
- [x] G1--G3 record the packed-construction, max-reduction, and fused mapped-reduction gaps.

Phase-1 decisions: keep the example algorithms polymorphic over NumLean operation classes while
retaining packed `Float` runtime tests; do not materialize payloads as `Array`/`Vector`. Write
generic packed vectors as `R^[n]`; use `for_all_fast` for packed no-break scans; and prefer direct
indexing when a nonempty proof or range-membership fact supplies the bound. The LSE nonempty proof
is explicit, and `Lse.maxValue` remains the local fast-loop workaround for G2's missing packed max
reduction. The LLSQ `n ≥ 2` requirement remains a polymorphic runtime panic. `lake build NumLeanAll
Tests` and `lake exe tests` pass without new warnings.

## Phase 2: Determinant by minors and the ODE [done]

`det` (`primal`: determinant by expansion by minors, recursively, on an `ell × ell` matrix) and
`ode` (`primal`: the explicit Runge–Kutta solution of the linear ODE system
of `evals/ode`, `s` steps). They probe submatrix/minor extraction and index arithmetic, matrices
built from flat runtime data, loops with state, and vector updates.

Exit criterion: both primals implemented and tested (or stopped and documented), gaps logged.

Completed:
- [x] `Tests/GradBench/Det.lean` provides generic packed `Det.primal {R} [RingOps R]
  [VectorType Rs R] [HasDefaultFlatRepr R Rs] (ell : Nat) (A : R^[ell, ell]) : R`, using
  recursive row-zero cofactor expansion and packed `minorZeroRow`; `ell = 0` is an explicit
  panic, and the hand-derived 3×3 Float case evaluates to `22`. Here `A` has the mathematical
  matrix shape `R^[ell, ell]`; GradBench's external determinant input is flat row-major data.
  A future protocol adapter can reinterpret that packed flat data with `Tensor.reshape` without
  copying. Minor extraction and cofactor expansion use `for_all_fast`, concise direct matrix
  indexing, and a zero-initialized matrix minor.
- [x] `Tests/GradBench/Ode.lean` provides generic packed `Ode.derivative` and
  `Ode.primal {R} [FieldOps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs] (x : R^[n])
  (s : Nat) : R^[n]`, with all four RK4 stages from the zero vector to time two. `s = 0`
  explicitly panics and `n = 0` returns the empty vector; the hand-derived Float
  `([1, 2], 1) ↦ [2, 4]` case is checked.
- [x] Both modules are imported by `Tests.lean`; the determinant matrix rewrite and ODE vector rewrite resolve G4 at normal limits.

Phase-2 decisions: retain recursive minors over packed matrix tensors. The determinant's
`minorZeroRow` initializes with `0`, traverses both minor axes and the cofactor columns with
`for_all_fast`, reads `A[0, column]` and `A[row + 1, sourceColumn]`, and writes
`minor[(row, col)]`. The ODE likewise uses direct indexed reads and assignments throughout its
`for_all_fast` loops; only the `i - 1` read needs a short local bound. These concise indexed
expressions build without a `Tensor.get`/`Tensor.set` workaround, and no G4 GAP marker remains
active. Verification: `lake build NumLeanAll Tests` and `lake exe tests` both pass, with no new
warnings; the build reused the prebuilt dependencies.

## Phase 3: k-means and the Gaussian mixture model [done]

`kmeans` (`cost`: sum over points of the squared distance to the nearest centroid) and `gmm`
(`objective`: the log posterior of the GMM with the Wishart prior of `evals/gmm`, including the
lower triangular `Q` matrices from `q`/`l` parameters, log-sum-exp over components, and the
multivariate log-gamma). They probe pairwise distances and argmin/min reductions over an axis,
batched small matrix operations, triangular matrices, broadcasting, and special functions
(log-gamma).

Exit criterion: both implemented and tested (or stopped and documented), gaps logged.

Completed:
- [x] `Tests/GradBench/KMeans.lean` provides generic packed `KMeans.squaredDistance` and `KMeans.cost`, with nearest-centroid selection initialized at centroid zero and scanned with `ROps` comparisons. Empty point sets sum to zero; tests cover the hand-derived cost `9`, a tie, and an empty point set. The local minimum scan is marked GAP(G2), and the fused squared-difference reduction workaround is marked GAP(G3).
- [x] `KMeans` is imported by `Tests.lean`; `lake build NumLeanAll Tests` and `lake exe tests` pass without new warnings.
- [x] `Tests/GradBench/Gmm.lean` provides `triSize`, generic packed `Gmm.unpackQ` with an exponentiated diagonal and column-major strict-lower packing, and `Gmm.prepareFactors` returning a dense packed factor bank and per-component log-diagonal sums. Preparation uses existing packed row sums and slice-copy APIs, requiring `TensorType` and `TensorRingOps` only there.
- [x] `Gmm.run` is registered in `Tests.lean`. Its hand-derived 4×4 matrix and `[2,12,37,81]` dense matvec distinguish column-major from row-major lower packing. Two components have distinct diagonals and lower triangles, independently checked sums `log 120` and `log 5040`, and a second-component view matvec. The `d = 1` empty-l case is checked both alone and in a two-component bank. G5 records the missing compact triangular operations and the dense packed local workaround, acknowledging the existing matvec, view, and row-sum APIs.
- [x] `Gmm.logGammaHalfNat` computes the required positive half-integer and integer log-gamma values by a finite parity-specific recurrence; `Gmm.logMultiGammaWishart` computes the multivariate value with scalar-side fractional arithmetic. Independent `math.lgamma` references check both recurrence parities and Wishart values `(d,m) = (2,0)` and `(3,1)`. G6 and G7 document the missing general log-gamma operation and generic π constant separately; the recurrence is explicitly restricted to this eval's half-integer domain.
- [x] Generic `Gmm.logLikelihood` accepts already prepared factors and log-diagonal sums, uses the packed view matvec once per observation/component pair followed by `Tensor.dot`, and reduces both component scores and mixture log-weights with stable `Lse.primal`. The registered two-observation fixture matches `-5.750308581643958` within `1e-12`, independently reproduced by direct normalized Gaussian-density evaluation with precision `QᵀQ`. A common `+1000` log-weight shift preserves the likelihood within `1e-10` and exercises numerical stability. G2 and G3 include this reuse.
- [x] Generic `Gmm.logWishartPrior` rejects nonpositive `gamma`, computes its normalization with `logMultiGammaWishart`, and uses packed matrix dot products for the sum of Frobenius norms plus the packed sum of `sumQs`. The `d=2, k=2, m=1, gamma=1.3` fixture matches the independent Wishart density `-7.636515025335909`; its nonzero total q sum checks the positive determinant contribution. The `d=k=1, q=0, m=0, gamma=1` case matches `-1/2 - log(2)`. G5, G6, and G7 now describe the prior's use of the existing dense factors, restricted log-gamma recurrence, and explicit π parameter.
- [x] Generic `Gmm.objective` takes explicit `pi`, mixture parameters, observations, `m`, `gamma`, and `hk`; it prepares `Qs` and `sumQs` once and returns the likelihood plus the positive log-Wishart-prior value, matching the reference sign. It explicitly rejects `d=0`. The full `d=k=n=2` fixture matches the independent C++/direct normalized Gaussian and Wishart reference `-13.386823606979867` within `1e-12`; adding `1000` to all `alpha` values preserves that objective within `1e-10`. The hand-derived `d=k=n=1`, zero-parameter, empty-`l`, `m=0`, `gamma=1` case matches `-2.112085713764618` within `1e-12`. These checks and their independent reference methods and tolerances are stated beside `Gmm.run` tests. The input preconditions are `k>0`, `d>0`, and `gamma>0`; π is explicit, factors use dense packed storage, and log-gamma uses the half-integer recurrence workaround recorded in G5--G7.

Likelihood batching and slicing: the existing row extraction and view subtraction APIs build
one packed length-`d` centered buffer per pair; the mean and matrix factor are read through
views, with no factor copy. A single transformed length-`d` vector supplies the packed dot
product, and one length-`k` score vector is used per observation. No `n×k×d` intermediate is
materialized, and factor preparation remains outside the observation loops. This reuses G5's
explicit loop bounds and nested slice notation; subtraction needs the writable projection
`point.extract.toView.toInjectiveView`. Existing slice subtraction and matvec compose at normal
limits, so no distinct missing batching or broadcasting operation was encountered.

Factor-preparation verification: `lake build NumLeanAll Tests` and `lake exe tests` pass
without new warnings, reusing the prebuilt dependencies. Factor preparation and the Wishart
prior are complete; the full objective and its independent end-to-end checks are recorded above.

GMM verification: `lake build NumLeanAll Tests` and `lake exe tests` pass without new warnings or
dependency rebuilds. The complete objective uses explicit π and dense packed factors. The only
special-function workaround is the restricted half-integer log-gamma recurrence in G6, with its
input domain documented above.

Phase-3 decisions: keep the k-means and GMM algorithms generic over scalar operation classes and
packed tensors. `Gmm.objective` takes π explicitly, prepares the dense packed `Qs` and `sumQs` once,
and returns log-likelihood plus the positive Wishart log-prior; its supported inputs require
`k > 0`, `d > 0`, and `gamma > 0`. Keep column-major strict-lower packing, the half-integer
log-gamma recurrence, and packed-loop workarounds documented in G2, G3, and G5--G7. No library
API changed. The full objective and its independent checks are complete; no pending objective
claim remains. Verification: `lake build NumLeanAll Tests` and `lake exe tests` pass without new
warnings or dependency rebuilds.

## Phase 4: LSTM [done]

`lstm` (`objective`: the multi-layer LSTM over a text sequence of `evals/lstm`, with its
`main_params`/`extra_params` layout and the log-softmax loss). It probes slicing a flat parameter
vector into named blocks, sigmoid/tanh, layers and time steps as loops with state, and per-step
reductions.

Exit criterion: implemented and tested (or stopped and documented), gaps logged.

Supported domain: `b > 0` and `c > 1` are explicit objective preconditions. Sequence entries
are the eval's bit-vector targets; the implementation does not runtime-check that values are 0
or 1. Parameters and initial state have exactly the flat lengths in the objective signature,
scalars use `ROps` with `tanh` supplied explicitly, and `[TensorType Rs]` is needed for packed
`View.extract` row copies. No positive-layer precondition is imposed.
Parameter/state/sequence layout helpers use zero-copy `Tensor.reshape`. Each time step extracts
its input and target rows with `.toView.extract`, which copies those two width-`b` rows; only the
current state bank is retained, with no state history.

Initial layout probe: `Tests/GradBench/Lstm.lean` reinterprets packed vectors with zero-copy
`Tensor.reshape`: main parameters use `[layer, weight-or-bias, forget/ingate/outgate/change,
coordinate]`, extra parameters use `[input-weight/output-weight/output-bias, coordinate]`, state
uses `[layer, hidden/cell, coordinate]`, and sequence uses `[time, coordinate]`. The registered
distinct-value checks cover every flat offset across two layers, all four gates and both
weight/bias groups, all three extra rows, both state rows, and all sequence rows. Existing nested
slice notation selects named gate, extra-parameter, hidden, and cell views; the checks call
`.toView.extract`, which explicitly copies each selected slice into packed storage. This copy is
slice-extraction friction, distinct from the zero-copy reshape. No separate gap is added because
the existing slice API provides the requested extraction and the checks only need small test
vectors. `lake build NumLeanAll Tests` and `lake exe tests` verify the probe.

Recurrent update probe: `Lstm.sigmoid` is generic over `ROps`; `Lstm.lstmModel` applies the
four named gates coordinatewise in one packed `for_all_fast` traversal, reads the old hidden and
cell scalars before updating either, returns the new hidden vector, and threads updates through
the selected layer of the state bank. Its asymmetric width-two Float case checks independently
calculated hidden and cell values, and checks that the other layer is unchanged. Generic tanh is
passed explicitly under GAP(G8); targeted `@[specialize tanh]` attributes on `lstmModel`,
`lstmPredict`, and `objective` preserve the generic operation interface while specializing the
Float call chain. Generated C confirms the Float objective reaches direct `tanh(double)` calls
for both gate applications, without `lean_box_float`, `lean_apply_1`, or `lean_unbox_float` in
the coordinate loop. The generic compound-index bracket form hit elaboration timeouts,
so this kernel uses the existing packed `Tensor.get`/`Tensor.set` APIs; see G4. It uses scalar
products directly, so no map/zip or view-access friction arose. `TensorRingOps.tensorMul` is an
existing low-level layout-mapped elementwise product, but a map/zip operation was unnecessary for
this fused scalar gate loop.

Prediction probe: `Lstm.lstmPredict` scales the input using extra row 0, traverses layers in
order while threading the working hidden vector and state bank, and applies rows 1 and 2 for the
output affine map. Two successive predictions on the same input are checked against independent
coordinatewise references, including every hidden/cell state row after each prediction; the
existing layout checks independently cover all three extra rows. Repeated nested slice extraction
from the dependent predictor result exceeded elaboration heartbeats in the fixed-width checks, so
those checks compare scalar entries with `Tensor.get` through `Lstm.checkStateRow`; this is test
verification friction and adds no separate runtime API gap. `lake build NumLeanAll Tests` and
`lake exe tests` pass without new warnings or dependency rebuilds.

Augmented reduction probe: `Lstm.logSumExpPlusTwo` reuses `Lse.maxValue` and `Lse.sumExpSub`
(G2/G3), and shifts the additive constant as `2 * exp (-a)` along with each logit. Independent
references check two zero logits against `log 4`, `[1000, 999]` against
`1000 + log(1 + exp(-1))`, and `[-1000, -1001]` against `log 2`; all remain finite.

Sequence objective: `Lstm.objective` reshapes the four flat inputs once, predicts from each input
row, threads state to the next time step, and sums every target bit times its corresponding
augmented log-softmax value. It negates and divides by `b * (c - 1)`, the number of target
coordinates. The hand case has one and two set bits in its two target rows and gives
`3 * log(4) / 4`. The full `l = b = 2`, `c = 3` fixture is checked against the independent Python
math evaluation `1.289278072939781`; evaluating again from the same initial-state tensor returns
the same objective. Existing checks cover both layer/time recurrence, all state rows, scaling,
and the additive-two normalizer. Row extraction copies as described above; no further slice,
map/zip, or state-history gap was found. G2/G3 and G4/G8 remain the applicable workarounds; no
duplicate gap entry is added. `lake build NumLeanAll Tests` and `lake exe tests` pass without new
warnings or dependency rebuilds.

Completed:
- [x] `Tests/GradBench/Lstm.lean` implements generic parameter/state/sequence reshapes,
  `sigmoid`, one-layer `lstmModel`, stateful multi-layer `lstmPredict`, stable
  `logSumExpPlusTwo`, and the full next-entry `objective`.
- [x] `Lstm.run` covers every packed layout offset, named slices, an asymmetric single-layer
  update, two successive multi-layer predictions, augmented log-sum-exp edge cases, the hand
  next-entry case, the independent full objective reference, and repeat evaluation from the same
  initial state. The module is imported and run by `Tests.lean`.
- [x] G2/G3 record LSTM's reuse of the LSE max and fused exponential-sum scans. G4 records the
  generic compound-index elaboration workaround, and G8 records explicit generic tanh. The
  targeted specialization fix removes per-coordinate Float boxing from gate tanh calls while
  retaining the generic explicit-operation interface. No other gap was needed. `lake build
  NumLeanAll Tests` and `lake exe tests` pass without new warnings or dependency rebuilds.

## Phase 5: Bundle adjustment [done]

`ba` (`objective`: reprojection errors of all observations and the weight errors of
`evals/ba`, with Rodrigues rotation, radial distortion, camera/point gathering by observation
indices). It probes many small fixed-size vectors (3D points, 11-parameter cameras), gathering by
index arrays, cross products and small vector algebra, and producing a structured output.

Exit criterion: implemented and tested (or stopped and documented), gaps logged.

Completed:
- [x] `Tests/GradBench/Ba.lean` provides generic packed `Ba.cross3` and
  `Ba.rodriguesRotatePoint`. The latter follows the Ceres C++ reference's zero/nonzero branch,
  with the zero branch retaining `point + cross3 rot point`; it uses only `ROps` for scalar
  operations and `TensorRingOps` for packed dot products. Tests cover zero rotation, a
  right-handed z quarter-turn, and a non-axis-aligned rotation against the independently
  evaluated standard Rodrigues matrix. The latter reference is computed with Python `math` in
  double precision; all three checks use absolute tolerance `1e-12`. No friction beyond the
  existing G9 cross-product workaround and the `TensorRingOps` requirement for `Tensor.dot` was
  found. `lake build NumLeanAll Tests` and `lake exe tests` pass without new warnings or
  dependency rebuilds.
- [x] `Ba.radialDistort` and `Ba.project` apply the C++ reference's radial model and 11-entry
  camera layout `[rotation(0:3), center(3:6), focal(6), principal(7:9), radial(9:11)]`.
  Projection is supported when rotated depth is nonzero and intentionally adds no clipping or
  epsilon. The rotation, center, and radial slices use existing packed view extraction, which
  makes small copies and requires `[TensorType Rs]` and `[Inhabited R]`; this is actual slice API
  friction, but no new gap is needed. `ROps` and `TensorRingOps` provide all mathematical
  operations. Distortion is checked against the independent scalar calculation `r² = 0.8125`,
  scale `1.0746484375`; the zero-rotation projection uses the hand-derived output
  `[1.3246484375, 1.11197265625]`. A nonzero-rotation camera is checked against an independently
  evaluated Rodrigues matrix and perspective calculation using Python `math`. All new checks use
  absolute tolerance `1e-12`; reference behavior is Ceres `ba.hpp`. The runtime scalar literal
  construction friction found in the Float projection path is recorded as G10 and addressed with
  direct packed coordinate writes.
  `lake build NumLeanAll Tests` and `lake exe tests` pass without new warnings or dependency
  rebuilds.
- [x] `Ba.computeReprojError` returns the signed two-coordinate vector `weight • (project camera
  point - feature)`, and `Ba.computeZachWeightError` returns `1 - weight * weight`. Positive,
  zero, and negative reprojection weights are checked against independent arithmetic using the
  hand camera/point projection and feature `[0.5, 0.25]`; the expected positive residual is
  `[0.41232421875, 0.430986328125]`, and the negative weight reverses both signs. Weight-error
  checks at `0`, `0.5`, `1`, and `-2` produce `1`, `0.75`, `0`, and `-3`, respectively. These
  helpers use the existing projection and packed vector scalar operations; no additional API
  friction or gap was encountered. All checks use absolute tolerance `1e-12`.
- [x] `Ba.ObjectiveOutput` and generic `Ba.objective` return packed reprojection and weight
  residuals in observation order. The reprojection matrix is row-major `[e₀x,e₀y,e₁x,e₁y,…]`,
  equivalent to Ceres' length-`2p` buffer. Each loop iteration selects camera and point rows via
  the checked `LookupMap.get` values, extracts only those rows and the feature row, then writes
  directly to the two packed outputs; no gathered camera/point banks or per-element boxed arrays
  are materialized. Tests use packed maps validated by `LookupMap.mk?` and a five-observation
  fixture over two distinct cameras and three distinct points, with nonmonotone repeated indices,
  distinct features, mixed weights, zero/nonzero rotations, and nonzero radial coefficients. Every
  output entry is compared at absolute tolerance `1e-12` against independent Python `math`
  calculations using Rodrigues matrices, perspective division, radial distortion, and the stated
  camera transform. The `p = 0` case returns empty typed outputs. Supported inputs have lookup-map
  bounds guaranteed by `LookupMap`, and every observation's rotated point must have nonzero depth;
  no depth clipping or epsilon is applied. The objective uses the existing G9 cross-product
  workaround and small row-extraction copies with `[TensorType Rs]`/`[Inhabited R]`;
  `LookupMap`, `Tensor.gather`, and packed block-copy APIs already exist, and this objective needs
  no observation-bank gather. No gather gap was found; runtime coordinate-construction friction
  in `Ba.project` is recorded separately as G10. `lake build NumLeanAll Tests` and `lake exe
  tests` pass without new warnings or dependency rebuilds.

Phase-5 decisions: keep cameras (`R^[n,11]`), points (`R^[m,3]`), features (`R^[p,2]`), and both
outputs in packed row-major tensor storage, with lookup columns represented by `Tensor.LookupMap`.
Process observations one at a time and copy only the selected small camera, point, and feature
rows. The supported domain requires nonzero rotated depth for each observed projection; lookup
maps enforce source bounds. G9 remains the only missing mathematical operation identified in this
phase (packed 3D cross product); G10 records the missing no-boxing constructor API for small
runtime-coordinate tensors, with `Ba.project` using direct writes as its workaround. The radial
distortion, weighted residuals, and indexed objective use existing scalar, packed tensor, view,
and lookup facilities. The full phase is implemented and tested, with no outstanding stop or
unlogged API gap. The final `Ba.project` Float path writes its four runtime coordinates directly
to packed storage; generated C has no boxed-array construction calls. Gate verification passes
`lake build NumLeanAll Tests`, `lake exe tests`, and `git diff --check`, without new warnings or
dependency rebuilds. The existing library API remains unchanged.

## Phase 6: Hand tracking [done]

`ht` (`objective`: the hand model of `evals/ht`: bone transforms from pose parameters,
4×4 homogeneous matrices composed along the bone hierarchy, linear blend skinning of the mesh,
correspondences to data points, simple and complicated variants). The largest eval; it probes
small matrix products in batches, hierarchical (parent-indexed) accumulation, angle-axis and
Euler rotations, and weighted sums over sparse vertex weights.

Exit criterion: implemented and tested (or stopped and documented), gaps logged.

Completed:
- [x] The generic packed hand pipeline is implemented from `Ht.toPoseParams` through
  `Ht.objective`, including pose rotations, relative and absolute transforms, inverse-bind
  skinning, mirroring/global transforms, and simple/complicated residual dispatch. The records
  above specify the settled layouts, parent-code encoding, operation order, residual ordering,
  and supported correspondence forms. JSON adaptation remains outside this phase.
- [x] Focused helper checks and both full 22-bone objective fixtures pass against independent
  Python `math` references. The golden fixture includes the wrist `z = -0.02` offset; both
  objective matrices use absolute tolerance `1e-10`.
- [x] G10/G11/G12 capture the constructor, validated hierarchy, and dense skin-weight gaps and
  their workarounds. No unsupported specialization stop remains: generated Float code uses
  direct `double` scalar arithmetic and packed arrays; remaining `lean_apply` calls are index
  conversions, and angle-axis boxes one norm for the cutoff comparison.
- [x] Gate verification passes `lake build NumLeanAll Tests`, `lake exe tests`, and
  `git diff --check`, with no new warnings or dependency rebuilds. The library API is unchanged.

Pose-layout probe: `Tests/GradBench/Ht.lean` provides generic packed
`Ht.toPoseParams`. Its tensor shape is `[b + 3, 3]`, the transpose of the C++
`3 × (bone_names + 3)` light matrix: rows 0, 1, and 2 hold global rotation,
unit scale, and global translation. The minimum accepted `b` is 21, since the
last finger's active rows reach index 23; the registered distinct-valued test
uses the standard 22 bones (`b = 22`). The reference bone order is wrist,
thumb, index, middle, ring, pinky (four joints each), then forearm. In the
transposed output, row 3 is the wrist, row 4 is thumb1, rows 5–7 are thumb2–4,
row 8 is index1, rows 9–11 are index2–4, and the same pattern continues for
middle, ring, and pinky, ending with row 24 as the forearm. The formula's zero
entry after each three-parameter finger group is therefore the next finger's
first joint (or the final forearm), not a trailing slot within the preceding
finger. Rows 3 and 4 also remain zero. The test compares every entry in the
25×3 output against an explicit row-by-row expected matrix, independent of the
decoder's finger-block arithmetic, including all zero gaps and scale entries.
This pose-decoding slice encountered no additional API gap;
the larger transform, skinning, and correspondence stages remain for later
steps.

Angle-axis probe: `Ht.identityMatrix` creates zero-filled packed storage and
writes the diagonal; `Ht.angleAxisToRotationMatrix` follows the hand C++
reference's strict norm cutoff (`norm < 1/10000`) and fills all nine Rodrigues
entries directly in packed storage. Tests compare every entry for zero, a
sub-threshold vector, the exact cutoff, an above-cutoff vector, a z quarter-turn,
and a non-axis-aligned vector. The quarter-turn checks rotation signs; the
boundary fixtures distinguish strict from non-strict cutoff behavior. Numeric
references are the hand C++ formula evaluated independently with Python
`math`. Direct matrix writes use the existing G10 workaround for constructing
small runtime-coordinate tensors; no distinct gap was encountered.

Euler/relative-transform probe: `Ht.eulerAnglesToRotationMatrix` interprets
`xzy` as `tx=xzy[0]`, `ty=xzy[2]`, `tz=xzy[1]`, constructs the three axis
matrices with packed writes, and uses existing `Tensor.matMul` in `(Rz * Ry) *
Rx` order. `Ht.homogeneousRotation` copies the 3×3 block into a packed 4×4
identity. `Ht.getPosedRelatives` extracts each pose row and base-relative 4×4
slice, multiplies `baseRelative * homogeneousRotation`, and writes the result
back through the existing packed slice `.set` API, following
`Gmm.prepareFactors`. The registered checks use three distinct nonzero Euler
angles, inspect every homogeneous entry including its bottom row and column,
and compare two different nonsymmetric translated base transforms against
independent Python `math` matrix products. The row/slice extracts make per-bone
packed copies, but the required APIs exist; `Tensor.matMul` is present and no
matrix-multiplication gap is claimed. Small computed matrices continue to use
the G10 direct-write workaround.

Hierarchy probe: `Ht.ParentMap b` keeps a packed `Tensor.LookupMap b (b + 1)`
and the invariant `code[i] ≤ i`. Code `0` means a root, equivalent to the
C++ reference's signed `-1` sentinel; code `p + 1` means parent bone `p`.
Every nonroot therefore has `p < i`, so bone-order traversal is sufficient
for any accepted forest, including multiple roots. `ParentMap.mk?` reuses
`LookupMap.mk?` for length and code bounds, then checks the position-dependent
invariant with the existing stack-safe `Tensor.decidableForallFin` facility.
`ParentMap.parent_lt` and one transitive inequality discharge parent indexing.
G11 records the missing reusable validated hierarchy type, without claiming
that existing matrix multiplication, packed loops, or slice updates are absent.

Generic `Ht.relativesToAbsolutes` allocates a fresh zero-filled packed bank.
Roots copy only their relative 4×4 slice; nonroots compute
`absolute[parent] * relative[i]` through `Tensor.View.matMul`, reading slices
directly without extracting copies of the inputs. The resulting small matrix
is written with `Tensor.InjectiveView.set`. Both read views are consumed inside
the product before the destination view is created, so the working bank has
no retained read alias at the update. Inspection of generated `Ht.c` and
`NumLean/Data/Tensor/View.c` confirms that the product consumes its input views
before `.set` receives the working bank; the loop closure captures the parent
table and relative bank, while the absolute bank is passed as loop state.
No whole-bank extraction or boxed payload conversion is used.

The registered six-bone test uses reference parents `[-1, 0, -1, 0, 1, 2]`
(packed codes `[0, 1, 0, 1, 2, 3]`), exercising a branch, a grandchild,
nonadjacent parents, and a second root. Distinct translated quarter-turn
transforms do not commute. All 96 absolute entries are compared exactly to
independent Python integer matrix multiplication along explicit root paths
`[r0, r0*r1, r2, r0*r3, (r0*r1)*r4, r2*r5]`. Checks also confirm that validation
preserves the codes, rejects self, forward, out-of-range, first-bone nonroot,
lookup-boundary self, short, and long tables, and accepts an empty hierarchy
whose accumulated packed bank is empty. `lake build NumLeanAll Tests`,
`lake exe tests`, and `git diff --check` pass without new warnings or dependency
rebuilds.

Bind-transform and skinning probe: `Ht.getSkinningTransforms` computes
`absolute[i] * inverseBaseAbsolute[i]` with per-bone `Tensor.View.matMul` and
packed slice writes. `Ht.linearBlendSkinning` processes one bone at a time,
computes its `4 × v` transformed-position temporary, and immediately
accumulates weighted rows 0–2 into a packed `3 × v` result. It neither builds
a `b × 4 × v` bank nor normalizes weights or divides by homogeneous `w`.
Tests use nonidentity inverse-bind matrices and translations, verify both
transform slices, then compare every skinned coordinate with independent Python
matrix products and weighted arithmetic. Fixtures include a single influence,
mixed weights, zero weights, non-unit weight sums, and non-unit homogeneous
coordinates. Dense weights require `b × v` storage and visits even for
zero-valued entries. Inspection of `Tensor.Ragged`, `Tensor.LookupMap`, and
`Tensor.scatterAdd` found CSR segments, validated non-affine indices, and
affine-layout accumulation respectively, but no fused sparse bone-weight
apply; this is recorded as G12. The existing dense packed workaround remains
the requested representation for this step.

Mesh-pipeline probe: `Ht.Model R b v` holds the validated parent map, per-bone
4×4 bind transforms, packed 4×v base positions, dense b×v weights, and the
mirror flag. These are logical mathematical shapes: the JSON `base_positions`
arrays are vertex-major `[v,4]` and `weights` are vertex-major `[v,b]`, while
the C++ `to_light_matrix` conversion transposes them into 4×v and b×v;
`base_relatives` and `inverse_base_absolutes` are per-bone 4×4 arrays and stay
4×4 in the packed banks. The implementation follows the C++ reference:
`applyGlobalTransform` scales rotation columns (`R * diag(scale)`), multiplies
positions, then adds translation. `getSkinnedVertexPositions` runs local pose,
hierarchy accumulation, inverse-bind transforms, and dense skinning, negates
the x row for mirrored models, and only then applies the optional global
transform. The mirroring order follows `ht.hpp`, which negates row zero before
calling `apply_global_transform`; the inspected PyTorch implementation accepts
but does not use its mirror argument. Tests directly check nonuniform scale,
rotation and post-rotation translation, plus mirrored outputs with global
transformation both disabled and enabled, against hand-derived values.

Simple-objective probe: `Ht.objectiveSimple` decodes pose parameters and
computes the globally transformed mesh once, then `Ht.simpleResiduals` follows
each observation's existing `Tensor.LookupMap` correspondence and writes
`points[i,j] - positions[j,correspondences[i]]`. The result is a packed
row-major `R^[p,3]`; flattening its rows produces the C++ reference's
observation-major length-`3p` residual vector, not a squared-error scalar.
Tests check every coordinate for a repeated, nonmonotone correspondence map
with signed residuals, plus an independent end-to-end standard 22-bone fixture
that exercises a local finger rotation and global transform. The typed `p=0`
case returns an empty residual matrix. LookupMap bounds and packed scalar
indexing suffice directly, so no gather or indexing gap was encountered.

Complicated-objective probe: `Ht.Triangles t v` stores the three triangle
vertex columns as checked `Tensor.LookupMap t v` values. `Ht.complicatedResiduals`
uses the observation-to-triangle map, reads the three checked vertices, applies
the coefficients `u0`, `u1`, and `1-u0-u1` directly, and subtracts the
prediction from the data point without clamping or normalization.
`Ht.Correspondences` is a typed sum of simple vertex lookups and complicated
triangle lookups plus `us`; `Ht.objective` dispatches to the matching path, and
each path prepares the posed mesh once. These variants capture GradBench's
empty-`us` simple versus nonempty-`us` complicated distinction. Parsing JSON
into these types remains outside this phase. Tests cover distinct vertices,
repeated nonmonotone triangle indices, all three barycentric corners, an
interior sample, out-of-simplex coefficients, empty observations, and the
standard 22-bone end-to-end model. Independent residual matrices confirm
observation-major ordering and signs for both direct complicated evaluation
and dispatch. The existing checked LookupMap reads enforce triangle and vertex
bounds; no new gather gap was found.

Phase 6 golden objective fixture and Float-path review: `Ht.runGoldenObjectives`
adds a separate full 22-bone fixture with the standard wrist/finger-chain order
and parent-before-child hierarchy, translated nonidentity bind relatives and
their inverse rest transforms (including the wrist's `z = -0.02` offset),
nonzero parameters across all five finger groups, nonzero global
angle-axis/translation, mirrored output, four vertices,
mixed sparse-valued dense weights, and four observations in each objective.
The simple and complicated expected residual matrices are frozen from an
independent Python `math` matrix implementation of the C++ conventions
(`Rz * Ry * Rx`, column scaling, hierarchy products, mirror before the global
transform, and data-minus-prediction residuals); neither expected result calls
an Ht helper. The independent calculation includes the wrist's nonzero z
translation as constructed by the fixture. Both comparisons use absolute
tolerance `1e-10` for the Float64 path. Existing focused helper tests retain
their tighter tolerances. `Ht.run` remains registered in `Tests.lean`.

The generated `.lake/build/ir/Tests/GradBench/Ht.c` was traced from
`runGoldenObjectives` through its Float-specialized `objectiveSimple` and
`objectiveComplicated` call paths. The specialized pipeline performs scalar
arithmetic directly on C `double`s, calls `sin`/`cos` directly, and reads and
writes packed Float arrays; it does not box coordinates or convert whole
payloads to `Array`. The remaining `lean_apply` calls in the specialized Euler,
skinning, and residual loops are index conversions through `Equiv.symm` and
`finProdFinEquiv`, not scalar-operation dictionary calls. The angle-axis
helper boxes its norm for `ROps.instDecidableLT` at the small-angle cutoff;
this happens once for the global rotation, not once per coordinate. G10's
constructor workaround remains applicable, and G11/G12 record the hierarchy
and dense-weight workarounds. These bounded costs do not block the packed Float
path, so Phase 6 is complete; the earlier generic-scalar-specialization stop
and API suggestion were unsupported and have been removed.

## Phase 7: Particle and saddle, with hand-written derivatives [done]

`saddle` and `particle` (`evals/saddle`, `evals/particle`): gradient descent and the charged
particle trajectory, with the needed derivatives written by hand (closed forms), so that the
programs run without AD. They probe iterative optimization loops with stopping criteria,
nested optimization, and small fixed-size vector algebra. Note in the gap log which derivatives
had to be written by hand: those are the first targets for NumLeanAD.

Exit criterion: both implemented and tested (or stopped and documented), gaps logged. Both evals are implemented and tested; the encountered workaround and handwritten derivatives are recorded in G10, G13, and G14.

Completed:
- [x] The shared packed gradient-descent solver and its contract are implemented and tested.
- [x] The generic saddle and particle primals, including nested optimization and handwritten derivatives, are implemented and registered in `Tests.lean`.
- [x] Independent reference tests cover the solver, both evals, particle trajectory sensitivities, and terminal interpolation; generated Float code was reviewed for packed runtime storage.
- [x] G10, G13, and G14 record the settled construction workaround and NumLeanAD derivative targets. `lake build NumLeanAll Tests`, `lake exe tests`, and `git diff --check` pass without new warnings or dependency rebuilds.

Shared solver contract: `NumLean.Tests.GradBench.GradientDescent.argmin` in
`Tests/GradBench/Common.lean` ports `cpp/gradbench/gd.hpp` over an objective,
explicit gradient, and packed `R^[n]` starting vector. It evaluates objective
and gradient initially, starts with `eta = 1/100000` and zero accepted steps,
stops on gradient norm `≤ 1/100000`, doubles eta and resets the accepted-step
counter at ten accepted steps without a trial, and otherwise forms
`x - eta • grad`. A displacement norm `≤ 1/100000` returns the current iterate.
Only strict objective improvement is accepted; acceptance recomputes the
gradient and increments the counter, while rejection halves eta and resets the
counter without changing the current iterate or cached objective/gradient.
The loop is partial so stopping remains governed by those runtime criteria,
without an arbitrary iteration cap or convergence proof. `argmax` negates both
callbacks and `maxValue` evaluates the original objective at that result.

Saddle is implemented as one generic hand-written-derivative primal interface,
`Saddle.primal (start : R^[2]) : R^[4]`. Its input `start` initializes both
optimization variables; the first output pair is the minimizing `x`, and the
second is the maximizing `y`. This follows the finite-difference C++ and
Futhark callers: `min_x max_y objective(x,y)`, followed by a final argmax over
`y` from the original start. `Saddle.innerMaximum` retains the inner solve for
every outer objective evaluation. Since `objective(x,y) = ||x||² - ||y||²`,
the inner maximum affects only the y-dependent term, so the outer derivative is
the handwritten `2 • x` without differentiating the optimizer implementation;
the inner derivative is handwritten `-2 • y`. G13 records both derivatives as
the initial NumLeanAD targets. The registered tests compare the objective and
both derivative signs on distinct coordinates, check the zero start, and match
`evals/saddle/run.py`'s four `8.246324826140356e-06` outputs for start `[1,1]`
within `1e-12`. AD-mode protocol variants remain outside this phase.

Particle's potential and force are implemented generically in
`Tests/GradBench/Particle.lean`: for moving/fixed charge displacements `dM`
and `dF` and radii `rM` and `rF`, the potential is `1/rM + 1/rF`, its
handwritten gradient is `-(dM/rM^3 + dF/rF^3)`, and acceleration is the
negative gradient. The domain excludes both charge locations; there is no
softening or clipping. The potential gradient is the handwritten derivative
recorded in G14 and the first target for replacement by a future automatic
scalar-to-packed gradient API. Tests compare independent scalar references at
three nonsingular points, including nonzero `w`, and check the required
`w=0, x=(0,8)` acceleration. `Particle.run` is registered in `Tests.lean`.

`Particle.accelerationSensitivity (w x sx)` computes the direction derivative
of acceleration while both the position (`dx/dw = sx`) and moving-charge
location vary. For `F(d)=d/|d|^3`, its handwritten Jacobian action is
`DF(d)[u] = u/r^3 - (3 dot(d,u)/r^5) • d`; the moving charge uses
`uM=sx+(0,1)` and the fixed charge uses `uF=sx`. This is the position-Jacobian
action plus the explicit `w` derivative of acceleration, equivalently the
required second and mixed derivatives of the potential. G14 now records these
dependencies and proposes NumLeanAD differentiation of the potential/force in
their place. Tests check independent values for zero and nonzero `sx`, and a
central difference of `acceleration(w±h, x±h•sx)` with `h=1e-5` (tolerance
`1e-9`) serves only as validation.

`Particle.objective` integrates from `(0,8)` with velocity `(3/4,0)` and
`dt=1/10`, retaining only the current packed position and velocity. Each Euler
step advances position using the old velocity and updates velocity using the
acceleration at the old position. The supported trajectory domain is finite,
nonsingular, eventually crosses the axis, and has nonzero old vertical velocity
for interpolation. The crossing rule is non-strict (`yNext ≤ 0`), and the
intersection is interpolated from the post-position-update point `xNext` using
the pre-update velocity. This matches the enzyme and finite implementations;
the ad-hpp implementation uses strict `yNext < 0` and interpolates from the
previous point, so it differs at exact contact. Tests cover one Euler step,
overshoot interpolation, exact contact, and the independent trajectory
references `objective(0)=3.1990790025082054` and
`objective(0.1)=1.1717792850669106`, each within `1e-10`.

`Particle.objectiveWithDerivative (w : R) : R^[2]` returns the objective value
and its handwritten parameter derivative, and `Particle.objectiveDerivative`
projects the derivative coordinate. The trajectory retains four packed vectors
`x, v, sx=dx/dw, sv=dv/dw`, starting with zero sensitivities. Position and its
sensitivity advance as `xNext=x+dt•v` and `sxNext=sx+dt•sv`; on continuing
steps velocity and its sensitivity advance as `vNext=v+dt•acceleration w x`
and `svNext=sv+dt•accelerationSensitivity w x sx`. Every right-hand side
uses the old state. The same `crossesAxis` predicate as `objective` chooses
the terminal branch. `Particle.intersectionSquaredWithDerivative` uses
the proposed `X=xNext, S=sxNext` and old `v,sv` to differentiate the
interpolation time and intersection:
`tau=-X[1]/v[1]`,
`tau'=-(S[1]*v[1]-X[1]*sv[1])/(v[1]*v[1])`,
`z=X[0]+tau*v[0]`, `z'=S[0]+tau'*v[0]+tau*sv[0]`.
The packed result is `[z*z, 2*z*z']`, including the terminal-time contribution.
This differentiates the executed discrete trajectory on a fixed branch schedule,
without finite differences or trajectory-history storage; G14 records the AD gap.

Tests require exact value-coordinate agreement with `objective` at
`w=0, 0.05, 0.1, 0.15, 0.2, 0.3`, and agreement within `1e-10` with an
independent scalar trajectory. Derivative references at `w=0, 0.1, 0.2` are
`-19.404636450028224`, `-18.554209133466426`, and `-1.9019812914882477`,
respectively, each checked within `1e-9`. The independent scalar trajectory
reports crossing counts `353, 352, 352, 353, 354, 361` at the six parameters;
tests check that both perturbations keep these counts before comparing central
differences. For `h=1e-4` the tolerance is `1e-5` (observed truncation error
up to `6e-6`); for `h=1e-5` it is `1e-7`, accounting for reduced quadratic
truncation error and roundoff. Synthetic overshoot and exact-contact tests with
nonzero sensitivities check the interpolation derivative within `1e-12`,
including nonzero `tau'` when `tau=0`.

`Particle.primal (w0 : R) : R` now calls the shared packed solver from a directly
constructed length-one vector, using `objective` for values and the handwritten
`objectiveDerivative` for its packed gradient. Its registered test matches
`evals/particle/run.py`'s `0.2071918746486116` at `w0=0` within `1e-9`.
The Phase-7 handwritten derivative targets for NumLeanAD are `Saddle.gradientX`
and `Saddle.gradientY` in `Tests/GradBench/Saddle.lean`; `Particle.potentialGradient`
and `Particle.accelerationSensitivity` in `Tests/GradBench/Particle.lean`; the
Euler sensitivity propagation in `Particle.objectiveWithDerivative`; and the
terminal intersection derivative in `Particle.intersectionSquaredWithDerivative`.
The objective derivative callback used by `Particle.primal` depends on the last
three particle derivatives. G13 and G14 contain these targets, so no duplicate
gap entries were added.

Generated Float code was reviewed in
`.lake/build/ir/Tests/GradBench/Saddle.c`,
`.lake/build/ir/Tests/GradBench/Particle.c`, and
`.lake/build/ir/Tests/GradBench/Common.c`, following both registered `run`
functions through their Float solver calls. Runtime coordinates stay in packed
Float64 arrays, with `lean_float_array_fget`/`lean_float_array_fset` and the
existing packed tensor operations; the kernels have no per-coordinate boxed
payloads or whole-payload conversion to `Array`. The Float solver uses direct
`double` arithmetic for tensor operations and the norm calculation. Inspection
showed that the generic solver retained higher-order objective and gradient
callbacks in the loop, so `@[specialize f, specialize grad]` was added locally
to `argmin`, `argmax`, and `maxValue` in `Common.lean`. This specializes the
Float gradient path, including the callback used by `Particle.primal`. Scalar
boxing remains at generic `ROps` comparison and objective callback boundaries;
it does not box coordinate payloads. No library files were changed.

## Phase 8: Consolidate the gap log [done]

Go through the gap log as a whole: merge duplicates, check each entry against the current code
(is the gap real, is the workaround still the one in the examples), and add at the top of the
log a short **ranked summary**: the gaps ordered by how many evals they affect and how badly,
grouped into themes (e.g. construction from data, axis reductions, small fixed-size linear
algebra, special functions, notation), each with the suggested API. This summary is the input of
the follow-up plan that improves NumLean.

Exit conditions:
1. No duplicate entries: the audit retained one entry for each distinct capability; none of G1–G14
   describe the same missing operation or behavior closely enough to merge.
2. Every entry checked: the preceding phase audits checked each workaround against the current
   examples and relevant APIs. This consolidation also checked `GAP(G<n>)` comments in
   `Tests/GradBench/` against the retained IDs. Historical/resolved cases are explicitly excluded
   from active eval counts.
3. Ranked summary written: the summary immediately below `Gap log` covers each active gap once,
   reports reproducible distinct-eval counts and union theme counts, gives severity/workaround cost,
   and names a suggested API. G1's unused helper and the G13–G14 NumLeanAD scope are separated.

**Audit record (complete).** Original ID dispositions: G1 retained but corrected to zero current
affected evals (unused Phase-1 helper); G2 and G3 retained as distinct extrema and fused-map
reductions; G4 retained for the active LSTM generic compound-index case, with determinant/ODE
cases historical; G5 retained for compact lower-triangular storage/matvec; G6 and G7 retained as
distinct log-gamma and π scalar requirements; G8 retained for generic `tanh`; G9 retained for the
packed cross product; G10 retained for ergonomic fixed-shape runtime construction, distinguishing
`Tensor.ofFn` from boxed flat literals; G11 retained for parent-order validation; G12 retained for
sparse weighted application; G13 retained for executable optimizer callback gradients, with
general optimizer differentiation left as a design question; G14 retained for particle higher
derivatives and runtime trajectory/intersection sensitivity. No IDs were merged or removed. Shared
G13/G14 derivative machinery is recorded once in the shared note, while their distinct eval needs
remain in their respective entries. The audit found the three exit conditions above satisfied.

**Phase 8 complete.** The ranked summary covers every active gap once with distinct-eval and union
counts, severity, workaround cost, and suggested APIs. The ordering tie at two evals is resolved
with NumLeanAD ahead of scalar functions because its workaround requires handwritten derivative
propagation, while the scalar gaps have bounded explicit-operation workarounds. The complete audit
confirmed the retained entries against the examples and APIs, with historical and resolved cases
excluded from active counts. `lake build NumLeanAll Tests` and `git diff --check` passed without new
warnings or dependency compilation.
