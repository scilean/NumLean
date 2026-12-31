/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Sparse
public import NumLean
public import NumLean.Meta.CodegenCheck
public meta import NumLean.Meta.CodegenCheck

/-!
# IR of the reads of stored entries of the sparse formats

The reads of one stored entry (`IndexArray` entries, the pointers and indices of `CsrMatrix`, `CscMatrix` and
`CooTensor`, the segment bounds, the values) and the kernels that use a stored entry as a position in a dense
tensor (the gathers, the products, the scatters), at `Float64` and `Fin` indices, checked on the final IR of this
module (`NumLean.CodegenCheck`). Every probe is `@[noinline]` and takes its arrays borrowed (`@&`).

The width of the indices is a run-time tag of the storage (`IndexArray.Storage`: `u32`, `u64`, `nat`), so one probe
covers the 32-bit and the 64-bit storage: its IR is one `case` on the storage with a branch per width, and the
assertions are on the whole family.

* (a) **Entries as values** (`x[i] : Nat`): `x[i]` of an `IndexArray`, `A.pointers[o]` and `A.indices[k]` of a
  `CsrMatrix` and a `CscMatrix`, `x.indices[k]` of a `CooTensor`. One `case`, then at 32 and 64 bit
  `Bytes.unboxIndex` of the `Fin` (the offset as a `USize`), one shift, `ureadUInt32`/`ureadUInt64`, and the `Nat`
  of the word, `UInt32.toNat`/`UInt64.toNat`. These are the only probes where `UInt64.toNat` is allowed: they
  return the entry as a `Nat` (whose 64-bit conversion has a big-number branch in C above `2 ^ 63`). The `nat`
  branch reads `Array.getInternalBorrowed` and `inc`s the entry. Hot-path preset with nothing exempted, no
  `Nat.` call, no `Option.some`.
* (b) **Entries as positions** (`IndexArray.Internal.uentry : USize`): the read of an entry at a `USize`
  position, to a `USize`, on an `IndexArray`, on the pointers and indices, and the segment bounds
  `CompressedPattern.Internal.ustart`/`ustop` of a CSR and a CSC matrix. At 32 and 64 bit it is one shift, the
  word read and `UInt32.toUSize`/`UInt64.toUSize`; `ustop` forms the position `o + 1` by one `USize.add`. No
  `UInt32.toNat`, no `UInt64.toNat`, no `USize.toNat`, no `Nat.` call, no `Option.some`, and the hot-path preset
  with nothing exempted. The `nat` branch reads `Array.ugetBorrowed` and truncates by `USize.ofNat`, which the
  preset does not flag (a call in the namespace `USize`); it is the only branch that forms a `Nat`.
* (c) **Values** (`A.values[k]`, `x.values[k]`): `Tensor.getImpl` at `Fin`, one `ureadFloat` at a `USize`
  offset; no `Nat.` call, no dispatch.
* (d) **Kernels that use a stored entry as a position**: `Tensor.gather` through a `LookupMap`, `LookupMap.comp`, the scalar,
  dense-matrix and block products in both forms, the diagonal, the symmetry fold, the `toDense` of a `CooTensor`
  and of a `SparseVector`, and `SparseVector.axpy`. Each kernel reads the stored word and converts it with
  `UInt32.toUSize`/`UInt64.toUSize` (`IndexInteger.toUSize`). No declaration of the family other than the cold
  formula (a declaration whose name contains `Formula`, which reads the entries as `Nat`s by definition) has
  `UInt32.toNat` or `UInt64.toNat`. The family is asserted to contain the 64-bit kernel (`ureadUInt64`), so the
  check is not vacuous. The other properties of these kernels (dispatch shape, loops on the hot path) are those of
  their own IR tests (`GatherIR`, `LookupMapIR`, `SparseProductIR`, `BlockProductIR`, `SparseDiagonalIR`,
  `SparseSymmetryIR`, `CooTensorIR`, `SparseVectorIR`).
* (e) **Element access** (`A[i, j]`, `v[i]`, through `SparseMatrix.getImpl` by rows and by columns,
  `SparseVector.getImpl`): `A[i, j]` of a CSR matrix at `Fin` indices and with the product row index
  `Fin a × Fin b`, of a CSC matrix, and `v[i]` of a sparse vector. The code each probe runs (its call graph:
  the compiler shares a specialised kernel between probes with the same instances, so a probe's name family
  does not hold it) passes the hot-path preset and has no `UInt32.toNat`, `UInt64.toNat`, `USize.toNat`,
  `Option.some`, closure or `findSorted`: the indices go through `IndexType.toUSize` (the product's in `USize`
  arithmetic, `USize.mul`, `USize.add`), the search is a bisection on `USize` positions over the unboxed
  32- and 64-bit words, the value one `ureadFloat`. There is one specialised kernel per pair of storages
  (nine for a matrix, three for a vector), and the probe itself has no `inc`/`dec`. The one exemption is
  the size test on the inner dimension (`fitsUSize`): one `Nat.decLe` in the probe, of the dimension and a
  closed constant (the largest scalar `Nat`, computed once), a comparison of two scalars that reaches no
  big-number call; the sizes of the arrays are tested by `fitsWord`, which leaves no code. Its cold branch
  (`getCold`, the `Nat` search for a dimension of `2 ^ 63` or more) is outside the checks.
* (e) **A `for_all` loop** summing `A[i, j] * x[j]` over `i, j`. Its loop copies are found as in `IdxIR` (d)
  (the specialised `foldRcoNativeCore`). The inner loop on the machine counter, the one that reads `A[i, j]`,
  passes the hot-path preset with the dimension test as the one exemption, and its only reference counting
  is the `dec` of the loop counter as a `Nat` (`UInt64.toNat` of the counter, the `Fin` index; a dense loop
  that reads only `x[j]` has the same `dec`, so "no `inc`/`dec` at all" cannot hold for a `Fin` loop). In
  every loop copy (the outer loop and the `Nat` tails for bounds of `2 ^ 63` or more included), no `inc`/`dec`
  is on the matrix: on an `obj` parameter or on a value projected from one, and the matrix is a borrowed
  parameter (`@& obj`). This is the check that the matrix is not reference-counted inside the loop.

The width of the indices is a run-time tag, so each probe covers the storages 32 and 64. There are no
`Idx32`/`Idx64` probes: no sparse type has an `UntypedIndex` instance, so `A[i, j]` and `v[i]` take only their
own index types.
-/

namespace NumLean.Tests.SparseAccessIR

open NumLean NumLean.CodegenCheck

/-! The names are chosen so that none is a substring of another: the family of a declaration is found by
name. -/

/-! ### (a) Entries as values -/

/-- `x[i]` of an `IndexArray`. -/
@[noinline] def idxArrayEntry {n : Nat} (x : @& IndexArray n) (i : Fin n) : Nat := x[i]

/-- `A.pointers.table[o]` of a CSR matrix. -/
@[noinline] def csrPointerEntry {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (o : Fin (m + 1)) :
    Nat :=
  A.pointers.table[o]

/-- `A.indices.table[k]` of a CSR matrix. -/
@[noinline] def csrIndexEntry {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (k : Fin A.nnz) : Nat :=
  A.indices.table[k]

/-- `A.pointers.table[o]` of a CSC matrix. -/
@[noinline] def cscPointerEntry {m n : Nat} (A : @& CscMatrix Float64 (Fin m) (Fin n)) (o : Fin (n + 1)) :
    Nat :=
  A.pointers.table[o]

/-- `A.indices.table[k]` of a CSC matrix. -/
@[noinline] def cscIndexEntry {m n : Nat} (A : @& CscMatrix Float64 (Fin m) (Fin n)) (k : Fin A.nnz) : Nat :=
  A.indices.table[k]

/-- `x.indices.table[k]` of a `CooTensor`. -/
@[noinline] def cooIndexEntry {n : Nat} (x : @& CooTensor Float64 (Fin n)) (k : Fin x.nnz) : Nat :=
  x.indices.table[k]

/-- The probes of (a). -/
meta def valueProbes : List Lean.Name :=
  [``idxArrayEntry, ``csrPointerEntry, ``csrIndexEntry, ``cscPointerEntry, ``cscIndexEntry, ``cooIndexEntry]

run_meta do
  for d in valueProbes do
    assertHotPath d
    assertIRHas d ["NumLean.Bytes.ureadUInt32", "NumLean.Bytes.ureadUInt64", "UInt32.toNat", "UInt64.toNat"]
      (family := true)
    assertIRLacks d ["Nat.", "Option.some", "app ", "pap "] (family := true) (boxed := false)

/-! ### (b) Entries as positions -/

/-- `IndexArray.Internal.uentry`: entry `i` as a `USize`. -/
@[noinline] def idxArrayWord {n : Nat} (x : @& IndexArray n) (i : USize) (hi : i.toNat < n) : USize :=
  IndexArray.Internal.uentry x i hi

/-- The pointer `o` of a CSR matrix as a `USize`. -/
@[noinline] def csrPointerWord {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (o : USize)
    (ho : o.toNat < m + 1) : USize :=
  IndexArray.Internal.uentry A.pointers.table o ho

/-- The column index `k` of a CSR matrix as a `USize`. -/
@[noinline] def csrIndexWord {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (k : USize)
    (hk : k.toNat < A.nnz) : USize :=
  IndexArray.Internal.uentry A.indices.table k hk

/-- The position `k` of a `CooTensor` as a `USize`. -/
@[noinline] def cooIndexWord {n : Nat} (x : @& CooTensor Float64 (Fin n)) (k : USize) (hk : k.toNat < x.nnz) :
    USize :=
  IndexArray.Internal.uentry x.indices.table k hk

/-- The start of the row `o` of a CSR matrix. -/
@[noinline] def csrStartWord {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (o : USize)
    (ho : o.toNat < m) : USize :=
  CompressedPattern.Internal.ustart A.pattern o ho

/-- The end of the row `o` of a CSR matrix. -/
@[noinline] def csrStopWord {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (o : USize)
    (ho : o.toNat < m) : USize :=
  CompressedPattern.Internal.ustop A.pattern o ho

/-- The start of the column `o` of a CSC matrix. -/
@[noinline] def cscStartWord {m n : Nat} (A : @& CscMatrix Float64 (Fin m) (Fin n)) (o : USize)
    (ho : o.toNat < n) : USize :=
  CompressedPattern.Internal.ustart A.pattern o ho

/-- The end of the column `o` of a CSC matrix. -/
@[noinline] def cscStopWord {m n : Nat} (A : @& CscMatrix Float64 (Fin m) (Fin n)) (o : USize)
    (ho : o.toNat < n) : USize :=
  CompressedPattern.Internal.ustop A.pattern o ho

/-- The probes of (b). -/
meta def wordProbes : List Lean.Name :=
  [``idxArrayWord, ``csrPointerWord, ``csrIndexWord, ``cooIndexWord, ``csrStartWord, ``csrStopWord,
    ``cscStartWord, ``cscStopWord]

run_meta do
  for d in wordProbes do
    assertHotPath d
    assertIRHas d ["NumLean.Bytes.ureadUInt32", "NumLean.Bytes.ureadUInt64", "UInt32.toUSize", "UInt64.toUSize"]
      (family := true)
    assertIRLacks d ["UInt32.toNat", "UInt64.toNat", "USize.toNat", "Nat.", "Option.some", "app ", "pap "]
      (family := true) (boxed := false)
  -- one `case` on the storage per read
  for d in wordProbes do
    let cases ← countIn d "NumLean.IndexArray.Storage.u64 →"
    unless cases == 1 do throwError "{d}: expected one branch on the 64-bit storage, found {cases}"
  -- `o + 1` of the end of a segment is one machine addition
  for d in [``csrStopWord, ``cscStopWord] do
    assertIRHas d ["USize.add"] (family := true)

/-! ### (c) Values -/

/-- `A.values[k]` of a CSR matrix. -/
@[noinline] def csrValueEntry {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (k : Fin A.nnz) :
    Float64 :=
  A.values[k]

/-- `x.values[k]` of a `CooTensor`. -/
@[noinline] def cooValueEntry {n : Nat} (x : @& CooTensor Float64 (Fin n)) (k : Fin x.nnz) : Float64 :=
  x.values[k]

run_meta do
  for d in [``csrValueEntry, ``cooValueEntry] do
    assertHotPath d
    assertIRHas d ["NumLean.Bytes.ureadFloat"] (family := true)
    assertIRLacks d ["Nat.", "UInt64.toNat", "Option.some", "IndexArray.Storage"] (family := true)
      (boxed := false)

/-! ### (d) Kernels that use a stored entry as a position -/

/-- `Tensor.gather` through a `LookupMap`. -/
@[noinline] def gatherProbe (xs : Tensor Float64 (Fin 100)) (map : Tensor.LookupMap 50 100) :
    Tensor Float64 (Fin 50) :=
  xs.gather map

/-- The loop that `gatherProbe` calls, `Loops64.copyGather`: the same body, compiled in this module. -/
@[noinline] def gatherLoop {m n width : Nat} (xs : Tensor Float64 (Fin (n * width))) (map : Tensor.LookupMap m n) :
    Tensor Float64 (Fin (m * width)) :=
  ArrayType.copyGather xs map

/-- The table of `LookupMap.comp`: the composition kernel on the two tables. `LookupMap.comp` has no instance
argument, so it is compiled once and a probe that calls it holds only the call; the probe calls the kernel that
is its table, as `LookupMap.comp` does. -/
@[noinline] def compProbe (outer : Tensor.LookupMap 100 200) (inner : Tensor.LookupMap 50 100) :
    IndexArray 50 :=
  Tensor.LookupMap.Internal.comp outer.table inner.table inner.bounded

/-- The row product `A *ᵥ x` of a CSR matrix. -/
@[noinline] def rowVecProbe (A : CsrMatrix Float64 (Fin 30) (Fin 40)) (x : Tensor Float64 (Fin 40)) :
    Tensor Float64 (Fin 30) :=
  A.matVecMul x

/-- The scatter product `A *ᵥ x` of a CSC matrix. -/
@[noinline] def colVecProbe (A : CscMatrix Float64 (Fin 30) (Fin 40)) (x : Tensor Float64 (Fin 40)) :
    Tensor Float64 (Fin 30) :=
  A.matVecMul x

/-- The row product with a dense matrix. -/
@[noinline] def rowMatProbe (L : CompressedLayout Float64 10 20) (B : Tensor Float64 (Fin (20 * 3))) :
    Tensor Float64 (Fin (10 * 3)) :=
  Tensor.Ragged.Internal.segmentGatherRowsDot L.pattern.pointers L.values L.pattern.indices B

/-- The scatter product with a dense matrix. -/
@[noinline] def colMatProbe (L : CompressedLayout Float64 10 20) (B : Tensor Float64 (Fin (10 * 3))) :
    Tensor Float64 (Fin (20 * 3)) :=
  Tensor.Ragged.Internal.scatterAddScaledRows L.pattern.pointers L.values L.pattern.indices B
    (Tensor.replicate 0)

/-- The row block product. -/
@[noinline] def blockRowProbe (L : CompressedLayout (SmallTensor Float64 h(3, 3)) 10 30)
    (x : Tensor (SmallTensor Float64 h(3)) (Fin 30)) : Tensor (SmallTensor Float64 h(3)) (Fin 10) :=
  Tensor.Ragged.Internal.segmentGatherBlockMatVec L.toRagged L.pattern.indices x

/-- The scatter block product. -/
@[noinline] def blockColProbe (L : CompressedLayout (SmallTensor Float64 h(3, 3)) 10 30)
    (x : Tensor (SmallTensor Float64 h(3)) (Fin 10)) : Tensor (SmallTensor Float64 h(3)) (Fin 30) :=
  Tensor.Ragged.Internal.scatterAddBlockMatVec L.toRagged L.pattern.indices x (Tensor.replicate 0)

/-- The diagonal of a CSR matrix (the segment search on `USize`). -/
@[noinline] def diagProbe (A : CsrMatrix Float64 (Fin 20) (Fin 20)) : Tensor Float64 (Fin 20) := A.diagonal

/-- The symmetry test of a CSR matrix (the mirrored read). -/
@[noinline] def symProbe (A : CsrMatrix Float64 (Fin 20) (Fin 20)) : Bool := A.isSymmetric

/-- The scatter-add of a `CooTensor` into zeros. -/
@[noinline] def cooDenseProbe (x : CooTensor Float64 (Fin 100)) : Tensor Float64 (Fin 100) := x.toDense

/-- The scatter of a `SparseVector` into zeros. -/
@[noinline] def svDenseProbe (x : SparseVector Float64 (Fin 100)) : Tensor Float64 (Fin 100) := x.toDense

/-- `y + a • x` for a sparse `x`. -/
@[noinline] def svAxpyProbe (a : Float64) (x : SparseVector Float64 (Fin 100)) (y : Tensor Float64 (Fin 100)) :
    Tensor Float64 (Fin 100) :=
  x.axpy a y

/-- The declarations of the family of `decl` outside its cold formula that convert a stored word to a `Nat`. -/
meta def natReadsOutsideFormula (decl : Lean.Name) : Lean.CoreM (Array Lean.Name) := do
  let ds ← irDeclsOfFamily decl (boxed := false) (closed := false)
  return (ds.filter fun d =>
    let t := toString (Lean.format d)
    !containsStr d.name.toString "Formula" &&
      (containsStr t "UInt32.toNat" || containsStr t "UInt64.toNat")).map (·.name)

run_meta do
  -- the gather is a loop of the library, compiled once for the scalar
  assertIRHas ``gatherProbe ["Loops64.copyGather"]
  let positionKernels := [``gatherLoop, ``rowVecProbe, ``colVecProbe, ``rowMatProbe, ``colMatProbe,
    ``blockRowProbe, ``blockColProbe, ``diagProbe, ``symProbe, ``cooDenseProbe, ``svDenseProbe, ``svAxpyProbe]
  for d in positionKernels ++ [``compProbe] do
    assertIRHas d ["NumLean.Bytes.ureadUInt64"] (family := true)
    let bad ← natReadsOutsideFormula d
    unless bad.isEmpty do
      throwError "{d}: a stored word is converted to a Nat outside the cold formula, in {bad}"
  -- the entry used as a position is the word converted to a `USize`
  for d in positionKernels do
    assertIRHas d ["UInt64.toUSize"] (family := true)

/-! ### (e) Element access `A[i, j]` and `v[i]` -/

/-- `A[i, j]` of a CSR matrix at `Fin` indices. -/
@[noinline] def csrGetFin {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (i : Fin m) (j : Fin n) :
    Float64 :=
  A[(i, j)]

/-- `A[i, j]` of a CSR matrix whose rows are the product `Fin a × Fin b`. -/
@[noinline] def csrGetProd {a b n : Nat} (A : @& CsrMatrix Float64 (Fin a × Fin b) (Fin n))
    (i : Fin a × Fin b) (j : Fin n) : Float64 :=
  A[(i, j)]

/-- `A[i, j]` of a CSC matrix at `Fin` indices. -/
@[noinline] def cscGetFin {m n : Nat} (A : @& CscMatrix Float64 (Fin m) (Fin n)) (i : Fin m) (j : Fin n) :
    Float64 :=
  A[(i, j)]

/-- `v[i]` of a sparse vector. -/
@[noinline] def svGetFin {n : Nat} (v : @& SparseVector Float64 (Fin n)) (i : Fin n) : Float64 := v[i]

set_option backward.do.legacy false in
/-- The sum of `A[i, j] * x[j]` over all `i, j`, by element access in a `for_all` loop. -/
@[noinline] def csrLoopSum {m n : Nat} (A : @& CsrMatrix Float64 (Fin m) (Fin n)) (x : @& Float64^[n]) :
    Float64 :=
  Id.run do
    let mut s : Float64 := 0
    for_all (i : Fin m) in 0...m do
      for_all (j : Fin n) in 0...n do
        s := s + A[(i, j)] * x[j]
    return s

/-- The IR declarations of this module that `decl` reaches through calls (itself included), without the `_boxed`
wrappers and the `_closed_` constants, and not through the cold branch `getCold` (which is included, not
followed). The compiler shares a specialised copy between callers with the same
instances, so the kernels that a probe runs may be named after another probe: the name family of a probe does
not hold them, its call graph does. -/
meta partial def reachableDecls (decl : Lean.Name) : Lean.CoreM (Array Lean.IR.Decl) := do
  let env ← Lean.getEnv
  let mods := (Lean.IR.getDecls env).filter fun d =>
    !d.name.toString.endsWith "._boxed" && !containsStr d.name.toString "_closed_"
  let some main := Lean.IR.findEnvDecl env decl | throwError "no IR for {decl}"
  let tokens (d : Lean.IR.Decl) : List String :=
    (((toString (Lean.format d)).replace "\n" " ").replace ";" " ").splitOn " "
  let rec go (todo : List Lean.IR.Decl) (seen : Array Lean.IR.Decl) : Array Lean.IR.Decl :=
    match todo with
    | [] => seen
    | d :: rest =>
      -- the cold branch is not followed: what it calls is the `Nat` search
      let ts := if containsStr d.name.toString "getCold" then [] else tokens d
      let new := mods.filter fun e =>
        ts.contains e.name.toString && !seen.any (·.name == e.name) && !rest.any (·.name == e.name)
      go (rest ++ new) (seen.push d)
  return go [main] #[]

/-- The probes of (e) that read one entry, with the number of kernels of each (one per pair of storages of
the pointers and the indices, one per storage of the positions). -/
meta def accessProbes : List (Lean.Name × Nat) :=
  [(``csrGetFin, 9), (``csrGetProd, 9), (``cscGetFin, 9), (``svGetFin, 3)]

/-- The exemption of (e): the size test on the inner dimension (`fitsUSize`), one `Nat.decLe` of two scalars. -/
meta def dimTest : List String := ["Nat.decLe"]

/-- The name of a declaration of a family without its `_redArg` suffix: a kernel and its `_redArg` copy are
one kernel. -/
meta def baseName (d : Lean.Name) : String :=
  (d.toString.splitOn "._redArg").head!

/-- The lines of an IR text, trimmed. -/
meta def irLines (t : String) : List String :=
  (t.splitOn "\n").map fun l => l.trimAscii.toString

/-- The variable bound by an IR line `let x_N : T := …;`. -/
meta def boundVar (l : String) : Option String :=
  if l.startsWith "let " then (l.splitOn " ").drop 1 |>.head? else none

/-- The variable of an `inc`/`dec` line (`inc x_N;`, `inc x_N 2;`). -/
meta def countedVar (l : String) : Option String :=
  if l.startsWith "inc " || l.startsWith "dec " then
    ((l.splitOn " ").drop 1 |>.head?).map fun v => (v.splitOn ";").head!
  else none

/-- The `Nat.decLe` of the dimension test compares with a variable bound to a closed constant (the bound of
`fitsUSize`, computed once at initialisation), so it is one comparison of scalars. -/
meta def dimTestOnConstant (t : String) : Bool :=
  let lines := irLines t
  lines.any fun l =>
    containsStr l ":= Nat.decLe " &&
      match ((l.splitOn " ").getLast?).map fun v => (v.splitOn ";").head! with
      | some c => lines.any fun m => boundVar m == some c && containsStr m "._closed_"
      | none => false

/-- The `inc`/`dec` lines of a declaration on the matrix: on a parameter of the declaration of type `obj`
(the matrix is the one such parameter of the loops; the counters, bounds and the dense vector are `tobj` or
unboxed) or on a value projected out of an object (the arrays of the matrix; the loops project nothing
else). -/
meta def countedMatrix (t : String) : List String :=
  let lines := irLines t
  let header := lines.head!
  let params := ((header.splitOn "(").drop 1).filterMap fun q =>
    if containsStr q ": @& obj)" || containsStr q ": obj)" then (q.splitOn " :").head? else none
  let projected := lines.filterMap fun l => if containsStr l ":= proj[" then boundVar l else none
  lines.filter fun l =>
    match countedVar l with
    | some v => params.contains v || projected.contains v
    | none => false

/-- The `inc`/`dec` lines of a declaration that are not on the loop counter as a `Nat` (a variable bound by
`UInt64.toNat`, the `Fin` index of the loop, a scalar at run time). -/
meta def countedNotIndex (t : String) : List String :=
  let lines := irLines t
  let indexVars := lines.filterMap fun l =>
    if containsStr l ": tobj := UInt64.toNat " then boundVar l else none
  lines.filter fun l =>
    match countedVar l with
    | some v => !indexVars.contains v
    | none => false

run_meta do
  for (d, kernels) in accessProbes do
    let ds ← reachableDecls d
    -- the hot path, with the dimension test as the one exemption; the copy of the cold branch (`getCold`, the
    -- `Nat` search where the test fails) is out of it
    unless ds.any (containsStr ·.name.toString "getCold") do throwError "{d}: no cold branch"
    let hot := ds.filter fun c => !containsStr c.name.toString "getCold"
    let mut hotIR := ""
    for c in hot do
      assertHotPath c.name (allow := dimTest) (family := false)
      assertIRLacks c.name ["UInt32.toNat", "UInt64.toNat", "USize.toNat", "Option.some", "app ", "pap ",
        "findSorted"]
      hotIR := hotIR ++ toString (Lean.format c)
    -- the dimension test is one comparison in the probe, against a closed constant (the bound of `fitsUSize`)
    let tests ← countIn d "Nat.decLe" (family := false)
    unless tests == 1 do throwError "{d}: expected one dimension test, found {tests}"
    unless dimTestOnConstant (← irOf d) do
      throwError "{d}: the dimension test does not compare with a closed constant:\n{← irOf d}"
    -- machine-word search and read, at both widths
    for n in ["NumLean.Bytes.ureadUInt32", "NumLean.Bytes.ureadUInt64", "UInt32.toUSize", "UInt64.toUSize",
        "NumLean.Bytes.ureadFloat", "lowerBoundLoop"] do
      unless containsStr hotIR n do throwError "{d}: the code it runs lacks `{n}`"
    -- one kernel per storage (pair), each a specialised copy
    let ks := (ds.filter fun k => containsStr k.name.toString "getKernel" &&
      !containsStr k.name.toString "lowerBoundLoop").map (baseName ·.name)
    let distinct := ks.foldl (init := (#[] : Array String)) fun acc k => if acc.contains k then acc else acc.push k
    unless distinct.size == kernels do
      throwError "{d}: expected {kernels} kernels, found {distinct.size}: {distinct}"
    -- the probe reads its arguments: no reference counting in it
    assertIRLacks d ["inc ", "dec "] (boxed := false)
  -- the product row index is converted in `USize` (`IndexType.toUSize` of the product)
  assertIRHas ``csrGetProd ["USize.mul", "USize.add"]

run_meta do
  let decl := ``csrLoopSum
  let ds ← irDeclsOfFamily decl (boxed := false) (closed := false)
  -- the loop copies: the specialised `foldRcoNativeCore`
  let loops := ds.filter fun d => containsStr d.name.toString "foldRcoNativeCore"
  if loops.isEmpty then throwError "{decl}: no specialised foldRcoNativeCore in the family"
  -- the copies whose body reads `A[i, j]` on a machine-word counter: the inner loop of `j`
  let mut inner := #[]
  for d in loops do
    let t := toString (Lean.format d)
    if containsStr t "getInner" && containsStr t "UInt64.decLt" then inner := inner.push d
  if inner.isEmpty then throwError "{decl}: no machine-word loop that reads A[i, j]"
  for d in inner do
    let t := toString (Lean.format d)
    assertHotPath d.name (allow := dimTest) (family := false)
    assertIRLacks d.name ["Option.some", "UInt32.toNat", "IndexArray.Internal.findSorted"]
    let tests ← countIn d.name "Nat.decLe" (family := false)
    unless tests == 1 do throwError "{d.name}: expected one dimension test, found {tests}"
    unless dimTestOnConstant t do throwError "{d.name}: the dimension test is not on a closed constant"
    -- no reference counting at all, but for the loop counter as a `Nat`
    let bad := countedNotIndex t
    unless bad.isEmpty do throwError "{d.name}: reference counting in the loop: {bad}\n{t}"
  -- in every loop copy, the outer loop and the `Nat` tails included: the matrix is not counted
  for d in loops do
    let t := toString (Lean.format d)
    let bad := countedMatrix t
    unless bad.isEmpty do throwError "{d.name}: reference counting of the matrix in the loop: {bad}"
    unless containsStr (irLines t).head! "@& obj" do
      throwError "{d.name}: the matrix is not borrowed:\n{t}"

end NumLean.Tests.SparseAccessIR
