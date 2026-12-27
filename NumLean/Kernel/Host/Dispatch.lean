/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.TensorAlgebra
public import NumLean.Kernel.Run.Layout
public import NumLean.Kernel.Ops.ReduceDense
public import NumLean.Kernel.Ops.Gemv
public import NumLean.Kernel.Host.Tuning
public import NumLean.Kernel.Host.Team

/-!
# The dispatch of the host: which of two `TensorRingOps` a call runs

A launch of a compiled kernel has a fixed cost (the test of the launch, the call of the C: some tens of
nanoseconds), and NumLean's generic loop over four entries takes two. So the `TensorRingOps` of a float scalar on
the host is **a dispatch on the size of the problem** between NumLean's loops and the compiled kernels, driven by
the tuning table of the run (`Host.Tuning.current`, `Host/Tuning.lean`):

* `Host.Choice`: one decision per method, a function of the shapes and of the layouts of a call (they are
  arguments of the method);
* `Host.Choice.ofTable t tile`: **the decisions of a tuning table** `t` for the real scalars (`tile i j`: a matrix
  `i x j` has room for a compiled tile of the matrix product): the variant of the table
  for the method, **the class of the layouts** (`Host.Tuning.Cls`: one axis or several, consecutive memory or
  not) and **the work** of the call. **The work is compared first** with the floor of the method (for a shape of
  one axis: one comparison of machine words), and below it the generic loop runs without a look at the layouts.
  From it on the layouts are classified by a walk over their strides that builds nothing (`Layout.isRowMajor`,
  `Layout.plain`, `Run/Layout.lean`);
* `Host.Choice.ofFloors t`: the decisions by the size of a call only (the floor of every method), for the
  complex scalars;
* `Host.tensorRingOpsDispatch ch small big : TensorRingOps Rs R`: every method is
  `if decision then small.method … else big.method …`, for any scalar and storage;
* `Host.leafSplit ops`: `ops` with every operation on vectors split on the shape of the call (it is `ops`).

Any decisions give a lawful dispatch of two lawful structures (`Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`,
`Host/DispatchLemmas.lean`), so the tables may be any value. The dispatches of the scalars are in
`Host/Auto.lean` (real) and `Host/Complex/Auto.lean` (complex).
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor

/-- **Which of two implementations a call runs**, one decision per method of `TensorRingOps`, from the shapes and
the layouts of the call: `true` runs the first (`small`) of `Host.tensorRingOpsDispatch`. Any decisions give a
lawful structure (`Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`); `Host.Choice.ofTable` are the ones of
the host. -/
structure Choice where
  /-- `tensorSum`. -/
  sum : {r : Rank} → {n : Nat} → {shape : Shape r} → Layout shape h(n) → Bool
  /-- `tensorAxpy`. -/
  axpy : {r : Rank} → {m n : Nat} → {shape : Shape r} → Layout shape h(n) → Layout shape h(m) → Bool
  /-- `tensorAxpySelf`. -/
  axpySelf : {r : Rank} → {n : Nat} → {shape : Shape r} → Layout shape h(n) → Layout shape h(n) → Bool
  /-- `tensorScal`. -/
  scal : {r : Rank} → {n : Nat} → {shape : Shape r} → Layout shape h(n) → Bool
  /-- `tensorDot`. -/
  dot : {r : Rank} → {m n : Nat} → {shape : Shape r} → Layout shape h(n) → Layout shape h(m) → Bool
  /-- `tensorMul`. -/
  mul : {r : Rank} → {m n : Nat} → {shape : Shape r} → Layout shape h(n) → Layout shape h(m) → Bool
  /-- `tensorGemv`. -/
  gemv : {an xn yn : Nat} → {ra rc : Rank} → {rows : Shape ra} → {cols : Shape rc} →
    Layout (.prod rows cols) h(an) → Layout cols h(xn) → Layout rows h(yn) → Bool
  /-- `tensorGer`. -/
  ger : {an xn yn : Nat} → {rr rc : Rank} → {rows : Shape rr} → {cols : Shape rc} →
    Layout rows h(xn) → Layout cols h(yn) → Layout (.prod rows cols) h(an) → Bool
  /-- `tensorGemm`. -/
  gemm : {an bn cn : Nat} → {rb ri rj rk : Rank} → {bs : Shape rb} → {is : Shape ri} → {js : Shape rj} →
    {ks : Shape rk} → Layout (.prod bs (.prod is ks)) h(an) → Layout (.prod bs (.prod ks js)) h(bn) →
    Layout (.prod bs (.prod is js)) h(cn) → Bool
  /-- `tensorGemvNew`. -/
  gemvNew : {an xn : Nat} → {ra rc : Rank} → {rows : Shape ra} → {cols : Shape rc} →
    Layout (.prod rows cols) h(an) → Layout cols h(xn) → Bool
  /-- `tensorGemmNew`. -/
  gemmNew : {an bn : Nat} → {rb ri rj rk : Rank} → {bs : Shape rb} → {is : Shape ri} → {js : Shape rj} →
    {ks : Shape rk} → Layout (.prod bs (.prod is ks)) h(an) → Layout (.prod bs (.prod ks js)) h(bn) → Bool

/-- The class of the layouts of a call on the entries of a shape (`Host.Tuning.Cls`): one axis or several, and
whether every operand is consecutive memory (`rm ()`). -/
@[inline] def vecCls {r : Rank} (shape : Shape r) (rm : Unit → Bool) : Tuning.Cls :=
  match shape with
  | .leaf _ => if rm () then .fast else .strided
  | _ => if rm () then .many else .other

/-- **The decision of a call from a tuning table**: `true` (the generic loop) when the variant of the table for
the method `op`, the class `cls ()` and the work `work` is `0`. **The work is compared with the floor of the method
first**: below it the generic loop runs and the layouts are not looked at (`cls` is not called). -/
@[inline] def decideBy (t : Tuning.Table) (op : Tuning.Op) (work : Nat) (cls : Unit → Tuning.Cls) : Bool :=
  if t.below op work then true else t.generic op (cls ()) work

/-- **Whether an element-wise call of `work` entries may be worth several threads** by the schedule of the table (the
memory-bound end point of `axpy fast`, read as the entries per thread, `Host.teamWorth`): then the compiled kernel runs, whatever
the variant of the table for one thread (the generic loop runs on the calling thread only). It depends on the size of the call, not
on the threads of the process: the two branches round differently, and the bits of a result must not depend on the process. -/
@[inline] def parWorth (t : Tuning.Table) (work : Nat) : Bool :=
  teamWorth (t.schedOf .axpy .fast).memory work

/-- The decision of an operation on the entries of a shape (`Host.Tuning.Cls` has the classes). `par`: the
operation's compiled kernels run on several threads (`parWorth`). -/
@[inline] def vecSmall {r : Rank} (t : Tuning.Table) (op : Tuning.Op) (shape : Shape r) (rm : Unit → Bool)
    (par : Bool := false) : Bool :=
  let work := match shape with
    | .leaf e => e
    | s => s.numel
  if t.below op work then true
  else if par && parWorth t work then false
  else t.generic op (vecCls shape rm) work

/-- The decision of a matrix-vector product: the work is `rows * cols`; a matrix (`rows` and `cols` of one axis)
is of the class `fast` when the matrix and the vector are consecutive memory (`rm ()`), `strided` otherwise; other
shapes are `many` when the matrix is consecutive memory (`rmA ()`), `other` otherwise. Two kinds of matrices do not wait for the floor
of `op`, which is that of a square matrix: one stored by columns (`byCols ()`, `Ops.byCols`) is decided by the floor of `gemvByCols` alone,
and one of the class `fast` runs the compiled kernel when its rows are as long as the compiled dot product asks for (the floor of `dot`). -/
@[inline] def matSmall {rr rc : Rank} (t : Tuning.Table) (op : Tuning.Op) (rows : Shape rr) (cols : Shape rc)
    (byCols rm rmA : Unit → Bool) : Bool :=
  match rows, cols with
  | .leaf I, .leaf J =>
    if t.below op (I * J) && t.below .gemvByCols (I * J) && t.below .dot J then true
    else if byCols () then t.below .gemvByCols (I * J)
    else if !t.below .dot J && I != 0 && rm () then false
    else decideBy t op (I * J) fun _ => if rm () then .fast else .strided
  | rows, cols => decideBy t op (rows.numel * cols.numel) fun _ => if rmA () then .many else .other

/-- The decision of a matrix product: the work is `i * j * k`, the work of one matrix of the batch, of the class
`fast` when the operands are row-major from position `0` (`plain ()`: nothing is gathered) and `strided` otherwise.
**A batch of matrices with room for a tile is decided as each of its matrices alone**: the batch and the products
of its matrices one by one run the same branch, so they have the same bits (the compiled tiles and the entries add
the terms of an entry in the same fused fold). **A batch of matrices without room for a tile** (`tile i j = false`,
`Ops.GemmTune.room`) runs the generic loop: its compiled path, `gemmBatch`, is 1.4–1.9 times slower
than the generic loop for such batches (`docs/performance/host.md`, the layouts `batchj1`, `batchj4`, `batchi4`), so
such a batch and its matrices one by one (the entries above the threshold) may differ in their bits. -/
@[inline] def mulSmall {rb ri rj rk : Rank} (t : Tuning.Table) (tile : Nat → Nat → Bool) (op : Tuning.Op)
    (bs : Shape rb) (is : Shape ri) (js : Shape rj) (ks : Shape rk) (plain : Unit → Bool) : Bool :=
  if bs.numel != 1 && !tile is.numel js.numel then true
  else decideBy t op (is.numel * js.numel * ks.numel) fun _ => if plain () then .fast else .strided

/-- **The decisions of a tuning table** (`Host.Tuning.Table`, whose `Cls` documents the classes of every
method). Every decision is lawful (`Host.Lemmas.lawfulRoundingTensorRingOpsDispatch`), so the table may be any
value: `Host.Tuning.current` is fixed when NumLean is built (`Kernel/Host/Tuning/Built.lean`). -/
@[inline] def Choice.ofTable (t : Tuning.Table) (tile : Nat → Nat → Bool) : Choice where
  sum {_ _ shape} xmap := vecSmall t .sum shape fun _ => Layout.isRowMajor xmap || Layout.isColDense xmap
  axpy {_ _ _ shape} xmap ymap :=
    vecSmall t .axpy shape (fun _ => Layout.isRowMajor xmap && Layout.isRowMajor ymap) (par := true)
  axpySelf {_ _ shape} src dst :=
    vecSmall t .axpySelf shape (fun _ => Layout.isRowMajor src && Layout.isRowMajor dst) (par := true)
  scal {_ _ shape} xmap := vecSmall t .scal shape (fun _ => Layout.isRowMajor xmap) (par := true)
  dot {_ _ _ shape} xmap ymap := vecSmall t .dot shape fun _ =>
    (Layout.isRowMajor xmap && Layout.isRowMajor ymap) || (Layout.isColDense xmap && Layout.isColDense ymap)
  mul {_ _ _ shape} xmap ymap :=
    vecSmall t .mul shape (fun _ => Layout.isRowMajor xmap && Layout.isRowMajor ymap) (par := true)
  gemv {_ _ _ _ _ rows cols} amap xmap _ :=
    matSmall t .gemv rows cols (fun _ => Ops.byCols amap) (fun _ => Layout.isRowMajor amap && Layout.isRowMajor xmap)
      fun _ => Layout.isRowMajor amap
  ger {_ _ _ _ _ rows cols} _ _ _ :=
    match rows, cols with
    | .leaf I, .leaf J => if parWorth t (I * J) then false else decideBy t .ger (I * J) fun _ => .fast
    | rows, cols =>
      if parWorth t (rows.numel * cols.numel) then false else decideBy t .ger (rows.numel * cols.numel) fun _ => .other
  gemm {_ _ _ _ _ _ _ bs is js ks} amap bmap cmap :=
    mulSmall t tile .gemm bs is js ks fun _ => Layout.plain amap && Layout.plain bmap && Layout.plain cmap
  gemvNew {_ _ _ _ rows cols} amap xmap :=
    matSmall t .gemvNew rows cols (fun _ => Ops.byCols amap) (fun _ => Layout.isRowMajor amap && Layout.isRowMajor xmap)
      fun _ => Layout.isRowMajor amap
  gemmNew {_ _ _ _ _ _ bs is js ks} amap bmap :=
    mulSmall t tile .gemmNew bs is js ks fun _ => Layout.plain amap && Layout.plain bmap

/-- **The decisions by the size of a call only**, from the floors `fs` of a tuning table (`Tuning.Table.floors`,
an array computed once): `true` (the first structure) when the work of the call is below the floor of its method
(`Host.Tuning.belowFloor`), whatever the layouts. The work is the
number of entries of the shape (`rows.numel * cols.numel` for a matrix-vector product and the rank-one update,
`batch * i * j * k` for a matrix product); a matrix product also needs `gemmCols` columns and a matrix-vector
product `gemvRows` rows for the second structure. The decisions of the complex scalars, whose two structures
compute the same bits (`Host.Cx.tensorRingOpsAuto32`, `Host/Complex/Auto.lean`). -/
@[inline] def Choice.ofFloors (fs : Array Nat) : Choice where
  sum {_ _ shape} _ := Tuning.belowFloor fs .sum shape.numel
  axpy {_ _ _ shape} _ _ := Tuning.belowFloor fs .axpy shape.numel
  axpySelf {_ _ shape} _ _ := Tuning.belowFloor fs .axpySelf shape.numel
  scal {_ _ shape} _ := Tuning.belowFloor fs .scal shape.numel
  dot {_ _ _ shape} _ _ := Tuning.belowFloor fs .dot shape.numel
  mul {_ _ _ shape} _ _ := Tuning.belowFloor fs .mul shape.numel
  gemv {_ _ _ _ _ rows cols} _ _ _ :=
    Tuning.belowFloor fs .gemv (rows.numel * cols.numel) || Tuning.belowFloor fs .gemvRows rows.numel
  ger {_ _ _ _ _ rows cols} _ _ _ := Tuning.belowFloor fs .ger (rows.numel * cols.numel)
  gemm {_ _ _ _ _ _ _ bs is js ks} _ _ _ :=
    Tuning.belowFloor fs .gemm (bs.numel * is.numel * js.numel * ks.numel) || Tuning.belowFloor fs .gemmCols js.numel
  gemvNew {_ _ _ _ rows cols} _ _ :=
    Tuning.belowFloor fs .gemvNew (rows.numel * cols.numel) || Tuning.belowFloor fs .gemvRows rows.numel
  gemmNew {_ _ _ _ _ _ bs is js ks} _ _ :=
    Tuning.belowFloor fs .gemmNew (bs.numel * is.numel * js.numel * ks.numel) || Tuning.belowFloor fs .gemmCols js.numel

/-- **A `TensorRingOps` that chooses between two by the shapes and the layouts of the call**: every method runs
`small` when the decision `ch` of the method is `true`, and `big` otherwise (see the module documentation). For
any scalar (real or complex) and any storage. Not an instance. -/
@[instance_reducible, inline] def tensorRingOpsDispatch {Rs R : Type} [RingOps R] [Star R] [ArrayType Rs R]
    [HasDefaultFlatRepr R Rs] (ch : Choice) (small big : TensorRingOps Rs R) : TensorRingOps Rs R where
  tensorSum xs xmap := if ch.sum xmap then small.tensorSum xs xmap else big.tensorSum xs xmap
  tensorAxpy a xs xmap ys ymap hymap :=
    if ch.axpy xmap ymap then small.tensorAxpy a xs xmap ys ymap hymap
    else big.tensorAxpy a xs xmap ys ymap hymap
  tensorAxpySelf a data srcMap dstMap hdst h :=
    if ch.axpySelf srcMap dstMap then small.tensorAxpySelf a data srcMap dstMap hdst h
    else big.tensorAxpySelf a data srcMap dstMap hdst h
  tensorScal a xs xmap hxmap :=
    if ch.scal xmap then small.tensorScal a xs xmap hxmap else big.tensorScal a xs xmap hxmap
  tensorDot xs xmap ys ymap :=
    if ch.dot xmap ymap then small.tensorDot xs xmap ys ymap else big.tensorDot xs xmap ys ymap
  tensorMul xs xmap ys ymap hymap :=
    if ch.mul xmap ymap then small.tensorMul xs xmap ys ymap hymap else big.tensorMul xs xmap ys ymap hymap
  tensorGemv conjA alpha beta A amap x xmap y ymap hymap :=
    if ch.gemv amap xmap ymap then small.tensorGemv conjA alpha beta A amap x xmap y ymap hymap
    else big.tensorGemv conjA alpha beta A amap x xmap y ymap hymap
  tensorGer alpha x xmap y ymap A amap hamap :=
    if ch.ger xmap ymap amap then small.tensorGer alpha x xmap y ymap A amap hamap
    else big.tensorGer alpha x xmap y ymap A amap hamap
  tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap :=
    if ch.gemm amap bmap cmap then small.tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap
    else big.tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap
  tensorGemvNew conjA alpha A amap x xmap :=
    if ch.gemvNew amap xmap then small.tensorGemvNew conjA alpha A amap x xmap
    else big.tensorGemvNew conjA alpha A amap x xmap
  tensorGemmNew conjA conjB alpha A amap B bmap :=
    if ch.gemmNew amap bmap then small.tensorGemmNew conjA conjB alpha A amap B bmap
    else big.tensorGemmNew conjA conjB alpha A amap B bmap

/-- **`ops` with every operation on vectors split on the shape of the call**: a shape of one axis and the others,
each case the method of `ops` (`Host.Lemmas.leafSplit_eq`: it is `ops`). Compiled code: inlined at a call whose
shape is not known when it is compiled, the case of one axis is compiled with the shape known, and so builds
nothing that only a shape of several axes needs (NumLean's loops otherwise build the closure of the walk over
the axes, the scalar boxed in it, before they look at the shape). -/
@[instance_reducible, inline] def leafSplit {Rs R : Type} [RingOps R] [Star R] [ArrayType Rs R]
    [HasDefaultFlatRepr R Rs] (ops : TensorRingOps Rs R) : TensorRingOps Rs R where
  tensorSum {r _ shape} xs xmap :=
    match r, shape, xmap with
    | _, .leaf _, xmap => ops.tensorSum xs xmap
    | _, _, xmap => ops.tensorSum xs xmap
  tensorAxpy {r _ _ shape} a xs xmap ys ymap hymap :=
    match r, shape, xmap, ymap, hymap with
    | _, .leaf _, xmap, ymap, hymap => ops.tensorAxpy a xs xmap ys ymap hymap
    | _, _, xmap, ymap, hymap => ops.tensorAxpy a xs xmap ys ymap hymap
  tensorAxpySelf {r _ shape} a data srcMap dstMap hdst h :=
    match r, shape, srcMap, dstMap, hdst, h with
    | _, .leaf _, srcMap, dstMap, hdst, h => ops.tensorAxpySelf a data srcMap dstMap hdst h
    | _, _, srcMap, dstMap, hdst, h => ops.tensorAxpySelf a data srcMap dstMap hdst h
  tensorScal {r _ shape} a xs xmap hxmap :=
    match r, shape, xmap, hxmap with
    | _, .leaf _, xmap, hxmap => ops.tensorScal a xs xmap hxmap
    | _, _, xmap, hxmap => ops.tensorScal a xs xmap hxmap
  tensorDot {r _ _ shape} xs xmap ys ymap :=
    match r, shape, xmap, ymap with
    | _, .leaf _, xmap, ymap => ops.tensorDot xs xmap ys ymap
    | _, _, xmap, ymap => ops.tensorDot xs xmap ys ymap
  tensorMul {r _ _ shape} xs xmap ys ymap hymap :=
    match r, shape, xmap, ymap, hymap with
    | _, .leaf _, xmap, ymap, hymap => ops.tensorMul xs xmap ys ymap hymap
    | _, _, xmap, ymap, hymap => ops.tensorMul xs xmap ys ymap hymap
  tensorGemv := ops.tensorGemv
  tensorGer := ops.tensorGer
  tensorGemm := ops.tensorGemm
  tensorGemvNew := ops.tensorGemvNew
  tensorGemmNew := ops.tensorGemmNew

end NumLean.KernelLang.Host
