module

public import NumLean.Kernel.Host.Ops
public import NumLean.Kernel.Ops.Reduce
public import NumLean.Kernel.Ops.ReduceDense

/-!
# The reductions in the order of the host, with compiled launches

The operations of `Ops/Reduce.lean` with every launch replaced by the compiled launch, as `Host/Ops.lean`
does for the operations of `Ops/`.

`Host.ChunkCodes R` is the compiled code of the three kernels of `Lib/Reduce/Chunk.lean` at the scalar `R`
(`Host/Codes.lean`; `Host.chunkCodes32`, `Host.chunkCodes64` in `Host/Lib.lean` are the two values).

| `Ops/` | compiled form |
|---|---|
| `Ops.sumByChunks` | `Host.Ops.sumByChunks C` |
| `Ops.dotByChunks` | `Host.Ops.dotByChunks C` |

The matrix-vector product in the order of the host (`Ops.gemvRowsByChunks`, `gemvNewByChunks`, `gemvByChunks`) is compiled in
`Host/GemvMat.lean` (`Host.Ops.gemvRowsByChunksMat`, `gemvNewByChunks`, `gemvByChunks`), over the kernel `gemvChunkN4` of these codes.

**The integers of a launch are computed once** (`Host.axesIntsArr`): the normalised axes of the layouts are
computed once per call and the integers of the launch are read from an array. `Layout.ints1` and `Ops.dotInts`,
with which the operations of `Ops/` are written, are functions that normalise the axes and build a list at every
call, and a launch calls them once per integer.

**The launches run the C with 64-bit integers** also when the integers of the launch fit 32 bits
(`Host.Compiled.runAt`, `Verdict.to64`): from that text the C compiler makes the `16` loads of a block of
consecutive entries vector loads; in the text with 32-bit integers the index arithmetic wraps at 32 bits, which
hides that the entries are consecutive, and the loads stay scalar (measured: the sum of `10^5` entries of `Float32`
in 25 us against 2.5 us).

Each is equal to the operation it copies, through any instance of `KernelOps R`
(`Host.Ops.Lemmas.sumByChunks_eq`, … in `Host/ReduceFastLemmas.lean`), so every theorem about the operation holds for it.

There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor NumLean.KernelLang.Ops

/-- **The integers of `Axes.axesInts`, as an array**: `Axes.axesInts dims tail j` is the entry `j` of it, and `0`
beyond (`Host.Lemmas.getD_axesIntsArr`). A launch reads its integers from the array, which is built once; a call
of `Axes.axesInts` builds its list again, and a launch calls it once per integer. -/
def axesIntsArr (dims : List Nat) (tail : List Int) : Array Int :=
  (((List.range dims.length).map fun k => ((axisStride dims dims.length k : Nat) : Int)) ++
    ((dims.map fun d => ((d : Nat) : Int)) ++ tail)).toArray

namespace Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

variable {q : Rank} {shape : Shape q}

/-- The launch of `sumByChunks` on the normalised axes `ax` of the layout (`Layout.axes1`), computed once. A function of
its own (`@[noinline]`): the launch on the operands of `Host.Ops.sumByChunksP` keeps it off its hot path. -/
@[noinline] def sumByChunksAxes (C : ChunkCodes R) {n : Nat} (xs : R^[n]) (N : Nat) (off : Int) (ax : List (Nat × List Int))
    (zero1 : R^[1]) : R^[1] :=
  let a := axesIntsArr (ax.map (·.1)) (off :: Axes.strides ax 0)
  C.sumChunkN4.run (ax.map (·.1)).length ((N : Int), Env.ints (fun j => a.getD j 0) _)
    (AnyBuf.ofTensor xs, ()) [1] zero1 (Reduce.Lemmas.sumChunkN_independent 4 _ _ _ _ 1 1)

/-- The launch of `dotByChunks` on the normalised axes `ax` of the two layouts (`Layout.axes2`), computed once. A function
of its own (`@[noinline]`, as `sumByChunksAxes`). -/
@[noinline] def dotByChunksAxes (C : ChunkCodes R) {n m : Nat} (xs : R^[n]) (ys : R^[m]) (N : Nat) (offx offy : Int)
    (ax : List (Nat × List Int)) (zero1 : R^[1]) : R^[1] :=
  let a := axesIntsArr (ax.map (·.1)) (offx :: Axes.strides ax 0 ++ offy :: Axes.strides ax 1)
  C.dotChunkN4.run (ax.map (·.1)).length ((N : Int), Env.ints (fun j => a.getD j 0) _)
    (AnyBuf.ofTensor xs, (AnyBuf.ofTensor ys, ())) [1] zero1 (Reduce.Lemmas.dotChunkN_independent 4 _ _ _ _ _ 1 1)

/-- `Ops.sumByChunks` with the compiled launch: **the sum of the entries of a layout of any shape, in the order of the
host**. -/
def sumByChunks (C : ChunkCodes R) {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) : R^[1] :=
  sumByChunksAxes C xs shape.numel (Layout.offZ xmap) (Layout.axes1 xmap) (Tensor.replicate 0)

/-- `Ops.dotByChunks` with the compiled launch: **the dot product of the entries of two layouts of any shape, in the
order of the host**. -/
def dotByChunks (C : ChunkCodes R) {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) : R^[1] :=
  dotByChunksAxes C xs ys shape.numel (Layout.offZ xmap) (Layout.offZ ymap) (Layout.axes2 xmap ymap) (Tensor.replicate 0)

/-- `Ops.sumByChunksDenseMat` with the compiled launches. -/
def sumByChunksDenseMat (C : ChunkCodes R) {shape : Shape (.prod .leaf .leaf)} {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) : R^[1] :=
  match shape, xmap with
  | .prod (.leaf _) (.leaf _), xmap =>
    if h : Layout.colDense xmap = true then sumByChunks C xs (Layout.denseRange xmap h) else sumByChunks C xs xmap

/-- `Ops.sumByChunksDense` with the compiled launches: **the sum of the entries of a layout, in the order of the host**; a
matrix stored by columns as the contiguous range it selects. -/
def sumByChunksDense (C : ChunkCodes R) {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) : R^[1] :=
  match q, shape, xmap with
  | .prod .leaf .leaf, _, xmap => sumByChunksDenseMat C xs xmap
  | _, _, xmap => sumByChunks C xs xmap

/-- `Ops.dotByChunksDenseMat` with the compiled launches. -/
def dotByChunksDenseMat (C : ChunkCodes R) {shape : Shape (.prod .leaf .leaf)} {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n))
    (ys : R^[m]) (ymap : Layout shape h(m)) : R^[1] :=
  match shape, xmap, ymap with
  | .prod (.leaf _) (.leaf _), xmap, ymap =>
    if h : Layout.colDense xmap = true ∧ Layout.colDense ymap = true then
      dotByChunks C xs (Layout.denseRange xmap h.1) ys (Layout.denseRange ymap h.2)
    else dotByChunks C xs xmap ys ymap

/-- `Ops.dotByChunksDense` with the compiled launches: **the dot product of the entries of two layouts, in the order of the
host**; two matrices stored by columns as the contiguous ranges they select. -/
def dotByChunksDense (C : ChunkCodes R) {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n))
    (ys : R^[m]) (ymap : Layout shape h(m)) : R^[1] :=
  match q, shape, xmap, ymap with
  | .prod .leaf .leaf, _, xmap, ymap => dotByChunksDenseMat C xs xmap ys ymap
  | _, _, xmap, ymap => dotByChunks C xs xmap ys ymap

end Ops

end NumLean.KernelLang.Host
