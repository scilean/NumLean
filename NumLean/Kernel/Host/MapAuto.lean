module

public import NumLean.Kernel.Host.MapRun
public import NumLean.Kernel.Host.Ops
public import NumLean.Interface.Host.FloatTensorKernel

/-!
# The element-wise maps of `Float32` and `Float64`: the dispatch

`Host.tensorMapAuto`, `Host.tensorZipAuto`: **`TensorKernelOps.tensorMap` and `tensorZip` of `Buffer R`**, by the
compiled steps of the tree (`Host.mapRange`, `Host/MapRun.lean`) where they are faster, and NumLean's loop
(`Buffer.tensorMap`, `Buffer.tensorZip`: the Lean function `f`, compiled with the caller) elsewhere:

* the layout is one axis of stride `1` (for a zip, both layouts): the entries `o, …, o + e - 1` of the storage.
  `Tensor.map` and `Tensor.zipWith` read their tensors so (`Layout.id`); other layouts run NumLean's loop;
* the tree, as a node (`MapRun.compile`), is worth it (`MapRun.Node.worth`): its root stores
  (`MapRun.Node.rootOk`), it has no operation of the C library (`exp`, `log`, `sin`, `cos`: a step calls the same
  function per entry as `f` does, so the passes over the chunks only add work: measured equal or slower), and
  the call has at least `small` entries, or `big` for a tree of more than four operations (each operation is one
  pass over a chunk, so a long tree needs many entries to beat the loop). The numbers are measured
  (`ai/notes/kernel_host_benchmarks.md`, "The maps of any tree").

`Host.tensorKernelOpsAuto32`, `…64`: the structures of `TensorKernelOps` with these, and the generic reductions
(`tensorMapMax`, `tensorMapSum`: their laws fix the order of a sequential fold; see the note). They are **equal to
the instances** `instTensorKernelOpsBufferFloat32`, `…64` (`Host/MapAutoLemmas.lean`): every step computes the same
operation on the same values as the tree, so the entries are those of `Vector.tensorMap` (the exact law), and
`Kernel/Host/MapCode.lean` makes them the code of those instances (`@[csimp]`).

The dispatches are `@[inline]`, so that at a call site whose tree is a constant (`compile_map` writes it) the node
`MapRun.compile k` and its test are closed terms, computed once, and the branch of NumLean's loop is compiled with
`f` as before. There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor NumLean.KernelLang.Host.Ops

namespace MapRun

variable {R : Type} {nv np : Nat}

/-- **The numbers of a dispatch** (measured; `ai/notes/kernel_host_benchmarks.md`): from how many entries the compiled
steps run a spine (`Node.spine`: every step in place on the tensor, no register), a tree with registers of at most
four operations, a longer one; and the number of entries of a chunk with and without registers. -/
structure Tune where
  /-- From this many entries a spine runs by the steps (the dispatch tests it first). -/
  spine : Nat
  /-- From this many entries a tree with registers of at most four operations runs by the steps. -/
  small : Nat
  /-- From this many entries a tree with registers of more than four operations runs by the steps. -/
  big : Nat
  /-- The entries of a chunk of a spine. -/
  chunkSpine : Nat
  /-- The entries of a chunk of a tree with registers. -/
  chunk : Nat

/-- **The compiled steps run a map of `e` entries whose node is `nd`**: `runChunk` computes it, no operation calls
the C library, and `e` reaches the number of `t` for its kind. -/
def Node.worth (t : Tune) (nd : Node R nv np) (e : Nat) : Bool :=
  nd.runs && !nd.hasLib &&
    (if nd.spine then decide (t.spine ≤ e) else if nd.ops ≤ 4 then decide (t.small ≤ e) else decide (t.big ≤ e))

/-- The entries of a chunk for the node `nd`. -/
def Node.chunkOf (t : Tune) (nd : Node R nv np) : Nat := if nd.spine then t.chunkSpine else t.chunk

end MapRun


variable {R : Type} {nb : Nat} [ByteRepr R nb] [NeZero nb] [ROps R] [HasDefaultFlatRepr R (Buffer R)]
  {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [MapSteps R] [MapRunner R]

/-- **`TensorKernelOps.tensorMap` of `Buffer R` by the compiled steps** where they are worth it (see the module
documentation), chunks of `C` entries; NumLean's loop elsewhere. -/
@[inline] def tensorMapAuto (t : MapRun.Tune) {np : Nat} (f : R → R) (k : MapExpr R 1 np) (params : Fin np → R)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : R^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) : R^[n] :=
  match r, shape, xmap, hx with
  | _, .leaf e, xmap, hx =>
    if t.spine ≤ e && stride1 xmap == 1 && (MapRun.compile k).worth t e then
      MapRunner.run (Rt := Rt) params (MapRun.compile k) xs MapRun.noBuf (Layout.offZ xmap).toNat 0 e
        ((MapRun.compile k).chunkOf t)
    else Buffer.tensorMap f xs xmap hx
  | _, _, xmap, hx => Buffer.tensorMap f xs xmap hx

/-- **`TensorKernelOps.tensorZip` of `Buffer R` by the compiled steps** where they are worth it, chunks of `C`
entries; NumLean's loop elsewhere. -/
@[inline] def tensorZipAuto (t : MapRun.Tune) {np : Nat} (f : R → R → R) (k : MapExpr R 2 np)
    (params : Fin np → R) {r : Rank} {m n : Nat} {shape : Shape r} (xs : R^[n]) (xmap : Layout shape h(n))
    (hx : xmap.Injective) (ys : R^[m]) (ymap : Layout shape h(m)) : R^[n] :=
  match r, shape, xmap, hx, ymap with
  | _, .leaf e, xmap, hx, ymap =>
    if t.spine ≤ e && stride1 xmap == 1 && stride1 ymap == 1 && (MapRun.compile k).worth t e then
      MapRunner.run (Rt := Rt) params (MapRun.compile k) xs ys (Layout.offZ xmap).toNat (Layout.offZ ymap).toNat e
        ((MapRun.compile k).chunkOf t)
    else Buffer.tensorZip f xs xmap hx ys ymap
  | _, _, xmap, hx, ymap => Buffer.tensorZip f xs xmap hx ys ymap

/-- The numbers of the dispatch at `Float32`. -/
def tune32 : MapRun.Tune := { spine := 512, small := 2048, big := 16384, chunkSpine := 16384, chunk := 4096 }

/-- The numbers of the dispatch at `Float64`. -/
def tune64 : MapRun.Tune := { spine := 512, small := 4096, big := 32768, chunkSpine := 8192, chunk := 2048 }

/-- **The element-wise maps of `Float32` tensors**: the dispatch with `tune32`. -/
@[instance_reducible] def tensorKernelOpsAuto32 : TensorKernelOps (Buffer Float32) Float32 where
  tensorMap f k params _ := tensorMapAuto tune32 f k params
  tensorZip f k params _ := tensorZipAuto tune32 f k params
  tensorMapMax f _ _ _ := ArrayType.tensorMapMax f
  tensorMapSum f _ _ _ := ArrayType.tensorMapSum f

/-- **The element-wise maps of `Float64` tensors**: the dispatch with `tune64`. -/
@[instance_reducible] def tensorKernelOpsAuto64 : TensorKernelOps (Buffer Float64) Float64 where
  tensorMap f k params _ := tensorMapAuto tune64 f k params
  tensorZip f k params _ := tensorZipAuto tune64 f k params
  tensorMapMax f _ _ _ := ArrayType.tensorMapMax f
  tensorMapSum f _ _ _ := ArrayType.tensorMapSum f

end NumLean.KernelLang.Host
