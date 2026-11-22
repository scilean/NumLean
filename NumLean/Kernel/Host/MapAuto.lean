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

/-- **The compiled steps run a map of `e` entries whose node is `nd`**: the root stores, no operation calls the C
library, and `e` is at least `small` (at least `big` for more than four operations). -/
def Node.worth (small big : Nat) (nd : Node R nv np) (e : Nat) : Bool :=
  nd.rootOk && !nd.hasLib && (if nd.ops ≤ 4 then decide (small ≤ e) else decide (big ≤ e))

end MapRun

variable {R : Type} {nb : Nat} [ByteRepr R nb] [NeZero nb] [ROps R] [HasDefaultFlatRepr R (Buffer R)]
  {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [MapSteps R] [MapRunner R]

/-- **`TensorKernelOps.tensorMap` of `Buffer R` by the compiled steps** where they are worth it (see the module
documentation), chunks of `C` entries; NumLean's loop elsewhere. -/
@[inline] def tensorMapAuto (small big C : Nat) {np : Nat} (f : R → R) (k : MapExpr R 1 np) (params : Fin np → R)
    {r : Rank} {n : Nat} {shape : Shape r} (xs : R^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) : R^[n] :=
  match r, shape, xmap, hx with
  | _, .leaf e, xmap, hx =>
    if small ≤ e && stride1 xmap == 1 && (MapRun.compile k).worth small big e then
      MapRunner.run (Rt := Rt) params (MapRun.compile k) xs MapRun.noBuf (Layout.offZ xmap).toNat 0 e C
    else Buffer.tensorMap f xs xmap hx
  | _, _, xmap, hx => Buffer.tensorMap f xs xmap hx

/-- **`TensorKernelOps.tensorZip` of `Buffer R` by the compiled steps** where they are worth it, chunks of `C`
entries; NumLean's loop elsewhere. -/
@[inline] def tensorZipAuto (small big C : Nat) {np : Nat} (f : R → R → R) (k : MapExpr R 2 np)
    (params : Fin np → R) {r : Rank} {m n : Nat} {shape : Shape r} (xs : R^[n]) (xmap : Layout shape h(n))
    (hx : xmap.Injective) (ys : R^[m]) (ymap : Layout shape h(m)) : R^[n] :=
  match r, shape, xmap, hx, ymap with
  | _, .leaf e, xmap, hx, ymap =>
    if small ≤ e && stride1 xmap == 1 && stride1 ymap == 1 && (MapRun.compile k).worth small big e then
      MapRunner.run (Rt := Rt) params (MapRun.compile k) xs ys (Layout.offZ xmap).toNat (Layout.offZ ymap).toNat e C
    else Buffer.tensorZip f xs xmap hx ys ymap
  | _, _, xmap, hx, ymap => Buffer.tensorZip f xs xmap hx ys ymap

/-- **The element-wise maps of `Float32` tensors**: the compiled steps from 2048 entries (16384 for a tree of
more than four operations), in chunks of 4096 entries. -/
@[instance_reducible] def tensorKernelOpsAuto32 : TensorKernelOps (Buffer Float32) Float32 where
  tensorMap f k params _ := tensorMapAuto 2048 16384 4096 f k params
  tensorZip f k params _ := tensorZipAuto 2048 16384 4096 f k params
  tensorMapMax f _ _ _ := ArrayType.tensorMapMax f
  tensorMapSum f _ _ _ := ArrayType.tensorMapSum f

/-- **The element-wise maps of `Float64` tensors**: the compiled steps from 4096 entries (32768 for a tree of
more than four operations), in chunks of 2048 entries. -/
@[instance_reducible] def tensorKernelOpsAuto64 : TensorKernelOps (Buffer Float64) Float64 where
  tensorMap f k params _ := tensorMapAuto 4096 32768 2048 f k params
  tensorZip f k params _ := tensorZipAuto 4096 32768 2048 f k params
  tensorMapMax f _ _ _ := ArrayType.tensorMapMax f
  tensorMapSum f _ _ _ := ArrayType.tensorMapSum f

end NumLean.KernelLang.Host
