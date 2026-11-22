module

public import NumLean.Kernel.Host.Internal.MapRun

/-!
# Element-wise maps of any tree by the compiled steps: what they compute

The theorems about `Host/MapRun.lean`, in the namespace `Host.MapRun.Lemmas`, proved in `Host/Internal/MapRun.lean`:

* `compile_eval`: **the node of a tree is the tree** (a subtree without an input is evaluated as a scalar);
* `read_step`: an entry after a step (`Host.MapSteps.step`): the operation of its code where it stores;
* `evalOp_val`: **the operand of a node at a chunk is the node at the entries of the chunk**;
* `rd_runRoot`: the chunk of `xs` after the node, the rest unchanged;
* `rd_loop`, `rd_mapRange`: **the entries `x0, …, x0 + N - 1` of the result of `Host.mapRange` are the node at the
  entries of `xs` (and of `ys` from `y0`), the others those of `xs`** (`target`), for a node whose root stores
  (`Node.rootOk`), every chunk size, in every model of the scalar.
-/
