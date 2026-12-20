/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn

/-!
# `Tensor.ofWindowK`: a periodic stencil on a 2D grid, as one launch

`Tensor.ofWindowK r us f` is the tensor of `f i j w` over `Fin nx × Fin ny`, where `w c di dj` is the entry of `us c` at
the periodic neighbour `(i + di - r, j + dj - r)` (`Tensor.Lemmas.getElem_ofWindowK`, in the Fin arithmetic of the
periodic grid). `i` and `j` are passed to `f` for masks. It is `Tensor.ofFnK` of that body, so `compile_ofFn` translates it
where `ofWindowK` is called and `f` is known.

A neighbour is `Tensor.periodicIdx i d r`: `i` on the axes where the offset is `0`, else one remainder by the length of
the axis, which the bounds analysis bounds by that length (no test of bounds in the launch). The edges are not peeled
from the interior: every entry computes the remainders.
-/

@[expose] public section

namespace NumLean.Tensor

open NumLean.KernelLang

/-- **The periodic neighbour `i + d - r`** on an axis of length `n`: `i` itself when `d = r`, else one remainder,
`(i + (n - (r - d) % n)) % n` before `i` and `(i + (d - r)) % n` after it. In a window `d` and `r` are literals, so
`compile_ofFn` decides the cases where it translates the kernel. -/
@[inline] def periodicIdx {n : Nat} [NeZero n] (i : Fin n) (d r : Nat) : Fin n :=
  if d = r then i
  else if d < r then ⟨(i.val + (n - (r - d) % n)) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩
  else ⟨(i.val + (d - r)) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The window of the entry `(i, j)`: `w c di dj` is the entry of `us c` at the periodic neighbour `(i + di - r, j + dj - r)`. -/
@[inline] def window {nx ny k : Nat} [NeZero nx] [NeZero ny] (r : Nat) (us : Fin k → Tensor R (Fin nx × Fin ny))
    (i : Fin nx) (j : Fin ny) : Fin k → Fin (2 * r + 1) → Fin (2 * r + 1) → R :=
  fun c di dj => (us c)[(periodicIdx i di.val r, periodicIdx j dj.val r)]

/-- **A periodic stencil of radius `r` on a 2D grid, as one launch**: the entry `(i, j)` is `f i j w`, `w` the window of
`(i, j)` in the tensors `us` (`Tensor.Lemmas.getElem_ofWindowK`). The kernel is translated from `f` by `compile_ofFn`, where
`ofWindowK` is called. -/
@[inline, jit_unfold] def ofWindowK [KernelOps R] {nx ny k : Nat} [NeZero nx] [NeZero ny] (r : Nat)
    (us : Fin k → Tensor R (Fin nx × Fin ny)) (f : Fin nx → Fin ny → (Fin k → Fin (2 * r + 1) → Fin (2 * r + 1) → R) → R)
    (c : OfFnKernel R (fun ij : Fin nx × Fin ny => f ij.1 ij.2 (window r us ij.1 ij.2)) := by compile_ofFn) :
    Tensor R (Fin nx × Fin ny) :=
  Tensor.ofFnK _ c

end NumLean.Tensor
