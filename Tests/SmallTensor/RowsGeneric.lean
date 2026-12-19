/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# The rows of a grid made of small vectors, in every model

A grid `R^[n, m]` whose row `i` is `f i : R^⟦m⟧` is `Tensor.ofFn f` read as a tensor of tensors (`Tensor.toTensors`,
`Tensor.uncurry`, no copy). `simp` used to rewrite `h(m).numel` into `m` inside the implicit arguments of
`Tensor.ofFn f`, whose instance `HasFlatRepr (R^⟦m⟧) Rs h(m).numel` keeps the first: a term type-correct only at
default transparency, on which no lemma about `toTensors` matched (at `ℝ` the instances reduce, in a generic model they
do not). `HTuple.Lemmas.numel_leaf`, `numel_prod`, `numel_unit` are now rewrites, not `rfl` lemmas, so `simp` leaves those
arguments alone:

* the two `example`s after a `simp` with `numel_leaf` (vectors) and `numel_prod` (matrices) pin the fix: with the
  old `rfl` lemmas the `rw` after them fails;
* `getElem_ofRows`, `getElem_row_ofRows`: generic in the model (they also held with the old lemma: the `rw` comes
  before any `simp` there);
* `numel_leaf` still rewrites `h(m).numel` where it stands alone.
-/

@[expose] public section

namespace NumLean.Tests.SmallTensor.RowsGeneric

open NumLean NumLean.Tensor

variable {R Rs : Type} [RealModelOps R Rs] {n m : Nat}

/-- The row `i` of a grid. -/
def row (u : R^[n, m]) (i : Fin n) : R^⟦m⟧ := ⊞ k => u[(i, k)]

/-- The grid whose row `i` is `f i`. -/
def ofRows (f : Fin n → R^⟦m⟧) : R^[n, m] :=
  (Tensor.toTensors (Tensor.ofFn f : Tensor (R^⟦m⟧) (Fin n)) : Tensor (Tensor R (Fin m)) (Fin n)).uncurry

example (f : Fin n → R^⟦m⟧) (i : Fin n) (k : Fin m) :
    (Tensor.toTensors (Tensor.ofFn f : Tensor (R^⟦m⟧) (Fin n)) : Tensor (Tensor R (Fin m)) (Fin n))[i][k] = (f i)[k] := by
  rw [Tensor.Lemmas.getElem_toTensors_ofFn]

-- `simp` with `numel_leaf` leaves the implicit arguments of `Tensor.ofFn f`: the lemma still applies after it
example (f : Fin n → R^⟦m⟧) (i : Fin n) (k : Fin m) :
    (Tensor.toTensors (Tensor.ofFn f : Tensor (R^⟦m⟧) (Fin n)) : Tensor (Tensor R (Fin m)) (Fin n))[i][k] = (f i)[k] := by
  simp [Tensor.Lemmas.getElem_toTensors_ofFn]

-- the same for small matrices (`numel_prod`): before, `simp` rewrote `h(m, p).numel` and the `rw` failed; now the
-- `simp` changes nothing (on purpose)
set_option linter.unusedTactic false in
example {p : Nat} (f : Fin n → R^⟦m, p⟧) (i : Fin n) :
    (Tensor.toTensors (Tensor.ofFn f : Tensor (R^⟦m, p⟧) (Fin n)) : Tensor (Tensor R (Fin m × Fin p)) (Fin n))[i] =
      SmallTensor.toTensor (f i) := by
  try simp only [HTuple.Lemmas.numel_prod, HTuple.Lemmas.numel_leaf]
  rw [Tensor.Lemmas.getElem_toTensors, Tensor.Lemmas.getElem_ofFn]

/-- The entry `(i, k)` of `ofRows f` is the component `k` of `f i`. -/
theorem getElem_ofRows (f : Fin n → R^⟦m⟧) (i : Fin n) (k : Fin m) : (ofRows f)[(i, k)] = (f i)[k] := by
  simp only [ofRows, Tensor.Lemmas.getElem_uncurry, Tensor.Lemmas.getElem_toTensors_ofFn]

/-- **The component `k` of the row `i` of `ofRows f` is that of `f i`**, in every model, by `simp`. -/
theorem getElem_row_ofRows (f : Fin n → R^⟦m⟧) (i : Fin n) (k : Fin m) : (row (ofRows f) i)[k] = (f i)[k] := by
  simp [row, getElem_ofRows]

example : (h(m) : HTuple Nat .leaf).numel = m := by simp

end NumLean.Tests.SmallTensor.RowsGeneric
