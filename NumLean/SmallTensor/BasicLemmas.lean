/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.SmallTensor.Notation

/-!
# Lemmas of small tensors: entries

The theorems about `SmallTensor/Basic.lean` and `SmallTensor/Notation.lean`, in the namespace
`NumLean.SmallTensor.Lemmas`: `getElem_eq_get` (unfolds the `GetElem` instance, for `rw`), the simp
lemmas `get_eq_getElem`, `getElem_ix1`, `getElem_ix2`, `getElem_fin`, `getElem_ofFn`, `getElem_ofFn_nat`,
`getElem_const`, `getElem_ofFn1`, `getElem_ofFn2`, …, `ofFn_get`, `ofFn_getElem`, and extensionality
`ext` (`@[ext]`) and `ext_nat` (a vector by its components at natural numbers). The lemmas about the multi-indices keep the namespace `FinHTuple`
(`FinHTuple.Lemmas.ix1_eq_ofFin`, `toFin1_ix1`, `ix1_toFin1`, …).
-/

@[expose] public section

namespace NumLean

open Tensor

open Tensor

namespace FinHTuple

/-- The compiled rank-1 multi-index is `FinHTuple.ofFin`. -/
theorem Lemmas.ix1_eq_ofFin {n : Nat} (i : Fin n) : ix1 i = FinHTuple.ofFin i := by
  apply FinHTuple.Lemmas.ext
  rfl

open NumLean.FinHTuple.Lemmas

end FinHTuple

namespace SmallTensor.Lemmas

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs] {r : Rank} {s : Shape r}

@[simp] theorem ofFn_get (x : SmallTensor R s) : ofFn x.get = x :=
  SmallTensorOps.ofFn_get x

end SmallTensor.Lemmas

open Tensor FinHTuple

namespace SmallTensor.Lemmas

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs]

variable {m n : Nat}

section Laws

variable {r : Rank} {s : Shape r}

/-! ### Unfolding the instances (for `rw`) -/

theorem getElem_eq_get (x : SmallTensor R s) (i : FinHTuple s) : x[i] = x.get i := rfl

/-! ### The normal form `x[i]` -/

@[simp] theorem get_eq_getElem (x : SmallTensor R s) (i : FinHTuple s) : x.get i = x[i] := rfl

@[simp] theorem getElem_ix1 (x : R^⟦n⟧) (i : Fin n) :
    x[ix1 i] = x[(i : ℕ)] := rfl

@[simp] theorem getElem_ix2 (x : R^⟦m, n⟧) (i : Fin m) (j : Fin n) :
    x[ix2 i j] = x[(i : ℕ), (j : ℕ)] := rfl

@[simp] theorem get_ix1 (x : R^⟦n⟧) (i : Fin n) :
    x.get (ix1 i) = x[(i : ℕ)] := rfl

@[simp] theorem get_ix2 (x : R^⟦m, n⟧) (i : Fin m) (j : Fin n) :
    x.get (ix2 i j) = x[(i : ℕ), (j : ℕ)] := rfl

@[simp] theorem getElem_fin (x : R^⟦n⟧) (i : Fin n) : x[i] = x[(i : ℕ)] := rfl

/-- Also `x[i, j] = x[(i : ℕ), (j : ℕ)]` for `i : Fin m`, `j : Fin n`. -/
@[simp] theorem getElem_fin₂ (x : R^⟦m, n⟧) (ij : Fin m × Fin n) :
    x[ij] = x[(ij.1 : ℕ), (ij.2 : ℕ)] := rfl

@[ext] theorem ext {x y : SmallTensor R s} (h : ∀ i : FinHTuple s, x[i] = y[i]) : x = y := by
  rw [← ofFn_get x, ← ofFn_get y]
  congr 1
  funext i
  exact h i

/-! ### `ofFn` and `const` -/

@[simp] theorem getElem_ofFn (f : FinHTuple s → R) (i : FinHTuple s) :
    (ofFn f : SmallTensor R s)[i] = f i :=
  SmallTensorOps.get_ofFn f i

@[simp] theorem getElem_ofFn_nat (f : FinHTuple h(n) → R) (i : ℕ) (hi : i < n) :
    (ofFn f : R^⟦n⟧)[i] = f (ix1 ⟨i, hi⟩) :=
  SmallTensorOps.get_ofFn f _

@[simp] theorem getElem_ofFn_nat₂ (f : FinHTuple h(m, n) → R) (i j : ℕ) (hi : i < m)
    (hj : j < n) : (ofFn f : R^⟦m, n⟧)[i, j] = f (ix2 ⟨i, hi⟩ ⟨j, hj⟩) :=
  SmallTensorOps.get_ofFn f _

@[simp] theorem getElem_const (c : R) (i : FinHTuple s) : (const c : SmallTensor R s)[i] = c :=
  SmallTensorOps.get_const c i

@[simp] theorem getElem_const_nat (c : R) (i : ℕ) (hi : i < n) :
    (const c : R^⟦n⟧)[i] = c :=
  SmallTensorOps.get_const c _

@[simp] theorem getElem_const_nat₂ (c : R) (i j : ℕ) (hi : i < m) (hj : j < n) :
    (const c : R^⟦m, n⟧)[i, j] = c :=
  SmallTensorOps.get_const c _

@[simp] theorem ofFn_getElem (x : SmallTensor R s) : (ofFn fun i => x[i]) = x :=
  SmallTensorOps.ofFn_get x

end Laws

end SmallTensor.Lemmas

open Tensor

namespace FinHTuple

variable {m n : Nat}

@[simp] theorem Lemmas.toFin1_ix1 (i : Fin n) : toFin1 (ix1 i) = i := rfl

/-- The destructuring `toFin1` is `FinHTuple.toFin`. -/
theorem Lemmas.toFin1_eq_toFin (i : FinHTuple h(n)) : toFin1 i = i.toFin := by
  calc toFin1 i = toFin1 (ix1 i.toFin) := by rw [ix1_eq_ofFin, FinHTuple.Lemmas.ofFin_toFin]
    _ = i.toFin := toFin1_ix1 _

/-- `ix1` undoes `toFin1`. -/
theorem Lemmas.ix1_toFin1 (t : FinHTuple h(n)) : ix1 (toFin1 t) = t := by
  rw [Lemmas.toFin1_eq_toFin, ix1_eq_ofFin, FinHTuple.Lemmas.ofFin_toFin]

@[simp] theorem Lemmas.toFin2_ix2 (i : Fin m) (j : Fin n) : toFin2 (ix2 i j) = (i, j) := rfl

end FinHTuple

namespace SmallTensor.Lemmas

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs]
variable {m n : Nat}

@[simp] theorem getElem_ofFn1 (f : Fin n → R) (i : ℕ) (hi : i < n) :
    (ofFn1 f : R^⟦n⟧)[i] = f ⟨i, hi⟩ :=
  SmallTensorOps.get_ofFn _ _

@[simp] theorem getElem_ofFn2 (f : Fin m → Fin n → R) (i j : ℕ) (hi : i < m)
    (hj : j < n) : (ofFn2 f : R^⟦m, n⟧)[i, j] = f ⟨i, hi⟩ ⟨j, hj⟩ :=
  SmallTensorOps.get_ofFn _ _

/-- Extensionality of a small vector by its components at natural numbers below its length. -/
theorem ext_nat {x y : R^⟦n⟧} (h : ∀ (k : ℕ) (hk : k < n), x[k] = y[k]) : x = y := by
  ext t
  rw [← FinHTuple.Lemmas.ix1_toFin1 t]
  simpa using h _ (FinHTuple.toFin1 t).2

end SmallTensor.Lemmas

end NumLean
