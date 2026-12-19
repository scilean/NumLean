/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.SmallTensor.Internal.Generate
public import NumLean.SmallTensor.Internal.Sum
public import NumLean.Mathlib.Data.UInt
public import NumLean.SmallTensor.BasicLemmas
public import NumLean.Storage.Internal.OfFlatFn

/-!
# `HasFlatRepr` of `SmallTensor R s`: construction

The construction `SmallTensor.Internal.hasFlatRepr : HasFlatRepr (SmallTensor R s) Ks s.numel`
behind the instance `SmallTensor.instHasFlatRepr` (declared in `SmallTensor/Operations.lean`), for every family
`[SmallTensorOps R Rs]` and every storage `[ArrayType Ks R]`, declared on `SmallTensor R s` so that it is
found at a variable shape, and `HasDefaultFlatRepr (SmallTensor R s) Ks` from `HasDefaultFlatRepr R Ks`.
The components are stored row-major.

* The flat index `flatIndex i : Fin s.numel` is the row-major offset of the multi-index `i`, with
  non-recursive fast paths at ranks 1 and 2 (`HTuple.rowMajorIndex` is recursive and is not
  inlined; at a literal shape and index the fast paths fold to a literal), `unflatten` its inverse.
* The flat view `getFlat x k = x.get (unflatten k)`, `ofFlat f = ofFn fun i => f (flatIndex i)`;
  the storage laws come from `HasFlatRepr.ofFlatFnWithGetSet`.
* The read is `readFlat`, logically `HasFlatRepr.readFlat ofFlat`; its run-time body `readFlatImpl`
  is `ofFn` of the `USize` loads at `off + flatIndex i`, so the load is the component function that
  the generated `ofFn` inlines: one constructor of loads at a covered shape.
* The write is `writeFlat`, logically `HasFlatRepr.writeFlat (getFlat x) ks off s.numel`; its
  run-time body `writeFlatImpl` is generated once by `generate_small_tensor_flat_writer`
  (`Generate.lean`), generic in the scalar: straight-line `ArrayType.uset`s at a covered shape, the
  `USize` loop `HasFlatRepr.writeFlatImpl` elsewhere.

* The `USize`-offset reader `ureadFlat` and writer `uwriteFlat` (and `BlockWrites`, the composition of the
  writes of the components), for kernels that hold the offset as a `USize`: `readFlatImpl` and
  `writeFlatImpl` take a `Nat` offset and convert it per call. They are checked: the proofs of the
  bounds are arguments, with no trusted code. Their laws are in `HasFlatReprLemmas.lean`.

It serves `Operations.lean`: it is the flat storage of a `SmallTensor` inside a `Tensor`.
-/

@[expose] public section

namespace NumLean

open Tensor FinHTuple

namespace SmallTensor

open NumLean.SmallTensor.Lemmas

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs] {r : Rank} {s : Shape r}

/-! ### Flat index -/

/-- The row-major offset of the multi-index `i`. At rank 1 it is `i`, at `h(m, n)` it is
`i * n + j`, with no call (the recursive `HTuple.rowMajorIndex` is not inlined); at the other ranks
it is `i.val.rowMajorIndex s`. -/
@[inline] def flatIndex (i : FinHTuple s) : Fin s.numel :=
  match r, s, i with
  | .leaf, .leaf _, ⟨.leaf i, h⟩ => ⟨i, h⟩
  | .prod .leaf .leaf, .prod (.leaf _) (.leaf n), ⟨.prod (.leaf i) (.leaf j), h⟩ =>
    ⟨i * n + j, Nat.mul_add_lt_mul_of_lt_of_lt_right h.1 h.2⟩
  -- the other profiles, one complete non-overlapping pattern each
  | .unit, s, i | .prod .unit _, s, i | .prod (.prod _ _) _, s, i | .prod .leaf .unit, s, i
  | .prod .leaf (.prod _ _), s, i =>
    ⟨i.val.rowMajorIndex s, HTuple.Lemmas.rowMajorIndex_lt_numel i.isLt⟩

@[simp] theorem Lemmas.flatIndex_val (i : FinHTuple s) : (flatIndex i).val = i.val.rowMajorIndex s :=
  match r, s, i with
  | .leaf, .leaf _, ⟨.leaf _, _⟩ => rfl
  | .prod .leaf .leaf, .prod (.leaf _) (.leaf _), ⟨.prod (.leaf _) (.leaf _), _⟩ => by
    simp only [flatIndex, HTuple.Lemmas.rowMajorIndex_prod_leaf_leaf]
    rw [Nat.add_comm, Nat.mul_comm]
  | .unit, _, _ | .prod .unit _, _, _ | .prod (.prod _ _) _, _, _ | .prod .leaf .unit, _, _
  | .prod .leaf (.prod _ _), _, _ => rfl

/-- The multi-index of the row-major offset `k`. -/
@[inline] def unflatten (k : Fin s.numel) : FinHTuple s :=
  ⟨HTuple.rowMajorUnflatten s k, HTuple.Lemmas.rowMajorUnflatten_lt s k.2⟩

@[simp] theorem Lemmas.unflatten_flatIndex (i : FinHTuple s) : unflatten (flatIndex i) = i := by
  apply FinHTuple.Lemmas.ext
  simp [unflatten, HTuple.Lemmas.rowMajorUnflatten_rowMajorIndex s i.val i.isLt]

@[simp] theorem Lemmas.flatIndex_unflatten (k : Fin s.numel) : flatIndex (unflatten k) = k := by
  apply Fin.ext
  simp [unflatten, HTuple.Lemmas.rowMajorIndex_rowMajorUnflatten s k.2]

/-! ### Flat view -/

/-- The component at the row-major offset `k`. -/
@[inline] def getFlat (x : SmallTensor R s) (k : Fin s.numel) : R :=
  x.get (unflatten k)

/-- The small tensor with row-major components `f 0, f 1, …`. -/
@[inline] def ofFlat (f : Fin s.numel → R) : SmallTensor R s :=
  ofFn fun i => f (flatIndex i)

@[simp] theorem Lemmas.getFlat_ofFlat (f : Fin s.numel → R) (k : Fin s.numel) :
    getFlat (ofFlat f : SmallTensor R s) k = f k := by
  simp [getFlat, ofFlat]

@[simp] theorem Lemmas.ofFlat_getFlat (x : SmallTensor R s) : ofFlat (getFlat x) = x := by
  ext i
  simp [getFlat, ofFlat]

/-- Component `k` of a vector given by its flat components. -/
theorem Lemmas.getElem_ofFlat_nat {m : ℕ} (f : Fin m → R) (k : ℕ) (hk : k < m) :
    (ofFlat (s := h(m)) f : R^⟦m⟧)[k] = f ⟨k, hk⟩ := by
  simp [ofFlat]
  rfl

/-- Component `k` of a vector is its flat component `k`. -/
theorem Lemmas.getElem_eq_getFlat_nat {m : ℕ} (x : R^⟦m⟧) (k : ℕ) (hk : k < m) :
    x[k] = getFlat x ⟨k, hk⟩ := by
  conv_lhs => rw [← Lemmas.ofFlat_getFlat x]
  exact Lemmas.getElem_ofFlat_nat _ k hk

/-! ### The reader -/

/-- Run-time body of `readFlat`: `ofFn` of the `USize` loads at `off + flatIndex i`, the offset
converted once. The component function is the load itself, so the generated `ofFn` inlines it at
every literal multi-index of a covered shape, where `flatIndex` folds to a literal: one constructor
of loads. (Through `HasFlatRepr.readFlatImpl`, i.e. `ofFlat` of a loader, the loader is a separate
function applied once per component, which the compiler lambda-lifts.)

Logical definition: `readFlat ks off h`, i.e. `HasFlatRepr.readFlat ofFlat ks off h`. Sound
because `off + numel s ≤ size ks` (`h`) and, in the branch on `fitsWord` (the constant `true` at
run time, under the assumption stated there), the size is below `USize.size / 2`, so
`off.toUSize + (flatIndex i).toUSize` is the `Nat` offset `off + flatIndex i` and is in bounds,
which `lcProof` supplies to `uget`. The other branch is the logical body. -/
@[inline] unsafe def readFlatImpl {Ks : Type} [ArrayType Ks R] (ks : Ks) (off : Nat)
    (h : off + s.numel ≤ ArrayType.size ks) : SmallTensor R s :=
  if fitsWord ks then
    let o := off.toUSize
    ofFn fun i => ArrayType.uget ks (o + (flatIndex i).val.toUSize) lcProof
  else HasFlatRepr.readFlat ofFlat ks off h

/-- The small tensor stored row-major at `off, …, off + numel s - 1` of `ks`. Run time:
`readFlatImpl`. -/
@[implemented_by readFlatImpl, inline]
def readFlat {Ks : Type} [ArrayType Ks R] (ks : Ks) (off : Nat)
    (h : off + s.numel ≤ ArrayType.size ks) : SmallTensor R s :=
  HasFlatRepr.readFlat ofFlat ks off h

/-! ### The straight-line writer -/

generate_small_tensor_flat_writer

/-- Write the components of `x` row-major at `off, …, off + numel s - 1` of `ks`, a block in range
(`_h`, which the run-time body relies on). Run time: `writeFlatImpl`, one `ArrayType.uset` per
component at a covered shape. -/
@[implemented_by writeFlatImpl]
def writeFlat {Ks : Type} [ArrayType Ks R] (ks : Ks) (off : Nat) (x : SmallTensor R s)
    (_h : off + s.numel ≤ ArrayType.size ks) : Ks :=
  HasFlatRepr.writeFlat (getFlat x) ks off s.numel

/-! ### Reads and writes at a `USize` offset -/

/-- The small tensor stored row-major at `base, …` of `ks`, read with `USize` offsets: the body of
`readFlatImpl` with the offset already a `USize`, and checked by proof. The block is in range (`h`)
and the store fits a `USize` (`hs`), so the `USize` positions are exact. Each component is one
`ArrayType.uget` (a load at a covered shape). Its law is `getElem_ureadFlat`. -/
@[inline] def ureadFlat {Ks : Type} [ArrayType Ks R] (ks : Ks) (base : USize)
    (h : base.toNat + s.numel ≤ ArrayType.size ks) (hs : ArrayType.size ks < USize.size) :
    SmallTensor R s :=
  ofFn fun i => ArrayType.uget ks (base + (flatIndex i).val.toUSize)
    (by
      have := (flatIndex i).2
      rw [USize.toNat_add_toUSize base _ (by omega)]; omega)

/-- A sequence of in-place writes to a store of `N` entries, composed in order (`andThen`). A structure
with one field, so that the function that gives the write of the component `a` has one argument:
`SmallTensor.unrolledSum` applies it under an `inline` marker at every literal component, which inlines it
only when the application is complete. With a bare function the compiler merges it with the argument of
the write, and the writes of the components become one lifted function that dispatches on the component
at run time. The size travels with the store (`{ks // size ks = N}`, which the compiler erases), so that
each write is in range by a proof. -/
structure BlockWrites (Ks : Type) {K : Type} [ArrayType Ks K] (N : Nat) where
  /-- Apply the writes. -/
  run : { ks : Ks // ArrayType.size ks = N } → { ks : Ks // ArrayType.size ks = N }

/-- `f`, then `g`. -/
@[inline] def BlockWrites.andThen {Ks K : Type} [ArrayType Ks K] {N : Nat} (f g : BlockWrites Ks N) :
    BlockWrites Ks N :=
  ⟨fun ks => g.run (f.run ks)⟩

/-- `r` written at `base, …, base + m - 1` of `ks`, one `ArrayType.uset` per component in order: the
writes `fun ks => uset ks (base + a) r[a]` composed by `SmallTensor.unrolledSum`, so unrolled where the
sums are (`m ≤ 16`), and a loop of composed writes above. The block is in range (`h`) and the store fits
a `USize` (`hs`), so the `USize` positions are exact, and every write is safe. `writeFlat` takes the
offset as a `Nat` and converts it per call, a `USize.toNat`/`USize.ofNat` round trip in the loop of a
kernel that holds the offset as a `USize`. The writer is for vectors (rank 1). Its laws are
`size_uwriteFlat` and `get_uwriteFlat`. -/
@[inline] def uwriteFlat {m : Nat} {Ks : Type} [ArrayType Ks R] (ks : Ks) (base : USize)
    (r : SmallTensor R h(m)) (h : base.toNat + m ≤ ArrayType.size ks)
    (hs : ArrayType.size ks < USize.size) : Ks :=
  ((@unrolledSum (BlockWrites Ks (ArrayType.size ks)) ⟨BlockWrites.andThen⟩ ⟨⟨fun ks => ks⟩⟩ m
    fun a => ⟨fun ks' => ⟨ArrayType.uset ks'.1 (base + a.val.toUSize) r[a]
      (by rw [ks'.2, USize.toNat_add_toUSize base a.val (by have := a.2; omega)]; have := a.2; omega),
      (ArrayType.size_uset _ _ _ _).trans ks'.2⟩⟩).run ⟨ks, rfl⟩).1

/-! ### The `HasFlatRepr` structures

The instances that use them are declared in `SmallTensor/Operations.lean`. -/

/-- The small tensors are stored flat, row-major, in any `ArrayType Ks R`:
`HasFlatRepr.ofFlatFnWithGetSet` of the flat view, with the reader `readFlat` as `get` and the
straight-line writer `writeFlat` as `set`. -/
@[instance_reducible] def Internal.hasFlatRepr {Ks : Type} [ArrayType Ks R] :
    HasFlatRepr (SmallTensor R s) Ks s.numel :=
  HasFlatRepr.ofFlatFnWithGetSet Ks getFlat ofFlat getFlat_ofFlat ofFlat_getFlat
    (fun ks off h => readFlat ks off h) (fun _ _ _ => rfl)
    (fun ks off x h => writeFlat ks off x h) (fun _ _ _ _ => rfl)

/-- The default storage of a small tensor is the default storage of its scalar. -/
@[instance_reducible] def Internal.hasDefaultFlatRepr {Ks : Type} [HasDefaultFlatRepr R Ks] :
    HasDefaultFlatRepr (SmallTensor R s) Ks := {}

end SmallTensor

end NumLean
