/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Uses

/-!
# Vectors and matrices: the terms the kernel notation is made of

A matrix `real[m, n]` is the small array `Ty.mat m n = Ty.arr h(m, n)`; its values are NumLean's
`SmallTensor R h(m, n)`. These are the IR terms that the notation expands to:

* `Expr.sumFin` (`sum% i in [0:n], e`) and `Expr.altSumFin`: sums in the order of NumLean's `unrolledSum` and
  `unrolledAltSum` (left-associated, no leading `0 +` up to 16 terms);
* `Expr.ofFn1`, `Expr.ofFn2` (`vec% …`, `mat% …`), `Expr.vecGet`, `Expr.matGet` (a component at an index known
  when the kernel is built), `Expr.matRow`, `Expr.matEntry` (at a computed index, zero out of bounds);
* `Expr.prodPow` (`prodPow(a, k)`): `k` products from `1`, the IR of `KernelLang.prodPow`;
* `Expr.det` and `Expr.inv`: the determinant (Laplace expansion along the first row) and the inverse (transposed
  cofactors times `1 / det`), which mirror NumLean's `SmallTensor.det` and `SmallTensor.inv` term by term. They
  recurse on the size, which the kernel notation does not express, so they are Lean functions that build IR.

`IR/MatrixLemmas.lean` says what each evaluates to.

The theorems are in `IR/MatrixLemmas.lean`, in the namespace `Expr.Lemmas`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {S : Sig} {Γ : List Ty}

namespace Expr

/-- `f 0 + f 1 + … + f n`, left-associated: the unrolled alternatives of `SmallTensor.unrolledSum`. -/
def sumUnrolled : (n : Nat) → (Fin (n + 1) → Expr S Γ .real) → Expr S Γ .real
  | 0, f => f 0
  | n + 1, f => .rbin .add (sumUnrolled n fun i => f i.castSucc) (f (Fin.last _))

/-- The sum of `f` over `Fin n`, in the order of `SmallTensor.unrolledSum`: unrolled up to 16 terms (no `0 +`), a
fold from `0` beyond. -/
def sumFin : (n : Nat) → (Fin n → Expr S Γ .real) → Expr S Γ .real
  | 0, _ => .litNat 0
  | n + 1, f =>
    if n + 1 ≤ 16 then sumUnrolled n f
    else Fin.foldl (n + 1) (fun acc i => .rbin .add acc (f i)) (.litNat 0)

/-- `f 0 - f 1 + f 2 - … ± f n`, left-associated: the unrolled alternatives of `SmallTensor.unrolledAltSum`. -/
def altUnrolled : (n : Nat) → (Fin (n + 1) → Expr S Γ .real) → Expr S Γ .real
  | 0, f => f 0
  | n + 1, f =>
    .rbin (if (n + 1) % 2 = 0 then .add else .sub) (altUnrolled n fun i => f i.castSucc) (f (Fin.last _))

/-- The alternating sum of `f` over `Fin n`, in the order of `SmallTensor.unrolledAltSum`. -/
def altSumFin : (n : Nat) → (Fin n → Expr S Γ .real) → Expr S Γ .real
  | 0, _ => .litNat 0
  | n + 1, f =>
    if n + 1 ≤ 16 then altUnrolled n f
    else Fin.foldl (n + 1)
      (fun acc i => if i.val % 2 == 0 then .rbin .add acc (f i) else .rbin .sub acc (f i)) (.litNat 0)

/-- Component `i` of a vector, for an index known when the kernel is built. -/
def vecGet {n : Nat} (v : Expr S Γ (.vec n)) (i : Nat) : Expr S Γ .real :=
  .comp v (.litInt (i : Int))

/-- The entry `(i, j)` of a matrix, for indices known when the kernel is built. -/
def matGet {m n : Nat} (A : Expr S Γ (.mat m n)) (i j : Nat) : Expr S Γ .real :=
  .comp A (.litInt ((i * n + j : Nat) : Int))

/-- The vector with the components `f i`. -/
def ofFn1 {n : Nat} (f : Fin n → Expr S Γ .real) : Expr S Γ (.vec n) :=
  .vofFn (s := h(n)) f

/-- The matrix with the entries `f i j`. -/
def ofFn2 {m n : Nat} (f : Fin m → Fin n → Expr S Γ .real) : Expr S Γ (.mat m n) :=
  .vofFn (s := h(m, n)) fun (k : Fin (m * n)) =>
    f ⟨k.val / n, Nat.div_lt_of_lt_mul (Nat.mul_comm m n ▸ k.isLt)⟩
      ⟨k.val % n, Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by have := k.isLt; simp [h] at this)⟩

/-- Row `i` of a matrix, for an index computed by the kernel (zeros out of bounds). -/
def matRow {m n : Nat} (A : Expr S Γ (.mat m n)) (i : Expr S Γ .int) : Expr S Γ (.vec n) :=
  ofFn1 fun j =>
    .select (.and (.icmp .le (.litInt 0) i) (.icmp .lt i (.litInt m)))
      (.comp A (.ibin .add (.ibin .mul i (.litInt n)) (.litInt (j.val : Int)))) (.litNat 0)

/-- The entry `(i, j)` for indices computed by the kernel (`0` out of bounds). -/
def matEntry {m n : Nat} (A : Expr S Γ (.mat m n)) (i j : Expr S Γ .int) : Expr S Γ .real :=
  .select (.and (.and (.icmp .le (.litInt 0) i) (.icmp .lt i (.litInt m)))
      (.and (.icmp .le (.litInt 0) j) (.icmp .lt j (.litInt n))))
    (.comp A (.ibin .add (.ibin .mul i (.litInt n)) j)) (.litNat 0)

/-- The determinant of the matrix with entries `a i j`, by Laplace expansion along the first row
(`SmallTensor.detFn`); `1` at `n = 0`. -/
def detE : (n : Nat) → (Fin n → Fin n → Expr S Γ .real) → Expr S Γ .real
  | 0, _ => .litNat 1
  | 1, a => a 0 0
  | n + 2, a => altSumFin (n + 2) fun j =>
      .rbin .mul (a 0 j) (detE (n + 1) fun i k => a i.succ (j.succAbove k))

/-- The determinant of a square matrix (`SmallTensor.det`), for every size. -/
def det {n : Nat} (A : Expr S Γ (.mat n n)) : Expr S Γ .real :=
  detE n fun i j => matGet A i.val j.val

/-- The inverse of a square matrix (`SmallTensor.inv`): entry `(i, j)` is the minor of `A` without row `j` and
column `i`, times `1 / det A` or its negation by the parity of `i + j`. At `n = 1` it is `1 / A₀₀`. -/
def inv : {n : Nat} → Expr S Γ (.mat n n) → Expr S Γ (.mat n n)
  | 0, _ => .vconst (.litNat 0)
  | 1, A => .vconst (.rbin .div (.litNat 1) (det A))
  | n + 2, A =>
    let r : Expr S Γ .real := .rbin .div (.litNat 1) (det A)
    let nr : Expr S Γ .real := .runa .neg r
    ofFn2 fun i j =>
      .rbin .mul
        (detE (n + 1) fun k l =>
          matGet A (SmallTensor.succAboveNat j k).val (SmallTensor.succAboveNat i l).val)
        (if (i.val + j.val) &&& 1 = 0 then r else nr)

/-- **`k` products from `1`**, `((1 * a) * a) ⋯ * a` (`prodPow(a, k)` in the notation): the IR of `KernelLang.prodPow`.
`a` is repeated `k` times in the tree (the C compiler and `Codegen/Share.lean` compute it once). -/
def prodPow (k : Nat) (a : Expr S Γ .real) : Expr S Γ .real :=
  Fin.foldl k (fun acc _ => .rbin .mul acc a) (.litNat 1)

end Expr

/-- **`x` to the power `k` by `k` products from `1`**: `((1 * x) * x) ⋯ * x`, at every `k` (the power `x ^ k` of a
model is `MonoidOps.npow`, which at the floats is C's `pow` above `k = 3`). At `ℝ` it is `x ^ k`
(`Lemmas.prodPow_real`, `Kernel/Lib/PowLemmas.lean`). -/
def prodPow {R : Type} [ROps R] (x : R) (k : Nat) : R :=
  Fin.foldl k (fun acc _ => acc * x) (litNatVal 1)

end NumLean.KernelLang
