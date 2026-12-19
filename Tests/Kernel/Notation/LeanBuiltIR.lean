/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util

/-!
# IR built by Lean in the kernel notation: `ir%` and `kernel_expr%`

* `kernel_expr% (x y : real) : real => x * y` is a Lean function of IR expressions, written in the notation;
* `detE n a`: the determinant of the matrix of entries `a i j` (IR expressions), by Laplace expansion along the
  first row, a recursion on `n` when the kernel is built, its steps written with `kernel_expr%`;
* `det3K` calls it, `ir%(fun A => detE 2 (fun i j => Expr.matEntry A (.litInt i.val) (.litInt j.val)) : real)(A)`;
  `det3LongK` is the determinant written out; `det3K_eq`: they are the same kernel (`rfl`);
* `ir%(t)(e, …)` as a statement: `storeK` stores through a Lean-built `Stmt.store`, the same program as the store
  written out (`storeK_eq`);
* `run` (the group `KernelLang.NotationLeanBuiltIR.run`): on the host at `Float64`, `det3K` against `det3LongK`,
  1000 matrices.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.NotationLeanBuiltIR

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang

variable {S : Sig} {Γ : List Ty}

/-- The product of two expressions, in the notation. -/
def mulE : Expr S Γ .real → Expr S Γ .real → Expr S Γ .real := kernel_expr% (x y : real) : real => x * y

/-- The minor of the entries `a` without the first row and the column `c`. -/
def minor {n : Nat} (a : Fin (n + 2) → Fin (n + 2) → Expr S Γ .real) (c : Fin (n + 2)) :
    Fin (n + 1) → Fin (n + 1) → Expr S Γ .real :=
  fun i j => a i.succ (if j.val < c.val then j.castSucc else j.succ)

/-- The determinant of the `(n + 1) × (n + 1)` matrix of entries `a`, by Laplace expansion along the first row:
`a 0 0 * D₀ - a 0 1 * D₁ + …`, added from the left. -/
def detE : (n : Nat) → (Fin (n + 1) → Fin (n + 1) → Expr S Γ .real) → Expr S Γ .real
  | 0, a => a 0 0
  | n + 1, a =>
    (List.finRange (n + 2)).tail.foldl
      (fun acc c =>
        let t := mulE (a 0 c) (detE n (minor a c))
        if c.val % 2 = 0 then (kernel_expr% (s t : real) : real => s + t) acc t
        else (kernel_expr% (s t : real) : real => s - t) acc t)
      (mulE (a 0 0) (detE n (minor a 0)))

/-- The determinant of a 3 × 3 matrix per work item, by `detE`. -/
@[kernel_body] def det3K : ElemKernel .real := kernel% [u] =>
  let A := mat% i in [0:3], j in [0:3] => u[9 * gid + 3 * i + j]
  return ir%(fun A => detE 2 (fun i j => Expr.matEntry A (.litInt i.val) (.litInt j.val)) : real)(A)

/-- The same, written out. -/
@[kernel_body] def det3LongK : ElemKernel .real := kernel% [u] =>
  let A := mat% i in [0:3], j in [0:3] => u[9 * gid + 3 * i + j]
  return A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]) - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
    + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])

/-- The two are the same IR. -/
theorem det3K_eq : det3K = det3LongK := rfl

/-- A store built by Lean: the statement form of `ir%`. -/
def storeK : Kernel := kernel% [x] -> [y] items 4 =>
  ir%(fun i v => Stmt.store Var.here i v)(gid * 4 + lid, 2.0 * x[gid * 4 + lid])

/-- The same store, written out. -/
def storeLongK : Kernel := kernel% [x] -> [y] items 4 =>
  y[gid * 4 + lid] := 2.0 * x[gid * 4 + lid]

/-- They are the same program. -/
theorem storeK_eq : storeK = storeLongK := rfl

/-- The host launches at `Float64`: the entries that differ from the kernels written out. -/
def mismatches (n : Nat) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (9 * n) => Util.g64 17 i.val
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  mism64 (det3K.runFlat () ins [n]).data.toArray (det3LongK.runFlat () ins [n]).data.toArray

def run : IO Unit := do
  for n in [1, 3, 1000] do
    let m := mismatches n
    check (m == 0) s!"NotationLeanBuiltIR: n = {n}: {m} entries differ from the kernels written out"

#eval run

end NumLean.Tests.KernelLang.NotationLeanBuiltIR
