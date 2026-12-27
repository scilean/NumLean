/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Benchmarks.Kernel.Host.Common
public import Benchmarks.Kernel.Host.TableLayouts

/-!
# The methods of the instance `TensorRingOps`, from generic and from concrete code

Every method of the instance of `Float32` and `Float64` on small operands, called in two ways:

* `known`: from code at the scalar itself, where the compiler sees the instance;
* `generic`: from code generic in the scalar (`RealModelOps R Rs`), where the instance is a value and its methods are the
  compiled ones (`docs/design/instance-methods.md`).

The columns are the nanoseconds of a call and the ratio `generic / known`; the last one is a checksum of the bits of the
results, `!` when the two differ. The rows are over one, two and three axes, for matrices, and for batches of small matrices.

`lake exe hostInstanceBench [reps]`, on one thread of an idle machine: `NUMLEAN_THREADS=1 taskset -c 3 …`.
-/

@[expose] public section

namespace NumLean.Benchmarks.Host.Instance

open NumLean NumLean.Tensor NumLean.Benchmarks.Host NumLean.Benchmarks.Host.Table

set_option linter.numlean.jitSites false

/-- Declares `name` (inlined into a caller at a known scalar) and `nameG` (compiled once, for every scalar) with one body. -/
local macro "caller " n:ident bs:bracketedBinder* " => " t:term " := " b:term : command => do
  let g := Lean.mkIdentFrom n (n.getId.appendAfter "G")
  let R := Lean.mkIdentFrom n `R
  let Rs := Lean.mkIdentFrom n `Rs
  `(/-- The method at a known scalar. -/
    @[inline] def $n ($R : Type) {$Rs : Type} [RealModelOps $R $Rs] $bs* : $t := $b
    /-- The method in code that is generic in the scalar. -/
    @[noinline, nospecialize] def $g ($R : Type) {$Rs : Type} [RealModelOps $R $Rs] $bs* : $t := $b)

caller sum {r : Rank} (s : Shape r) (x : Tensor R (Fin s.numel)) => R := TensorRingOps.tensorSum x (Layout.rowMajor s)
caller dot {r : Rank} (s : Shape r) (x : Tensor R (Fin s.numel)) => R :=
  TensorRingOps.tensorDot x (Layout.rowMajor s) x (Layout.rowMajor s)
caller axpy {r : Rank} (s : Shape r) (a : R) (x y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
  TensorRingOps.tensorAxpy a x (Layout.rowMajor s) y (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
caller mul {r : Rank} (s : Shape r) (x y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
  TensorRingOps.tensorMul x (Layout.rowMajor s) y (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
caller scal {r : Rank} (s : Shape r) (a : R) (x : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
  TensorRingOps.tensorScal a x (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
caller axpySelf {r : Rank} (s : Shape r) (a : R) (x : Tensor R (Fin (2 * s.numel))) => Tensor R (Fin (2 * s.numel)) :=
  TensorRingOps.tensorAxpySelf a x (halfLo (Layout.rowMajor s)) (halfHi (Layout.rowMajor s))
    (halfHi_injective (FinHTupleMap.Lemmas.injective_rowMajorMap s)) (half_disjoint _)
caller gemv {p q : Rank} (s : Shape p) (t : Shape q) (a : R) (beta : Option R) (A : Tensor R (Fin (s.prod t).numel))
    (x : Tensor R (Fin t.numel)) (y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
  TensorRingOps.tensorGemv false a beta A (Layout.rowMajor (s.prod t)) x (Layout.rowMajor t) y (Layout.rowMajor s)
    (FinHTupleMap.Lemmas.injective_rowMajorMap s)
caller gemvNew {p q : Rank} (s : Shape p) (t : Shape q) (a : R) (A : Tensor R (Fin (s.prod t).numel))
    (x : Tensor R (Fin t.numel)) => Tensor R (Fin s.numel) :=
  TensorRingOps.tensorGemvNew false a A (Layout.rowMajor (s.prod t)) x (Layout.rowMajor t)
caller ger {p q : Rank} (s : Shape p) (t : Shape q) (a : R) (x : Tensor R (Fin s.numel)) (y : Tensor R (Fin t.numel))
    (A : Tensor R (Fin (s.prod t).numel)) => Tensor R (Fin (s.prod t).numel) :=
  TensorRingOps.tensorGer a x (Layout.rowMajor s) y (Layout.rowMajor t) A (Layout.rowMajor (s.prod t))
    (FinHTupleMap.Lemmas.injective_rowMajorMap _)
caller gemm {p q u v : Rank} (b : Shape p) (i : Shape q) (j : Shape u) (k : Shape v) (a : R) (beta : Option R)
    (A : Tensor R (Fin (b.prod (i.prod k)).numel)) (B : Tensor R (Fin (b.prod (k.prod j)).numel))
    (C : Tensor R (Fin (b.prod (i.prod j)).numel)) => Tensor R (Fin (b.prod (i.prod j)).numel) :=
  TensorRingOps.tensorGemm false false a beta A (Layout.rowMajor _) B (Layout.rowMajor _) C (Layout.rowMajor _)
    (FinHTupleMap.Lemmas.injective_rowMajorMap _)
caller gemmNew {p q u v : Rank} (b : Shape p) (i : Shape q) (j : Shape u) (k : Shape v) (a : R)
    (A : Tensor R (Fin (b.prod (i.prod k)).numel)) (B : Tensor R (Fin (b.prod (k.prod j)).numel)) =>
    Tensor R (Fin (b.prod (i.prod j)).numel) :=
  TensorRingOps.tensorGemmNew false false a A (Layout.rowMajor _) B (Layout.rowMajor _)

/-- One step of a checksum of bits. -/
def mix (h b : UInt64) : UInt64 := (h ^^^ b) * 1099511628211

/-- The bits of a result, for the comparison of the two callers. -/
class Bits (α : Type) where
  /-- The checksum. -/
  bits : α → UInt64

instance : Bits Float := ⟨fun x => mix 14695981039346656037 x.toBits⟩
instance : Bits Float32 := ⟨fun x => mix 14695981039346656037 x.toBits.toUInt64⟩
instance {n : Nat} : Bits (Tensor Float (Fin n)) :=
  ⟨fun x => Id.run do
    let mut h : UInt64 := 14695981039346656037
    for hi : i in [0:n] do h := mix h (x[(⟨i, hi.upper⟩ : Fin n)]).toBits
    return h⟩
instance {n : Nat} : Bits (Tensor Float32 (Fin n)) :=
  ⟨fun x => Id.run do
    let mut h : UInt64 := 14695981039346656037
    for hi : i in [0:n] do h := mix h (x[(⟨i, hi.upper⟩ : Fin n)]).toBits.toUInt64
    return h⟩

/-- The time of a call of `f`, which the compiler does not see. -/
@[noinline, nospecialize] def time {α : Type} (reps : Nat) (init : α) (f : α → α) : IO (Float × α) := do
  let (t, _, _) ← timeCall reps init f (calib := 5e5) (budget := 3e6)
  return (t, iterate f 3 init)

/-- One row: the time of a call from generic code and from code at the scalar, and the checksum of three calls. -/
@[noinline, nospecialize] def row {α : Type} [Bits α] (reps : Nat) (name : String) (init : α) (generic known : α → α) :
    IO Unit := do
  let mut g : Float := 1e30
  let mut k : Float := 1e30
  let mut same := true
  let mut h : UInt64 := 0
  for _ in [0:2] do
    let (tk, xk) ← time reps init known
    let (tg, xg) ← time reps init generic
    if tg < g then g := tg
    if tk < k then k := tk
    h := Bits.bits xk
    same := same && h == Bits.bits xg
  IO.println s!"| {name} | {fmt2 g} | {fmt2 k} | {fmt2 (g / k)} | {if same then "" else "! "}{h} |"
  (← IO.getStdout).flush

set_option hygiene false in
/-- Declares `allRows : Nat → IO Unit` in the current namespace, the rows at the scalar `K` with the conversion `f` of a `Float`. -/
local macro "rows " K:ident f:term:max : command => `(
  /-- The rows of the methods over one shape. -/
  @[inline] def vecRows {r : Rank} (reps : Nat) (label : String) (s : Shape r) : IO Unit := do
    let a : $K := 0.75
    let x : Tensor $K (Fin s.numel) := mk $f s.numel 1
    let y : Tensor $K (Fin s.numel) := mk $f s.numel 2
    -- factors near `1`: a tensor scaled a million times leaves neither the range nor the normal numbers
    let c : $K := $f 0.9999999
    let z : Tensor $K (Fin s.numel) := mk (fun v => $f (1 + 1e-7 * v)) s.numel 4
    row reps s!"sum {label}" a (fun _ => sumG $K s x) (fun _ => sum $K s x)
    row reps s!"dot {label}" a (fun _ => dotG $K s x) (fun _ => dot $K s x)
    row reps s!"axpy {label}" y (fun y => axpyG $K s a x y) (fun y => axpy $K s a x y)
    row reps s!"mul {label}" y (fun y => mulG $K s z y) (fun y => mul $K s z y)
    row reps s!"scal {label}" y (fun y => scalG $K s c y) (fun y => scal $K s c y)
    row reps s!"axpySelf {label}" (mk $f (2 * s.numel) 3 : Tensor $K (Fin (2 * s.numel))) (fun y => axpySelfG $K s a y)
      (fun y => axpySelf $K s a y)

  /-- The rows of the methods of a matrix. -/
  @[inline] def matRows {p q : Rank} (reps : Nat) (label : String) (s : Shape p)
      (t : Shape q) : IO Unit := do
    let a : $K := 0.75
    let A : Tensor $K (Fin (s.prod t).numel) := mk $f _ 1
    let x : Tensor $K (Fin t.numel) := mk $f _ 2
    let y : Tensor $K (Fin s.numel) := mk $f _ 3
    row reps s!"gemv {label}" y (fun y => gemvG $K s t a (some a) A x y) (fun y => gemv $K s t a (some a) A x y)
    row reps s!"gemv none {label}" y (fun y => gemvG $K s t a none A x y) (fun y => gemv $K s t a none A x y)
    row reps s!"gemvNew {label}" y (fun _ => gemvNewG $K s t a A x) (fun _ => gemvNew $K s t a A x)
    row reps s!"ger {label}" A (fun A => gerG $K s t a y x A) (fun A => ger $K s t a y x A)

  /-- The rows of the matrix products. -/
  @[inline] def mulRows {p q u v : Rank} (reps : Nat) (label : String) (b : Shape p)
      (i : Shape q) (j : Shape u) (k : Shape v) : IO Unit := do
    let a : $K := 0.75
    let A : Tensor $K (Fin (b.prod (i.prod k)).numel) := mk $f _ 1
    let B : Tensor $K (Fin (b.prod (k.prod j)).numel) := mk $f _ 2
    let C : Tensor $K (Fin (b.prod (i.prod j)).numel) := mk $f _ 3
    row reps s!"gemm {label}" C (fun C => gemmG $K b i j k a (some a) A B C) (fun C => gemm $K b i j k a (some a) A B C)
    row reps s!"gemm none {label}" C (fun C => gemmG $K b i j k a none A B C) (fun C => gemm $K b i j k a none A B C)
    row reps s!"gemmNew {label}" C (fun _ => gemmNewG $K b i j k a A B) (fun _ => gemmNew $K b i j k a A B)

  /-- All rows of the scalar. -/
  def allRows (reps : Nat) : IO Unit := do
    IO.println s!"\n| {$(Lean.quote (toString K.getId))} | generic ns | known ns | generic / known | bits |\n|---|---|---|---|---|"
    for n in [3, 8, 16, 64] do
      vecRows reps s!"{n}" h(n)
    for n in [3, 8, 32] do
      vecRows reps s!"{n}x{n}" h(n, n)
    for n in [3, 8] do
      vecRows reps s!"{n}x{n}x{n}" h(n, n, n)
    for n in [3, 8, 16, 64] do
      matRows reps s!"{n}x{n}" h(n) h(n)
      mulRows reps s!"{n}x{n}x{n}" .unit h(n) h(n) h(n)
    for n in [3, 8] do
      matRows reps s!"({n}x{n})x({n}x{n})" h(n, n) h(n, n)
    for (b, i, j, k) in [(100, 8, 1, 8), (100, 1, 1, 8), (400, 2, 1, 2), (100, 4, 4, 4), (100, 16, 2, 16)] do
      mulRows reps s!"{b} of {i}x{k}x{j}" h(b) h(i) h(j) h(k))

namespace F64

rows Float64 (fun x => x)

end F64

namespace F32

rows Float32 Float.toFloat32

end F32

/-- The program. -/
def run (args : List String) : IO Unit := do
  let reps := (args.head?.bind String.toNat?).getD 5
  F64.allRows reps
  F32.allRows reps

end NumLean.Benchmarks.Host.Instance

/-- `lake exe hostInstanceBench [reps]`. -/
def main (args : List String) : IO Unit := NumLean.Benchmarks.Host.Instance.run args
