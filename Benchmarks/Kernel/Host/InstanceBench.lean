/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Benchmarks.Kernel.Host.Common
public import Benchmarks.Kernel.Host.TableLayouts

/-!
# The methods of the instances of the float scalars, from generic and from concrete code

Every method of the instances `TensorRingOps`, `TensorType` and `TensorScatterAddOps` of the float scalars on small operands,
called in two ways:

* `known`: from code at the scalar itself, where the compiler sees the instance;
* `generic`: from code generic in the scalar (`RealModelOps R Rs`, `ComplexModelOps R K Ks`), where the instance is a value and its methods are the
  compiled ones (`docs/design/instance-methods.md`).

The columns are the nanoseconds of a call and the ratio `generic / known`; the last one is a checksum of the bits of the
results, `!` when the two differ. The rows are over one, two and three axes, for matrices, and for batches of small matrices.

`lake exe hostInstanceBench [reps] [f64] [f32] [c64] [c32]`, on one thread of an idle machine: `NUMLEAN_THREADS=1 taskset -c 3 …`.
-/

@[expose] public section

namespace NumLean.Benchmarks.Host.Instance

open NumLean NumLean.Tensor NumLean.Benchmarks.Host NumLean.Benchmarks.Host.Table

set_option linter.numlean.jitSites false

/-- `caller [ctx] name binders => type := body` declares `name` (inlined into a caller at a known scalar) and `nameG` (compiled
once, for every scalar) with one body; `ctx` has the scalar `R`, its storage `Rs` and the model. -/
local macro "caller " "[" ctx:bracketedBinder* "] " n:ident bs:bracketedBinder* " => " t:term " := " b:term : command => do
  let g := Lean.mkIdentFrom n (n.getId.appendAfter "G")
  `(/-- The method at a known scalar. -/
    @[inline] def $n $ctx* $bs* : $t := $b
    /-- The method in code that is generic in the scalar. -/
    @[noinline, nospecialize] def $g $ctx* $bs* : $t := $b)

set_option hygiene false in
/-- The callers of the methods of the models. -/
local macro "method_callers " ctx:bracketedBinder* : command => `(
  caller [$ctx*] sum {r : Rank} (s : Shape r) (x : Tensor R (Fin s.numel)) => R := TensorRingOps.tensorSum x (Layout.rowMajor s)
  caller [$ctx*] dot {r : Rank} (s : Shape r) (x y : Tensor R (Fin s.numel)) => R :=
    TensorRingOps.tensorDot x (Layout.rowMajor s) y (Layout.rowMajor s)
  caller [$ctx*] dotSelf {r : Rank} (s : Shape r) (x : Tensor R (Fin s.numel)) => R :=
    TensorRingOps.tensorDot x (Layout.rowMajor s) x (Layout.rowMajor s)
  caller [$ctx*] axpy {r : Rank} (s : Shape r) (a : R) (x y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
    TensorRingOps.tensorAxpy a x (Layout.rowMajor s) y (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
  caller [$ctx*] mul {r : Rank} (s : Shape r) (x y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
    TensorRingOps.tensorMul x (Layout.rowMajor s) y (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
  caller [$ctx*] scal {r : Rank} (s : Shape r) (a : R) (x : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
    TensorRingOps.tensorScal a x (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
  caller [$ctx*] axpySelf {r : Rank} (s : Shape r) (a : R) (x : Tensor R (Fin (2 * s.numel))) => Tensor R (Fin (2 * s.numel)) :=
    TensorRingOps.tensorAxpySelf a x (halfLo (Layout.rowMajor s)) (halfHi (Layout.rowMajor s))
      (halfHi_injective (FinHTupleMap.Lemmas.injective_rowMajorMap s)) (half_disjoint _)
  caller [$ctx*] gemv {p q : Rank} (s : Shape p) (t : Shape q) (a : R) (beta : Option R) (A : Tensor R (Fin (s.prod t).numel))
      (x : Tensor R (Fin t.numel)) (y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
    TensorRingOps.tensorGemv false a beta A (Layout.rowMajor (s.prod t)) x (Layout.rowMajor t) y (Layout.rowMajor s)
      (FinHTupleMap.Lemmas.injective_rowMajorMap s)
  caller [$ctx*] gemvNew {p q : Rank} (s : Shape p) (t : Shape q) (a : R) (A : Tensor R (Fin (s.prod t).numel))
      (x : Tensor R (Fin t.numel)) => Tensor R (Fin s.numel) :=
    TensorRingOps.tensorGemvNew false a A (Layout.rowMajor (s.prod t)) x (Layout.rowMajor t)
  caller [$ctx*] ger {p q : Rank} (s : Shape p) (t : Shape q) (a : R) (x : Tensor R (Fin s.numel)) (y : Tensor R (Fin t.numel))
      (A : Tensor R (Fin (s.prod t).numel)) => Tensor R (Fin (s.prod t).numel) :=
    TensorRingOps.tensorGer a x (Layout.rowMajor s) y (Layout.rowMajor t) A (Layout.rowMajor (s.prod t))
      (FinHTupleMap.Lemmas.injective_rowMajorMap _)
  caller [$ctx*] gemm {p q u v : Rank} (b : Shape p) (i : Shape q) (j : Shape u) (k : Shape v) (a : R) (beta : Option R)
      (A : Tensor R (Fin (b.prod (i.prod k)).numel)) (B : Tensor R (Fin (b.prod (k.prod j)).numel))
      (C : Tensor R (Fin (b.prod (i.prod j)).numel)) => Tensor R (Fin (b.prod (i.prod j)).numel) :=
    TensorRingOps.tensorGemm false false a beta A (Layout.rowMajor _) B (Layout.rowMajor _) C (Layout.rowMajor _)
      (FinHTupleMap.Lemmas.injective_rowMajorMap _)
  caller [$ctx*] gemmNew {p q u v : Rank} (b : Shape p) (i : Shape q) (j : Shape u) (k : Shape v) (a : R)
      (A : Tensor R (Fin (b.prod (i.prod k)).numel)) (B : Tensor R (Fin (b.prod (k.prod j)).numel)) =>
      Tensor R (Fin (b.prod (i.prod j)).numel) :=
    TensorRingOps.tensorGemmNew false false a A (Layout.rowMajor _) B (Layout.rowMajor _)
  caller [$ctx*] copySlice {r : Rank} (s : Shape r) (x y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
    TensorType.copySlice x (Layout.colMajor s) y (Layout.rowMajor s) (FinHTupleMap.Lemmas.injective_rowMajorMap s)
  caller [$ctx*] copySliceSelf {r : Rank} (s : Shape r) (x : Tensor R (Fin (2 * s.numel))) => Tensor R (Fin (2 * s.numel)) :=
    TensorType.copySliceSelf x (halfLo (Layout.rowMajor s)) (halfHi (Layout.rowMajor s))
      (halfHi_injective (FinHTupleMap.Lemmas.injective_rowMajorMap s)) (half_disjoint _)
  caller [$ctx*] swapSliceSelf {r : Rank} (s : Shape r) (h : (halfLo (Layout.rowMajor s)).Injective)
      (x : Tensor R (Fin (2 * s.numel))) => Tensor R (Fin (2 * s.numel)) :=
    TensorType.swapSliceSelf x (halfLo (Layout.rowMajor s)) (halfHi (Layout.rowMajor s)) h
      (halfHi_injective (FinHTupleMap.Lemmas.injective_rowMajorMap s)) (half_disjoint _)
  caller [$ctx*] copyGather (n width : Nat) (map : LookupMap n n) (x : Tensor R (Fin (n * width))) =>
      Tensor R (Fin (n * width)) :=
    TensorType.copyGather x map)

set_option hygiene false in
/-- The caller of the scatter-add, whose instance is not in the models. -/
local macro "scatter_caller " ctx:bracketedBinder* : command => `(
  caller [$ctx*] scatterAdd {r : Rank} (s : Shape r) (x y : Tensor R (Fin s.numel)) => Tensor R (Fin s.numel) :=
    TensorScatterAddOps.tensorScatterAdd x (Layout.rowMajor s) y (Layout.rowMajor s))

namespace Real

method_callers (R : Type) {Rs : Type} [RealModelOps R Rs]
scatter_caller (R : Type) {Rs : Type} [RealModelOps R Rs] [TensorScatterAddOps Rs R]

end Real

namespace Cplx

method_callers (R : Type) {Rs S Ss : Type} [RealModelOps S Ss] [ComplexModelOps S R Rs]
scatter_caller (R : Type) {Rs S Ss : Type} [RealModelOps S Ss] [ComplexModelOps S R Rs] [TensorScatterAddOps Rs R]

end Cplx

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

instance {n : Nat} : Bits (Tensor Complex64 (Fin n)) :=
  ⟨fun x => Id.run do
    let mut h : UInt64 := 14695981039346656037
    for hi : i in [0:n] do
      let z := x[(⟨i, hi.upper⟩ : Fin n)]
      h := mix (mix h z.re.toBits) z.im.toBits
    return h⟩
instance {n : Nat} : Bits (Tensor Complex32 (Fin n)) :=
  ⟨fun x => Id.run do
    let mut h : UInt64 := 14695981039346656037
    for hi : i in [0:n] do
      let z := x[(⟨i, hi.upper⟩ : Fin n)]
      h := mix (mix h z.re.toBits.toUInt64) z.im.toBits.toUInt64
    return h⟩
instance : Bits Complex64 := ⟨fun z => mix (mix 14695981039346656037 z.re.toBits) z.im.toBits⟩
instance : Bits Complex32 := ⟨fun z => mix (mix 14695981039346656037 z.re.toBits.toUInt64) z.im.toBits.toUInt64⟩

/-- The table `i ↦ n - 1 - i`. -/
def reversed (n : Nat) : LookupMap n n := LookupMap.ofFn fun i => ⟨n - 1 - i.val, by omega⟩

/-- `halfLo L` is injective when `L` is. -/
theorem halfLo_injective {r : Rank} {shape : Shape r} {N : Nat} {L : Layout shape h(N)} (hL : L.Injective) :
    (halfLo L).Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _ (FinHTupleMap.Lemmas.injective_contiguous1D 0 (by omega)) hL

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
/-- Declares `allRows : Nat → IO Unit` in the current namespace, the rows at the scalar `K` with the conversion `f` of a `Float`;
`near v` is a number of the scalar near `1`. -/
local macro "rows " K:ident f:term:max near:term:max : command => `(
  /-- The rows of the methods over one shape. -/
  @[inline] def vecRows {r : Rank} (reps : Nat) (label : String) (s : Shape r) : IO Unit := do
    let a : $K := $f 0.75
    let x : Tensor $K (Fin s.numel) := mk $f s.numel 1
    let y : Tensor $K (Fin s.numel) := mk $f s.numel 2
    -- factors near `1`: a tensor scaled a million times leaves neither the range nor the normal numbers
    let c : $K := $near (-1)
    let z : Tensor $K (Fin s.numel) := mk $near s.numel 4
    row reps s!"sum {label}" a (fun _ => sumG $K s x) (fun _ => sum $K s x)
    row reps s!"dot {label}" a (fun _ => dotG $K s x y) (fun _ => dot $K s x y)
    row reps s!"dotSelf {label}" a (fun _ => dotSelfG $K s x) (fun _ => dotSelf $K s x)
    row reps s!"axpy {label}" y (fun y => axpyG $K s a x y) (fun y => axpy $K s a x y)
    row reps s!"mul {label}" y (fun y => mulG $K s z y) (fun y => mul $K s z y)
    row reps s!"scal {label}" y (fun y => scalG $K s c y) (fun y => scal $K s c y)
    row reps s!"axpySelf {label}" (mk $f (2 * s.numel) 3 : Tensor $K (Fin (2 * s.numel))) (fun y => axpySelfG $K s a y)
      (fun y => axpySelf $K s a y)
    row reps s!"copySlice {label}" y (fun y => copySliceG $K s x y) (fun y => copySlice $K s x y)
    row reps s!"copySliceSelf {label}" (mk $f (2 * s.numel) 3 : Tensor $K (Fin (2 * s.numel)))
      (fun y => copySliceSelfG $K s y) (fun y => copySliceSelf $K s y)
    let h := halfLo_injective (FinHTupleMap.Lemmas.injective_rowMajorMap s)
    row reps s!"swapSliceSelf {label}" (mk $f (2 * s.numel) 3 : Tensor $K (Fin (2 * s.numel)))
      (fun y => swapSliceSelfG $K s h y) (fun y => swapSliceSelf $K s h y)
    row reps s!"scatterAdd {label}" y (fun y => scatterAddG $K s x y) (fun y => scatterAdd $K s x y)

  /-- The rows of the methods of a matrix. -/
  @[inline] def matRows {p q : Rank} (reps : Nat) (label : String) (s : Shape p)
      (t : Shape q) : IO Unit := do
    let a : $K := $f 0.75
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
    let a : $K := $f 0.75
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
    for n in [3, 16, 64] do
      let map := reversed n
      row reps s!"copyGather {n}" (mk $f (n * 1) 1 : Tensor $K (Fin (n * 1))) (fun x => copyGatherG $K n 1 map x)
        (fun x => copyGather $K n 1 map x)
      row reps s!"copyGather {n} of 3" (mk $f (n * 3) 1 : Tensor $K (Fin (n * 3))) (fun x => copyGatherG $K n 3 map x)
        (fun x => copyGather $K n 3 map x)
    for n in [3, 8, 16, 64] do
      matRows reps s!"{n}x{n}" h(n) h(n)
      mulRows reps s!"{n}x{n}x{n}" .unit h(n) h(n) h(n)
    for n in [3, 8] do
      matRows reps s!"({n}x{n})x({n}x{n})" h(n, n) h(n, n)
    for (b, i, j, k) in [(100, 8, 1, 8), (100, 1, 1, 8), (400, 2, 1, 2), (100, 4, 4, 4), (100, 16, 2, 16)] do
      mulRows reps s!"{b} of {i}x{k}x{j}" h(b) h(i) h(j) h(k))

namespace Real.F64

rows Float64 (fun x => x) (fun v => 1 + 1e-7 * v)

end Real.F64

namespace Real.F32

rows Float32 Float.toFloat32 (fun v => (1 + 1e-7 * v).toFloat32)

end Real.F32

namespace Cplx.C64

rows Complex64 (fun x => ⟨x, 0.5 - x⟩) (fun v => ⟨1 + 1e-7 * v, 0⟩)

end Cplx.C64

namespace Cplx.C32

rows Complex32 (fun x => ⟨x.toFloat32, (0.5 - x).toFloat32⟩) (fun v => ⟨(1 + 1e-7 * v).toFloat32, 0⟩)

end Cplx.C32

/-- The program. -/
def run (args : List String) : IO Unit := do
  let reps := (args.findSome? String.toNat?).getD 5
  let want := args.filter (·.toNat?.isNone)
  for (name, table) in [("f64", Real.F64.allRows), ("f32", Real.F32.allRows), ("c64", Cplx.C64.allRows),
      ("c32", Cplx.C32.allRows)] do
    if want.isEmpty || want.contains name then table reps

end NumLean.Benchmarks.Host.Instance

/-- `lake exe hostInstanceBench [reps] [f64] [f32] [c64] [c32]`. -/
def main (args : List String) : IO Unit := NumLean.Benchmarks.Host.Instance.run args
