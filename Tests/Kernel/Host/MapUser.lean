module

public import NumLean
public meta import NumLean
public import Tests.Util

/-!
# Element-wise maps written as a user writes them: the compiled steps against the Lean function

A module outside the library, as a user's: `Tensor.map (fun v => …)` and `Tensor.zipWith` on `Float64` and
`Float32` tensors, with nothing else written. Their instance is `instTensorKernelOpsBufferFloat64` (`…32`), whose
code is the dispatch `Host.tensorKernelOpsAuto64` (`Kernel/Host/MapCode.lean`): above the thresholds the tree that
`compile_map` found runs by the compiled steps (`Host.mapRange`). Every result is compared **bit for bit** with the
Lean function at every entry (`Tensor.ofFn fun i => f x[i]`, which does not go through `TensorKernelOps`), on data
with zeros of both signs, infinities and NaN:

* `mapCases`, `zipCases`: maps and zips through `Tensor.map`, `Tensor.zipWith` (and a zip of a tensor with
  itself) at sizes around the thresholds and the chunk sizes; trees of every constructor, a captured scalar, a
  long tree (the higher threshold), maps by the C library (`sin`, `exp`: NumLean's loop by the dispatch);
* `offsetCases`: `TensorKernelOps.tensorMap` and `tensorZip` through layouts of one axis at an offset (only a part
  of the tensor is mapped);
* `rangeCases`: `Host.mapRange` itself, every constructor of `MapExpr` (also those that the dispatch leaves to
  NumLean's loop: `exp`, `log`, `sin`, `cos`), at offsets and with chunks of 1, 7 and 100 entries.

The checks run **under `#eval`** (`#guard` below: this module is interpreted, the library is compiled, so the
compiled steps run) and **in a compiled program** (`run`, called from the `main` of `Tests.lean`;
`Tests/Kernel/Host/run.sh Tests.Kernel.Host.MapUserRun`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.MapUser

open NumLean NumLean.Tensor NumLean.KernelLang

/-- Data with zeros of both signs, infinities, NaN, and numbers of both signs that are not exactly representable. -/
def num (i : Nat) : Float :=
  match i % 41 with
  | 0 => 0.0
  | 1 => -0.0
  | 2 => 1.0 / 0.0
  | 3 => -1.0 / 0.0
  | 4 => 0.0 / 0.0
  | _ => (Float.ofNat ((i * 7919) % 1013) - 506.3) / 7.3

/-- The bits of the entries of a tensor. -/
def bitsOf {R Rs : Type} {n : Nat} [HasDefaultFlatRepr R Rs] [ArrayType Rs R] (bits : R → UInt64)
    (x : Tensor R (Fin n)) : List UInt64 :=
  (List.finRange n).map fun i => bits x[i]

/-- The bits of the entries of a `Float64` tensor. -/
def bits64 {n : Nat} (x : Float64^[n]) : List UInt64 := (List.finRange n).map fun i => x[i].toBits

/-- The bits of the entries of a `Float32` tensor. -/
def bits32 {n : Nat} (x : Float32^[n]) : List UInt64 := (List.finRange n).map fun i => x[i].toBits.toUInt64

/-- `TensorKernelOps.tensorMap` through a layout, the tree found by `compile_map` as `Tensor.map` finds it. -/
@[inline] def mapThrough {K Ks : Type} [ROps K] [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [TensorKernelOps Ks K]
    (f : K → K) {r : Rank} {shape : Shape r} {n np : Nat} {k : MapExpr K 1 np} {params : Fin np → K}
    (x : K^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) (hk : IsMap₁ k params f := by compile_map) :
    K^[n] :=
  TensorKernelOps.tensorMap (Ks := Ks) f k params hk x xmap hx

/-- `TensorKernelOps.tensorZip` through two layouts, the tree found by `compile_map` as `Tensor.zipWith` finds
it. -/
@[inline] def zipThrough {K Ks : Type} [ROps K] [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [TensorKernelOps Ks K]
    (f : K → K → K) {r : Rank} {shape : Shape r} {m n np : Nat} {k : MapExpr K 2 np} {params : Fin np → K}
    (x : K^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective) (y : K^[m]) (ymap : Layout shape h(m))
    (hk : IsMap₂ k params f := by compile_map) : K^[n] :=
  TensorKernelOps.tensorZip (Ks := Ks) f k params hk x xmap hx y ymap

/-- The sizes: around the thresholds (2048 and 16384 at `Float32`, 4096 and 32768 at `Float64`) and the chunks. -/
def sizes : List Nat := [0, 1, 1000, 2047, 2048, 4095, 4096, 4097, 3 * 4096 + 17, 40000]

namespace PFloat64

/-- The maps at one size at `Float64`, through `Tensor.map`, against the Lean function. -/
def mapCasesAt (c : Float64) (n : Nat) : List (String × Bool) :=
  let x : Float64^[n] := Tensor.ofFn fun i => (num i.val)
  let ref (f : Float64 → Float64) : List UInt64 := bits64 (Tensor.ofFn fun i => f x[i] : Float64^[n])
  [(s!"Float64 affine {n}", bits64 (x.map fun v => v * 2.5 + 1.0) == ref fun v => v * 2.5 + 1.0),
   (s!"Float64 square {n}", bits64 (x.map fun v => v * v) == ref fun v => v * v),
   (s!"Float64 rational {n}", bits64 (x.map fun v => ((v * 0.5 + 0.25) * v - 1.5) / (v * v + 1.0))
      == ref fun v => ((v * 0.5 + 0.25) * v - 1.5) / (v * v + 1.0)),
   (s!"Float64 minmax {n}", bits64 (x.map fun v => ROps.max (ROps.abs v - 1.0) (ROps.min v 0.5) / (-v))
      == ref fun v => ROps.max (ROps.abs v - 1.0) (ROps.min v 0.5) / (-v)),
   (s!"Float64 captured {n}", bits64 (x.map fun v => ROps.sqrt (v * v + c) - c * v)
      == ref fun v => ROps.sqrt (v * v + c) - c * v),
   (s!"Float64 scalar left {n}", bits64 (x.map fun v => 3.0 - 2.0 / v) == ref fun v => 3.0 - 2.0 / v),
   (s!"Float64 library {n}", bits64 (x.map fun v => 2 * ROps.sin v + ROps.exp v)
      == ref fun v => 2 * ROps.sin v + ROps.exp v)]

/-- The zips at one size at `Float64`, through `Tensor.zipWith`, against the Lean function. -/
def zipCasesAt (n : Nat) : List (String × Bool) :=
  let x : Float64^[n] := Tensor.ofFn fun i => (num i.val)
  let y : Float64^[n] := Tensor.ofFn fun i => (num (3 * i.val + 11))
  let ref (f : Float64 → Float64 → Float64) : List UInt64 := bits64 (Tensor.ofFn fun i => f x[i] y[i] : Float64^[n])
  [(s!"Float64 zip mul add {n}", bits64 (x.zipWith (fun u w => u * w + u) y) == ref fun u w => u * w + u),
   (s!"Float64 zip {n}", bits64 (x.zipWith (fun u w => (u - w) / (ROps.abs w + 1.0) - ROps.min u w) y)
      == ref fun u w => (u - w) / (ROps.abs w + 1.0) - ROps.min u w),
   (s!"Float64 zip y {n}", bits64 (x.zipWith (fun _ w => w * w - 1.0) y) == ref fun _ w => w * w - 1.0),
   (s!"Float64 zip self {n}", bits64 (x.zipWith (fun u w => u * w - u) x)
      == bits64 (Tensor.ofFn fun i => x[i] * x[i] - x[i] : Float64^[n]))]

/-- Maps and zips at `Float64` through layouts of one axis at an offset: the entries `5, …, n + 4` of `x` (and
`3, …` of `y`). -/
def offsetCasesAt (n : Nat) : List (String × Bool) :=
  let x : Float64^[n + 10] := Tensor.ofFn fun i => (num i.val)
  let y : Float64^[n + 4] := Tensor.ofFn fun i => (num (5 * i.val + 1))
  let xmap : Layout h(n) h(n + 10) := Layout.contiguous1D 5 (by omega)
  let ymap : Layout h(n) h(n + 4) := Layout.contiguous1D 3 (by omega)
  let m := mapThrough (fun (v : Float64) => v * v - 0.5 * v) x xmap (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
  let z := zipThrough (fun (u w : Float64) => u / w + w) x xmap (FinHTupleMap.Lemmas.injective_contiguous1D _ _) y ymap
  [(s!"Float64 offset map {n}", bits64 m
      == bits64 (Tensor.ofFn fun i => if 5 ≤ i.val ∧ i.val < n + 5 then x[i] * x[i] - 0.5 * x[i] else x[i] :
        Float64^[n + 10])),
   (s!"Float64 offset zip {n}", bits64 z
      == bits64 (Tensor.ofFn fun i =>
        if h : 5 ≤ i.val ∧ i.val < n + 5 then x[i] / y[(⟨i.val - 2, by omega⟩ : Fin (n + 4))]
          + y[(⟨i.val - 2, by omega⟩ : Fin (n + 4))]
        else x[i] : Float64^[n + 10]))]

end PFloat64

namespace PFloat32

/-- The maps at one size at `Float32`, through `Tensor.map`, against the Lean function. -/
def mapCasesAt (c : Float32) (n : Nat) : List (String × Bool) :=
  let x : Float32^[n] := Tensor.ofFn fun i => Float.toFloat32 (num i.val)
  let ref (f : Float32 → Float32) : List UInt64 := bits32 (Tensor.ofFn fun i => f x[i] : Float32^[n])
  [(s!"Float32 affine {n}", bits32 (x.map fun v => v * 2.5 + 1.0) == ref fun v => v * 2.5 + 1.0),
   (s!"Float32 square {n}", bits32 (x.map fun v => v * v) == ref fun v => v * v),
   (s!"Float32 rational {n}", bits32 (x.map fun v => ((v * 0.5 + 0.25) * v - 1.5) / (v * v + 1.0))
      == ref fun v => ((v * 0.5 + 0.25) * v - 1.5) / (v * v + 1.0)),
   (s!"Float32 minmax {n}", bits32 (x.map fun v => ROps.max (ROps.abs v - 1.0) (ROps.min v 0.5) / (-v))
      == ref fun v => ROps.max (ROps.abs v - 1.0) (ROps.min v 0.5) / (-v)),
   (s!"Float32 captured {n}", bits32 (x.map fun v => ROps.sqrt (v * v + c) - c * v)
      == ref fun v => ROps.sqrt (v * v + c) - c * v),
   (s!"Float32 scalar left {n}", bits32 (x.map fun v => 3.0 - 2.0 / v) == ref fun v => 3.0 - 2.0 / v),
   (s!"Float32 library {n}", bits32 (x.map fun v => 2 * ROps.sin v + ROps.exp v)
      == ref fun v => 2 * ROps.sin v + ROps.exp v)]

/-- The zips at one size at `Float32`, through `Tensor.zipWith`, against the Lean function. -/
def zipCasesAt (n : Nat) : List (String × Bool) :=
  let x : Float32^[n] := Tensor.ofFn fun i => Float.toFloat32 (num i.val)
  let y : Float32^[n] := Tensor.ofFn fun i => Float.toFloat32 (num (3 * i.val + 11))
  let ref (f : Float32 → Float32 → Float32) : List UInt64 := bits32 (Tensor.ofFn fun i => f x[i] y[i] : Float32^[n])
  [(s!"Float32 zip mul add {n}", bits32 (x.zipWith (fun u w => u * w + u) y) == ref fun u w => u * w + u),
   (s!"Float32 zip {n}", bits32 (x.zipWith (fun u w => (u - w) / (ROps.abs w + 1.0) - ROps.min u w) y)
      == ref fun u w => (u - w) / (ROps.abs w + 1.0) - ROps.min u w),
   (s!"Float32 zip y {n}", bits32 (x.zipWith (fun _ w => w * w - 1.0) y) == ref fun _ w => w * w - 1.0),
   (s!"Float32 zip self {n}", bits32 (x.zipWith (fun u w => u * w - u) x)
      == bits32 (Tensor.ofFn fun i => x[i] * x[i] - x[i] : Float32^[n]))]

/-- Maps and zips at `Float32` through layouts of one axis at an offset: the entries `5, …, n + 4` of `x` (and
`3, …` of `y`). -/
def offsetCasesAt (n : Nat) : List (String × Bool) :=
  let x : Float32^[n + 10] := Tensor.ofFn fun i => Float.toFloat32 (num i.val)
  let y : Float32^[n + 4] := Tensor.ofFn fun i => Float.toFloat32 (num (5 * i.val + 1))
  let xmap : Layout h(n) h(n + 10) := Layout.contiguous1D 5 (by omega)
  let ymap : Layout h(n) h(n + 4) := Layout.contiguous1D 3 (by omega)
  let m := mapThrough (fun (v : Float32) => v * v - 0.5 * v) x xmap (FinHTupleMap.Lemmas.injective_contiguous1D _ _)
  let z := zipThrough (fun (u w : Float32) => u / w + w) x xmap (FinHTupleMap.Lemmas.injective_contiguous1D _ _) y ymap
  [(s!"Float32 offset map {n}", bits32 m
      == bits32 (Tensor.ofFn fun i => if 5 ≤ i.val ∧ i.val < n + 5 then x[i] * x[i] - 0.5 * x[i] else x[i] :
        Float32^[n + 10])),
   (s!"Float32 offset zip {n}", bits32 z
      == bits32 (Tensor.ofFn fun i =>
        if h : 5 ≤ i.val ∧ i.val < n + 5 then x[i] / y[(⟨i.val - 2, by omega⟩ : Fin (n + 4))]
          + y[(⟨i.val - 2, by omega⟩ : Fin (n + 4))]
        else x[i] : Float32^[n + 10]))]

end PFloat32


section Range

variable {R Rs : Type} [ROps R] [HasDefaultFlatRepr R Rs] [ArrayType Rs R]
  {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [Host.MapSteps R]

/-- A tree of every constructor of one input: `max (sqrt |x| * p₀ - 1.5) (sin x / (cos x + 3)) + min (log |x|)
(exp (-x))`. -/
def t1 : MapExpr R 1 1 :=
  .add (.max (.sub (.mul (.sqrt (.abs (.var 0))) (.param 0)) (.lit (OfScientific.ofScientific 15 true 1)))
      (.div (.sin (.var 0)) (.add (.cos (.var 0)) (.lit (OfScientific.ofScientific 3 false 0)))))
    (.min (.log (.abs (.var 0))) (.exp (.neg (.var 0))))

/-- A tree of two inputs with a subtree without an input: `(x - y * p₀) / (p₀ * p₀ + y) - min x x`. -/
def t2 : MapExpr R 2 1 :=
  .sub (.div (.sub (.var 0) (.mul (.var 1) (.param 0))) (.add (.mul (.param 0) (.param 0)) (.var 1)))
    (.min (.var 0) (.var 0))

/-- A tree whose root reads the second input only: `exp y - y`. -/
def t3 : MapExpr R 2 0 := .sub (.exp (.var 1)) (.var 1)

/-- `Host.mapRange` of the node of `t` against `MapExpr.eval` of `t` at every entry: the entries `x0, …, x0 + N - 1`
of `x` mapped (with the entries `y0, …` of `y`), the others unchanged. -/
@[specialize] def rangeCase {nv np : Nat} (bits : R → UInt64) (t : MapExpr R nv np) (params : Fin np → R)
    {n k : Nat} (x : R^[n]) (y : R^[k]) (x0 y0 N C : Nat) : Bool :=
  let r := Host.mapRange params (Host.MapRun.compile t) x y x0 y0 N C
  let ref : R^[n] := Tensor.ofFn fun i =>
    if x0 ≤ i.val ∧ i.val < x0 + N then
      t.eval (fun j => if j.val = 0 then x[i] else Host.MapRun.rd y ((y0 : Int) + ((i.val : Int) - x0))) params
    else x[i]
  bitsOf bits r == bitsOf bits ref

/-- `Host.mapRange` over every constructor, at offsets, with chunks of 1, 7 and 100 entries. -/
@[specialize] def rangeCases (ofFloat : Float → R) (bits : R → UInt64) : List (String × Bool) :=
  let x : R^[1000] := Tensor.ofFn fun i => ofFloat (num i.val)
  let y : R^[700] := Tensor.ofFn fun i => ofFloat (num (7 * i.val + 2))
  let p : R := ofFloat 0.75
  [("range t1 C=7", rangeCase bits t1 ![p] x x 13 0 950 7),
   ("range t1 C=100", rangeCase bits t1 ![p] x x 0 0 1000 100),
   ("range t1 C=1", rangeCase bits t1 ![p] x x 990 0 10 1),
   ("range t2 C=7", rangeCase bits t2 ![p] x y 100 37 600 7),
   ("range t2 C=100", rangeCase bits t2 ![p] x y 0 0 700 100),
   ("range t3 C=100", rangeCase bits t3 (fun i => nomatch i) x y 50 3 640 100)]

end Range

/-- Every check at `Float64` and `Float32`, with its name. -/
def checks : List (String × Bool) :=
  (sizes.flatMap fun n =>
    PFloat64.mapCasesAt 0.7 n ++ PFloat64.zipCasesAt n ++ PFloat64.offsetCasesAt n ++
    PFloat32.mapCasesAt 0.7 n ++ PFloat32.zipCasesAt n ++ PFloat32.offsetCasesAt n) ++
  rangeCases (R := Float64) id Float.toBits ++
  rangeCases (R := Float32) Float.toFloat32 (fun x => x.toBits.toUInt64)

/-- The names of the checks that fail. -/
def failures : List String := (checks.filter fun c => !c.2).map (·.1)

/-- The checks in a compiled program. -/
def run : IO Unit := do
  for (name, ok) in checks do
    Tests.Util.check s!"MapUser {name}" ok
  IO.println s!"MapUser: {checks.length} maps written as a user writes them equal the Lean functions bit for bit"

/-! The same checks under `#eval`: this module is interpreted, the library compiled. -/

#guard failures == []

end NumLean.Tests.KernelLang.Host.MapUser
