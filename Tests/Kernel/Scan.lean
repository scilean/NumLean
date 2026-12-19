/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import NumLean.Kernel.Scan
public import Tests.Kernel.Util

/-!
# `Tensor.scan`: prefix sums over the axes a layout selects

On host tensors at `Float64` and `Float32`, compiled launches:

* **the values**, with small integers (every order of the additions gives the same sums): vectors of `0 … 70000`
  entries (one block, one level, several levels, a last block that is not whole), the rows and the columns of
  matrices (`Layout.id`, `Layout.swap`), the middle axis of a tensor of three axes, inclusive and exclusive, against
  the left fold;
* **the bits do not depend on the threads**: hashes of the scans of data that round, computed here and in child
  processes with `NUMLEAN_THREADS` = `1` and `3` (`child`, the variable `NUMLEAN_TEST_SCAN_CHILD`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Scan

open NumLean NumLean.Tensor NumLean.KernelLang NumLean.Tests.KernelLang

/-- Small integers in `[-4, 4]`: every sum of them is exact. -/
def ival (i : Nat) : Float := Float.ofNat ((i * 7919 + 13) % 9) - 4.0

/-- Data that round: values in `[-4, 4]` that are not small integers. -/
def rval (i : Nat) : Float := (Float.ofNat ((i * 7919 + 13) % 4001) - 2000.0) * 0.00123

/-- The prefix sums of a list by the left fold. -/
def naive (k : ScanKind) (l : List Float) : List Float :=
  let (_, out) := l.foldl (fun (acc, out) v =>
    match k with
    | .inclusive => (acc + v, out.push (acc + v))
    | .exclusive => (acc + v, out.push acc)) ((0 : Float), (#[] : Array Float))
  out.toList

/-- The layout of a vector: no batch axis. -/
def vecL (n : Nat) : Layout (h().prod h(n)) h(n) := FinHTupleMap.sndMap h() h(n)

theorem vecL_bij (n : Nat) : (vecL n).Bijective := FinHTupleMap.Lemmas.bijective_sndMap_unit h(n)

/-- The rows of an `m x n` matrix: the batch is the row, the sum runs along it. -/
def rowsL (m n : Nat) : Layout (h(m).prod h(n)) h(m, n) := Layout.id h(m, n)

theorem rowsL_bij (m n : Nat) : (rowsL m n).Bijective := FinHTupleMap.Lemmas.bijective_id _

/-- The columns of an `m x n` matrix: the batch is the column, the sum runs down it. -/
def colsL (m n : Nat) : Layout (h(n).prod h(m)) h(m, n) := Layout.swap h(n) h(m)

theorem colsL_bij (m n : Nat) : (colsL m n).Bijective := FinHTupleMap.Lemmas.bijective_swap h(n) h(m)

/-- The vector scan at `Float64` against the fold. -/
def vecCase (k : ScanKind) (n : Nat) : IO Unit := do
  let x : Float^[n] := Tensor.ofFn fun i => ival i.val
  let y := x.scan k (vecL n) (vecL_bij n)
  let ref := naive k ((List.finRange n).map fun i => x[i])
  let got := (List.finRange n).map fun i => y[i]
  check (got.map Float.toBits == ref.map Float.toBits) s!"vector {repr k} n = {n}"

/-- The row and the column scans of an `m x n` matrix at `Float64` against the fold. -/
def matCase (k : ScanKind) (m n : Nat) : IO Unit := do
  let x : Float^[m, n] := Tensor.ofFn fun ij => ival (ij.1.val * n + ij.2.val + 3)
  let yr := x.scan k (rowsL m n) (rowsL_bij m n)
  let yc := x.scan k (colsL m n) (colsL_bij m n)
  for i in List.finRange m do
    let ref := naive k ((List.finRange n).map fun j => x[i, j])
    check (((List.finRange n).map fun j => yr[i, j].toBits) == ref.map Float.toBits) s!"rows {repr k} {m}x{n} row {i}"
  for j in List.finRange n do
    let ref := naive k ((List.finRange m).map fun i => x[i, j])
    check (((List.finRange m).map fun i => yc[i, j].toBits) == ref.map Float.toBits) s!"cols {repr k} {m}x{n} col {j}"

/-- The middle axis of an `a x b x c` tensor: the batch is `(a, c)`, the sum runs along `b`. -/
def midL (a b c : Nat) : Layout ((h(a).prod h(c)).prod h(b)) h(a, b, c) :=
  let π := FinHTupleMap.fstMap (h(a).prod h(c)) h(b)
  ((FinHTupleMap.fstMap h(a) h(c)).comp π).prod
    ((FinHTupleMap.sndMap (h(a).prod h(c)) h(b)).prod ((FinHTupleMap.sndMap h(a) h(c)).comp π))

theorem midL_bij (a b c : Nat) : (midL a b c).Bijective := by
  constructor
  · intro ⟨.prod (.prod i k) j, hi⟩ ⟨.prod (.prod i' k') j', hi'⟩ h
    have h' := congrArg FinHTuple.val h
    simp [midL, FinHTupleMap.evalFin, FinHTupleMap.Lemmas.eval_prod, FinHTupleMap.Lemmas.eval_fst,
      FinHTupleMap.Lemmas.eval_snd, FinHTupleMap.Lemmas.id_eval, FinHTupleMap.Lemmas.eval_comp] at h'
    apply FinHTuple.Lemmas.ext
    simp [h'.1, h'.2.1, h'.2.2]
  · intro ⟨.prod i (.prod j k), h⟩
    exact ⟨⟨.prod (.prod i k) j, ⟨⟨h.1, h.2.2⟩, h.2.1⟩⟩, by
      apply FinHTuple.Lemmas.ext
      simp [midL, FinHTupleMap.evalFin, FinHTupleMap.Lemmas.eval_prod, FinHTupleMap.Lemmas.eval_fst,
        FinHTupleMap.Lemmas.eval_snd, FinHTupleMap.Lemmas.id_eval, FinHTupleMap.Lemmas.eval_comp]⟩

/-- The scan of the middle axis of an `a x b x c` tensor at `Float64` against the fold. -/
def midCase (k : ScanKind) (a b c : Nat) : IO Unit := do
  let x : Float^[a, b, c] := Tensor.ofFn fun ijk => ival ((ijk.1.val * b + ijk.2.1.val) * c + ijk.2.2.val)
  let y := x.scan k (midL a b c) (midL_bij a b c)
  for i in List.finRange a do
    for l in List.finRange c do
      let ref := naive k ((List.finRange b).map fun j => x[i, j, l])
      check (((List.finRange b).map fun j => y[i, j, l].toBits) == ref.map Float.toBits)
        s!"middle {repr k} {a}x{b}x{c} at {i}, {l}"

/-- The vector scan at `Float32` against the fold (at `Float32`). -/
def vecCase32 (k : ScanKind) (n : Nat) : IO Unit := do
  let x : Float32^[n] := Tensor.ofFn fun i => (ival i.val).toFloat32
  let y := x.scan k (vecL n) (vecL_bij n)
  let ref := naive k ((List.finRange n).map fun i => x[i].toFloat)
  check (((List.finRange n).map fun i => y[i].toFloat.toBits) == ref.map Float.toBits) s!"vector f32 {repr k} n = {n}"

/-- A hash of the bits of the scans of data that round: a vector of `70001` entries, the columns of a `300 x 301`
matrix, inclusive and exclusive. A function of `()`, never extracted: as a constant the module would compute it when
it is initialized, in every process of the test program. -/
@[never_extract, noinline] def hashes (_ : Unit) : String := Id.run do
  let n := 70001
  let x : Float^[n] := Tensor.ofFn fun i => rval i.val
  let mut out := #[]
  for k in [ScanKind.inclusive, .exclusive] do
    let y := x.scan k (vecL n) (vecL_bij n)
    out := out.push ((List.finRange n).foldl (fun h i => mixHash h y[i].toBits) 7)
    let A : Float^[300, 301] := Tensor.ofFn fun ij => rval (ij.1.val * 301 + ij.2.val)
    let yc := A.scan k (colsL 300 301) (colsL_bij 300 301)
    out := out.push ((List.finRange (300 * 301)).foldl (fun h i => mixHash h (yc.data.getD i.val 0).toBits) 7)
  -- the sum and the dot product of the host (`Tensor.sum`, `Tensor.dot`: blocks from `2^18` entries)
  for n in [2 ^ 18, 2 ^ 18 + 12345, 2 ^ 20 + 1] do
    let x : Float^[n] := Tensor.ofFn fun i => rval i.val
    let y : Float^[n] := Tensor.ofFn fun i => rval (i.val + 5)
    out := out.push x.sum.toBits
    out := out.push (Tensor.dot x y).toBits
  return " ".intercalate (out.toList.map toString)

/-- **The sum and the dot product of the host against a fold**: within `n · 2⁻⁵² · Σ |xⱼ|`, through `Tensor.sum`,
`Tensor.dot`, of a vector (the blocks from `2^18` entries) and of the columns of a matrix (a layout that is not
row-major: one group). -/
def sumCase (n : Nat) : IO Unit := do
  let x : Float^[n] := Tensor.ofFn fun i => rval i.val
  let y : Float^[n] := Tensor.ofFn fun i => rval (i.val + 5)
  let (s, a) := (List.finRange n).foldl (fun (s, a) i => (s + x[i], a + x[i].abs)) ((0 : Float), (0 : Float))
  let (d, b) := (List.finRange n).foldl (fun (d, b) i => (d + x[i] * y[i], b + (x[i] * y[i]).abs))
    ((0 : Float), (0 : Float))
  let tol := fun (m : Float) => 2 * n.toFloat * 2.3e-16 * m + 1e-300
  check ((x.sum - s).abs ≤ tol a) s!"sum {n}: {x.sum} against {s}"
  check ((Tensor.dot x y - d).abs ≤ tol b) s!"dot {n}: {Tensor.dot x y} against {d}"

/-- The sum of a matrix through `Tensor.sum`: a row-major layout of two axes (the blocks from `2^18` entries). -/
def sumMatCase (m n : Nat) : IO Unit := do
  let A : Float^[m, n] := Tensor.ofFn fun ij => rval (ij.1.val * n + ij.2.val)
  let s := (List.finRange (m * n)).foldl (fun s i => s + (A.data.getD i.val 0)) (0 : Float)
  let a := (List.finRange (m * n)).foldl (fun s i => s + (A.data.getD i.val 0).abs) (0 : Float)
  check ((A.sum - s).abs ≤ 2 * (m * n).toFloat * 2.3e-16 * a + 1e-300) s!"sum {m}x{n}: {A.sum} against {s}"

/-- The child process of the thread test: prints `hashes`. -/
public def child (_mode : String) : IO Unit := IO.println (hashes ())

/-- The hashes of a child process with `NUMLEAN_THREADS = t`. -/
def childHashes (t : Nat) : IO String := do
  let app ← IO.appPath
  let out ← IO.Process.output
    { cmd := app.toString, env := #[("NUMLEAN_TEST_SCAN_CHILD", some "hashes"), ("NUMLEAN_THREADS", some (toString t))] }
  unless out.exitCode == 0 do throw <| IO.userError s!"scan child with {t} threads: {out.stderr}"
  return out.stdout.trimAscii.toString

def run : IO Unit := do
  for k in [ScanKind.inclusive, .exclusive] do
    for n in [0, 1, 2, 3, 4, 5, 15, 16, 17, 31, 63, 64, 65, 255, 256, 257, 1000, 4096, 4097, 65537, 70000] do
      vecCase k n
    for n in [1, 16, 17, 4097] do vecCase32 k n
    for (m, n) in [(1, 1), (3, 17), (17, 3), (5, 300), (300, 5), (40, 41)] do matCase k m n
    for (a, b, c) in [(2, 3, 4), (3, 33, 2), (1, 300, 3)] do midCase k a b c
  for n in [1000, 2 ^ 18 - 1, 2 ^ 18, 2 ^ 18 + 1, 2 ^ 18 + 4095, 2 ^ 20 + 3] do sumCase n
  for (m, n) in [(512, 512), (511, 513), (3, 100000)] do sumMatCase m n
  let here := hashes ()
  for t in [1, 3] do
    let h ← childHashes t
    check (h == here) s!"scan with {t} threads: {h} against {here}"
  IO.println "Scan: values and threads ok"

end NumLean.Tests.KernelLang.Scan
