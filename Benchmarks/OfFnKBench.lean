/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import NumLean
import NumLean.Kernel.OfFn.Compile
import NumLean.Kernel.OfFnLemmas

/-!
# `Tensor.ofFnK` against `Tensor.ofFn`

`lake build ofFnKBench && taskset -c <core> .lake/build/bin/ofFnKBench` (`--text`: the host C of the kernels of
every case, to compare two versions by their C where timings are noisy)

Each case is one body written twice, `Tensor.ofFn fun j => …` and `Tensor.ofFnK fun j => …`, at `Float64`. The
second is translated to a kernel by `compile_ofFn` and runs as compiled C (by the JIT at its first launch). For every case and
size: whether the two tensors agree bit for bit, and the median time of each in ns per element.

The cases are bodies of the GradBench benchmarks of NumLeanAD:

* `scale2`: `2 · A[i, j]` over `Fin m × Fin n` (the case D of `FinIndexBench`: the decode of a pair index);
* `minor`: the minor of `det` (a pair index, `succ`/`castSucc`, an `if` on the index);
* `ode`: the right side of `ode` (a `dite`, a read at `i - 1`);
* `cell`: the cell of `lstm` (`let`s, `exp`, reads with four indices);
* `transpose`: `A[j, i]`;
* `stage3`, `diff14`: a launch on two axes with an inner axis of 3, and elements `R^⟦14⟧` (Lanyon's Euler shapes).
-/

open NumLean NumLean.Tensor NumLean.KernelLang

/-! ### The cases -/

@[inline] def sigmoid (x : Float64) : Float64 := 1 / (1 + ROps.exp (-x))

@[noinline] def scale2F (A : Float64^[m, n]) : Float64^[m, n] := Tensor.ofFn fun ij => A[ij.1, ij.2] * 2
@[noinline] def scale2K (A : Float64^[m, n]) : Float64^[m, n] := Tensor.ofFnK fun ij => A[ij.1, ij.2] * 2

@[noinline] def minorF (A : Float64^[m + 2, m + 2]) (j : Fin (m + 2)) : Float64^[m + 1, m + 1] :=
  Tensor.ofFn fun rc => A[rc.1.succ, if rc.2.val < j.val then rc.2.castSucc else rc.2.succ]
@[noinline] def minorK (A : Float64^[m + 2, m + 2]) (j : Fin (m + 2)) : Float64^[m + 1, m + 1] :=
  Tensor.ofFnK fun rc => A[rc.1.succ, if rc.2.val < j.val then rc.2.castSucc else rc.2.succ]

@[noinline] def odeF (x y : Float64^[n]) : Float64^[n] :=
  Tensor.ofFn fun i => if h : i.val = 0 then x[i] else x[i] * y[(⟨i.val - 1, by omega⟩ : Fin n)]
@[noinline] def odeK (x y : Float64^[n]) : Float64^[n] :=
  Tensor.ofFnK fun i => if h : i.val = 0 then x[i] else x[i] * y[(⟨i.val - 1, by omega⟩ : Fin n)]

@[noinline] def cellF (input hidden cell : Float64^[b]) (W : Float64^[l, 2, 4, b]) (i : Fin l) : Float64^[b] :=
  Tensor.ofFn fun j =>
    let f := sigmoid (input[j] * W[i, 0, 0, j] + W[i, 1, 0, j])
    let g := sigmoid (hidden[j] * W[i, 0, 1, j] + W[i, 1, 1, j])
    let u := ROps.tanh (hidden[j] * W[i, 0, 2, j] + W[i, 1, 2, j])
    cell[j] * f + g * u
@[noinline] def cellK (input hidden cell : Float64^[b]) (W : Float64^[l, 2, 4, b]) (i : Fin l) : Float64^[b] :=
  Tensor.ofFnK fun j =>
    let f := sigmoid (input[j] * W[i, 0, 0, j] + W[i, 1, 0, j])
    let g := sigmoid (hidden[j] * W[i, 0, 1, j] + W[i, 1, 1, j])
    let u := ROps.tanh (hidden[j] * W[i, 0, 2, j] + W[i, 1, 2, j])
    cell[j] * f + g * u

@[noinline] def transposeF (A : Float64^[m, n]) : Float64^[n, m] := Tensor.ofFn fun ij => A[ij.2, ij.1]
@[noinline] def transposeK (A : Float64^[m, n]) : Float64^[n, m] := Tensor.ofFnK fun ij => A[ij.2, ij.1]

@[inline] def sum (n : Nat) (f : Fin n → Float64) : Float64 := Fin.foldl n (fun s i => s + f i) 0

@[noinline] def sqDistsF (P : Float64^[n, d]) (C : Float64^[k, d]) : Float64^[n, k] :=
  Tensor.ofFn fun ij => sum d fun l => let r := P[ij.1, l] - C[ij.2, l]; r * r
@[noinline] def sqDistsK (P : Float64^[n, d]) (C : Float64^[k, d]) : Float64^[n, k] :=
  Tensor.ofFnK fun ij => sum d fun l => let r := P[ij.1, l] - C[ij.2, l]; r * r

@[inline] def triSize (d : Nat) : Nat := d * (d - 1) / 2

theorem triIdx_lt {d i j : Nat} (hij : i < j) (hj : j < d) :
    i * (2 * d - i - 1) / 2 + (j - i - 1) < triSize d := by
  unfold triSize
  obtain ⟨a, rfl⟩ : ∃ a, d = i + a + 2 := ⟨d - i - 2, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, j = i + 1 + b := ⟨j - i - 1, by omega⟩
  have h1 : 2 * (i + a + 2) - i - 1 = i + 2 * a + 3 := by omega
  have h2 : i + 1 + b - i - 1 = b := by omega
  have h3 : i + a + 2 - 1 = i + a + 1 := by omega
  rw [h1, h2, h3]
  have hb : b ≤ a := by omega
  have key : i * (i + 2 * a + 3) + 2 * b + 2 ≤ (i + a + 2) * (i + a + 1) := by nlinarith
  generalize i * (i + 2 * a + 3) = P at *
  generalize (i + a + 2) * (i + a + 1) = Q at *
  omega

@[inline] def triIdx {d : Nat} (i j : Fin d) (h : i.val < j.val) : Fin (triSize d) :=
  ⟨i.val * (2 * d - i.val - 1) / 2 + (j.val - i.val - 1), triIdx_lt h j.isLt⟩

@[noinline] def qTimesXF {d : Nat} (qrow : Float64^[d]) (lrow : Float64^[triSize d]) (xc : Float64^[d]) :
    Float64^[d] :=
  Tensor.ofFn fun j => qrow[j] * xc[j] + sum j.val fun i =>
    lrow[triIdx (⟨i.val, Nat.lt_trans i.isLt j.isLt⟩ : Fin d) j i.isLt] * xc[(⟨i.val, Nat.lt_trans i.isLt j.isLt⟩ : Fin d)]
@[noinline] def qTimesXK {d : Nat} (qrow : Float64^[d]) (lrow : Float64^[triSize d]) (xc : Float64^[d]) :
    Float64^[d] :=
  Tensor.ofFnK fun j => qrow[j] * xc[j] + sum j.val fun i =>
    lrow[triIdx (⟨i.val, Nat.lt_trans i.isLt j.isLt⟩ : Fin d) j i.isLt] * xc[(⟨i.val, Nat.lt_trans i.isLt j.isLt⟩ : Fin d)]

@[noinline] def nestedF (A : Float64^[p, m]) (B : Float64^[m, n]) : Float64^[p] :=
  Tensor.ofFn fun i => sum m fun j => let t := A[i, j]; t * sum n fun k => B[j, k] * t
@[noinline] def nestedK (A : Float64^[p, m]) (B : Float64^[m, n]) : Float64^[p] :=
  Tensor.ofFnK fun i => sum m fun j => let t := A[i, j]; t * sum n fun k => B[j, k] * t

/-! #### `ba`: the reprojection error of an observation, a small tensor per work item -/

@[inline] def projectiveToEuclidean (Xcam : Float64^⟦3⟧) : Float64^⟦2⟧ :=
  ⊞ (i : Fin 2) => Xcam[i.castSucc] / Xcam[(2 : Fin 3)]

@[inline] def radialDistort (rad proj : Float64^⟦2⟧) : Float64^⟦2⟧ :=
  let rsq := proj.dot proj
  let L := 1 + rad[(0 : Fin 2)] * rsq + rad[(1 : Fin 2)] * rsq * rsq
  L • proj

@[inline] def rodrigues (rot pt : Float64^⟦3⟧) : Float64^⟦3⟧ :=
  if 0 < rot.dot rot then
    let theta := ROps.sqrt (rot.dot rot)
    let costheta := ROps.cos theta
    let sintheta := ROps.sin theta
    let thetaInv := 1 / ROps.sqrt (rot.dot rot)
    let w : Float64^⟦3⟧ := thetaInv • rot
    let wxp := SmallTensor.cross₃ w pt
    let tmp := w.dot pt * (1 - costheta)
    costheta • pt + sintheta • wxp + tmp • w
  else
    let rxp := SmallTensor.cross₃ rot pt
    pt + rxp

@[inline] def project (cam : Float64^⟦11⟧) (X : Float64^⟦3⟧) : Float64^⟦2⟧ :=
  let camC : Float64^⟦3⟧ := ⊞ (i : Fin 3) => cam[(⟨3 + i.val, by omega⟩ : Fin 11)]
  let Xo := X - camC
  let rot : Float64^⟦3⟧ := ⊞ (i : Fin 3) => cam[(⟨i.val, by omega⟩ : Fin 11)]
  let Xcam := rodrigues rot Xo
  let proj := projectiveToEuclidean Xcam
  let rad : Float64^⟦2⟧ := ⊞ (i : Fin 2) => cam[(⟨9 + i.val, by omega⟩ : Fin 11)]
  let distorted := radialDistort rad proj
  let center : Float64^⟦2⟧ := ⊞ (i : Fin 2) => cam[(⟨7 + i.val, by omega⟩ : Fin 11)]
  cam[(6 : Fin 11)] • distorted + center

@[inline] def reprojObs (cams : Float64^[n + 1, 11]) (X : Float64^[m + 1, 3]) (w : Float64^[p])
    (feats : Float64^[p, 2]) (i : Fin p) : Float64^⟦2⟧ :=
  let ci : Fin (n + 1) := ⟨i.val % (n + 1), Nat.mod_lt _ (by omega)⟩
  let pi : Fin (m + 1) := ⟨i.val % (m + 1), Nat.mod_lt _ (by omega)⟩
  let cam : Float64^⟦11⟧ := ⊞ k => cams[ci, k]
  let x : Float64^⟦3⟧ := ⊞ k => X[pi, k]
  let feat : Float64^⟦2⟧ := ⊞ k => feats[i, k]
  w[i] • (project cam x - feat)

@[noinline] def reprojF (cams : Float64^[n + 1, 11]) (X : Float64^[m + 1, 3]) (w : Float64^[p])
    (feats : Float64^[p, 2]) : Tensor (Float64^⟦2⟧) (Fin p) :=
  Tensor.ofFn fun i => reprojObs cams X w feats i
@[noinline] def reprojK (cams : Float64^[n + 1, 11]) (X : Float64^[m + 1, 3]) (w : Float64^[p])
    (feats : Float64^[p, 2]) : Tensor (Float64^⟦2⟧) (Fin p) :=
  Tensor.ofFnK fun i => reprojObs cams X w feats i

@[noinline] def rowSum3F (X : Float64^[n, m, 3]) (w : Float64^[m]) : Tensor (Float64^⟦3⟧) (Fin n) :=
  Tensor.ofFn fun i => Fin.foldl m (fun (acc : Float64^⟦3⟧) j => acc + w[j] • (⊞ (k : Fin 3) => X[i, j, k])) 0
@[noinline] def rowSum3K (X : Float64^[n, m, 3]) (w : Float64^[m]) : Tensor (Float64^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i => Fin.foldl m (fun (acc : Float64^⟦3⟧) j => acc + w[j] • (⊞ (k : Fin 3) => X[i, j, k])) 0

@[noinline] def matVecF (A : Float64^[n, 3, 3]) (X : Float64^[n, 3]) : Tensor (Float64^⟦3⟧) (Fin n) :=
  Tensor.ofFn fun i => SmallTensor.matVecMul (⊞ (a : Fin 3) (b : Fin 3) => A[i, a, b]) (⊞ (k : Fin 3) => X[i, k])
@[noinline] def matVecK (A : Float64^[n, 3, 3]) (X : Float64^[n, 3]) : Tensor (Float64^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i => SmallTensor.matVecMul (⊞ (a : Fin 3) (b : Fin 3) => A[i, a, b]) (⊞ (k : Fin 3) => X[i, k])

@[noinline] def crossF (X Y : Tensor (Float64^⟦3⟧) (Fin n)) : Tensor (Float64^⟦3⟧) (Fin n) :=
  Tensor.ofFn fun i => SmallTensor.cross₃ X[i] Y[i]
@[noinline] def crossK (X Y : Tensor (Float64^⟦3⟧) (Fin n)) : Tensor (Float64^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i => SmallTensor.cross₃ X[i] Y[i]

/-! #### Short rows and wide elements

`stage3`: a stencil on `Fin m × Fin 3` (Euler's `R^[n, 3]`), a launch on two axes whose inner axis has 3 entries: the
cost of the loops of a range of a launch. `diff14`: elements `R^⟦14⟧` that read the inputs, the cost of the order of their
stores. -/

@[noinline] def stage3F (A : Float64^[m, 3]) : Float64^[m, 3] :=
  Tensor.ofFn fun ij => if h : ij.1.val = 0 then A[ij.1, ij.2] else
    A[ij.1, ij.2] - 0.5 * A[(⟨ij.1.val - 1, by omega⟩ : Fin m), ij.2]
@[noinline] def stage3K (A : Float64^[m, 3]) : Float64^[m, 3] :=
  Tensor.ofFnK fun ij => if h : ij.1.val = 0 then A[ij.1, ij.2] else
    A[ij.1, ij.2] - 0.5 * A[(⟨ij.1.val - 1, by omega⟩ : Fin m), ij.2]

@[noinline] def diff14F (U : Float64^[n, 14]) : Tensor (Float64^⟦14⟧) (Fin n) :=
  Tensor.ofFn fun i => ⊞ (c : Fin 14) => if h : i.val = 0 then U[i, c] else
    U[i, c] - 0.5 * U[(⟨i.val - 1, by omega⟩ : Fin n), c]
@[noinline] def diff14K (U : Float64^[n, 14]) : Tensor (Float64^⟦14⟧) (Fin n) :=
  Tensor.ofFnK fun i => ⊞ (c : Fin 14) => if h : i.val = 0 then U[i, c] else
    U[i, c] - 0.5 * U[(⟨i.val - 1, by omega⟩ : Fin n), c]

/-! #### Gathers through lookup maps (`ba`'s `obs.cam`, `obs.pt`) -/

@[inline] def reprojObsL (cams : Float64^[n, 11]) (X : Float64^[m, 3]) (w : Float64^[p])
    (feats : Float64^[p, 2]) (cam : LookupMap p n) (pt : LookupMap p m) (i : Fin p) : Float64^⟦2⟧ :=
  let c : Float64^⟦11⟧ := ⊞ k => cams[cam.get i, k]
  let x : Float64^⟦3⟧ := ⊞ k => X[pt.get i, k]
  let feat : Float64^⟦2⟧ := ⊞ k => feats[i, k]
  w[i] • (project c x - feat)

@[noinline] def reprojLF (cams : Float64^[n, 11]) (X : Float64^[m, 3]) (w : Float64^[p])
    (feats : Float64^[p, 2]) (cam : LookupMap p n) (pt : LookupMap p m) : Tensor (Float64^⟦2⟧) (Fin p) :=
  Tensor.ofFn fun i => reprojObsL cams X w feats cam pt i
@[noinline] def reprojLK (cams : Float64^[n, 11]) (X : Float64^[m, 3]) (w : Float64^[p])
    (feats : Float64^[p, 2]) (cam : LookupMap p n) (pt : LookupMap p m) : Tensor (Float64^⟦2⟧) (Fin p) :=
  Tensor.ofFnK fun i => reprojObsL cams X w feats cam pt i

@[noinline] def gatherF (X : Float64^[m, 3]) (obs : LookupMap p m) : Float64^[p, 3] :=
  Tensor.ofFn fun ij => X[obs.get ij.1, ij.2]
@[noinline] def gatherN (X : Float64^[m, 3]) (obs : LookupMap p m) : Float64^[p, 3] :=
  Tensor.ofFnK fun ij => X[obs.get ij.1, ij.2]

/-! ### Harness -/

@[noinline] def call {α : Type} (p : Unit → α) : IO α := pure (p ())

def median (xs : Array Nat) : Nat :=
  let s := xs.qsort (· < ·)
  if s.isEmpty then 0 else s[s.size / 2]!

/-- One warm-up and `reps` timed runs: the median in ns and the result. -/
def timeIt {α : Type} (reps : Nat) (p : Unit → α) : IO (Nat × α) := do
  let mut r ← call p
  let mut times : Array Nat := #[]
  for _ in [0:reps] do
    let t0 ← IO.monoNanosNow
    r ← call p
    let t1 ← IO.monoNanosNow
    times := times.push (t1 - t0)
  return (median times, r)

/-- The two tensors agree bit for bit. -/
def sameBits {I : Type} {nI : Nat} [IndexType I nI] (x y : Float64^[I]) : Bool :=
  (List.finRange nI).all fun k =>
    (x[IndexType.fromFin (I := I) k]).toBits == (y[IndexType.fromFin (I := I) k]).toBits

/-- Two tensors of small vectors agree bit for bit. -/
def sameBits2 {p : Nat} (x y : Tensor (Float64^⟦2⟧) (Fin p)) : Bool :=
  (List.finRange p).all fun k => (List.finRange 2).all fun c =>
    (x[k][c]).toBits == (y[k][c]).toBits


def fixed2 (x : Float) : String :=
  let c := (x * 100 + 0.5).floor.toUInt64.toNat
  s!"{c / 100}.{(c % 100) / 10}{c % 10}"

/-- A value that varies with the position, with both signs. -/
def val (k : Nat) : Float64 := (((k * 7919) % 1000).toFloat - 500) / 37

def vec (n : Nat) (s : Nat) : Float64^[n] := Tensor.ofFn fun i => val (i.val + s)
def mat (m n : Nat) (s : Nat) : Float64^[m, n] := Tensor.ofFn fun ij => val (ij.1.val * n + ij.2.val + s)

/-- One line of the table. -/
def row {I : Type} {nI : Nat} [IndexType I nI] (name : String) (size : String) (reps : Nat)
    (f k : Unit → Float64^[I]) : IO Bool := do
  let (tf, xf) ← timeIt reps f
  let (tk, xk) ← timeIt reps k
  let ok := sameBits xf xk
  let n := max nI 1
  IO.println s!"| {name} | {size} | {fixed2 (tf.toFloat / n.toFloat)} | {fixed2 (tk.toFloat / n.toFloat)} | \
    {fixed2 (tf.toFloat / (max tk 1).toFloat)}× | {if ok then "yes" else "NO"} |"
  return ok

def sameBits3 {p : Nat} (x y : Tensor (Float64^⟦3⟧) (Fin p)) : Bool :=
  (List.finRange p).all fun k => (List.finRange 3).all fun c =>
    (x[k][c]).toBits == (y[k][c]).toBits

/-- One line of the table for tensors of 3-vectors. -/
def row3 {p : Nat} (name size : String) (reps : Nat) (f k : Unit → Tensor (Float64^⟦3⟧) (Fin p)) : IO Bool := do
  let (tf, xf) ← timeIt reps f
  let (tk, xk) ← timeIt reps k
  let ok := sameBits3 xf xk
  let n := max p 1
  IO.println s!"| {name} | {size} | {fixed2 (tf.toFloat / n.toFloat)} | {fixed2 (tk.toFloat / n.toFloat)} | \
    {fixed2 (tf.toFloat / (max tk 1).toFloat)}× | {if ok then "yes" else "NO"} |"
  return ok

def sameBits14 {p : Nat} (x y : Tensor (Float64^⟦14⟧) (Fin p)) : Bool :=
  (List.finRange p).all fun k => (List.finRange 14).all fun c =>
    (x[k][c]).toBits == (y[k][c]).toBits

/-- One line of the table for tensors of 14-vectors. -/
def row14 {p : Nat} (name size : String) (reps : Nat) (f k : Unit → Tensor (Float64^⟦14⟧) (Fin p)) : IO Bool := do
  let (tf, xf) ← timeIt reps f
  let (tk, xk) ← timeIt reps k
  let ok := sameBits14 xf xk
  let n := max p 1
  IO.println s!"| {name} | {size} | {fixed2 (tf.toFloat / n.toFloat)} | {fixed2 (tk.toFloat / n.toFloat)} | \
    {fixed2 (tf.toFloat / (max tk 1).toFloat)}× | {if ok then "yes" else "NO"} |"
  return ok

/-- The host C of the kernels of the cases (`--text`), to compare the C of two versions where timings are noisy. -/
def texts : List (Lean.Name × Kernel) :=
  kernels_of% scale2K ++ kernels_of% minorK ++ kernels_of% odeK ++ kernels_of% cellK ++ kernels_of% transposeK ++
    kernels_of% sqDistsK ++ kernels_of% qTimesXK ++ kernels_of% nestedK ++ kernels_of% reprojK ++
    kernels_of% rowSum3K ++ kernels_of% matVecK ++ kernels_of% crossK ++ kernels_of% stage3K ++
    kernels_of% diff14K ++ kernels_of% reprojLK ++ kernels_of% gatherN

def main (args : List String) : IO UInt32 := do
  if args == ["--text"] then
    for (n, k) in texts do
      IO.println s!"// {n}\n{k.toHostCRange .f64 .i64}"
    return 0
  let reps := match args with
    | ["--reps", r] => r.toNat!
    | _ => 21
  IO.println "| case | size | `ofFn` ns/elem | `ofFnK` ns/elem | speed-up | same bits |"
  IO.println "|---|---|---:|---:|---:|---|"
  let mut ok := true
  for (m, n) in [(0, 0), (1, 1), (3, 5), (64, 64), (1000, 1000)] do
    let A := mat m n 1
    ok := ok && (← row "scale2" s!"{m}×{n}" reps (fun _ => scale2F A) (fun _ => scale2K A))
    ok := ok && (← row "transpose" s!"{m}×{n}" reps (fun _ => transposeF A) (fun _ => transposeK A))
  for m in [0, 3, 10, 100, 1000] do
    let A := mat (m + 2) (m + 2) 3
    let j : Fin (m + 2) := ⟨(m + 2) / 2, by omega⟩
    ok := ok && (← row "minor" s!"{m + 1}×{m + 1}" reps (fun _ => minorF A j) (fun _ => minorK A j))
  for n in [1, 2, 10, 1000, 1000000] do
    let x := vec n 1
    let y := vec n 2
    ok := ok && (← row "ode" s!"{n}" reps (fun _ => odeF x y) (fun _ => odeK x y))
  for b in [1, 4, 100, 10000, 1000000] do
    let input := vec b 1
    let hidden := vec b 2
    let cell := vec b 3
    let W : Float64^[2, 2, 4, b] := Tensor.ofFn fun ijkl =>
      val (ijkl.1.val * 1000 + ijkl.2.1.val * 100 + ijkl.2.2.1.val * 10 + ijkl.2.2.2.val) / 300
    let i : Fin 2 := 1
    ok := ok && (← row "cell" s!"{b}" reps (fun _ => cellF input hidden cell W i)
      (fun _ => cellK input hidden cell W i))
  for (n, k, d) in [(1, 1, 1), (10, 5, 3), (1000, 50, 10), (10000, 100, 64)] do
    let P := mat n d 4
    let C := mat k d 5
    ok := ok && (← row "kmeans dists" s!"{n}×{k}, d = {d}" reps (fun _ => sqDistsF P C) (fun _ => sqDistsK P C))
  for d in [2, 10, 64, 1000] do
    let q := vec d 6
    let l : Float64^[triSize d] := vec _ 7
    let x := vec d 8
    ok := ok && (← row "gmm qTimesX" s!"d = {d}" reps (fun _ => qTimesXF q l x) (fun _ => qTimesXK q l x))
  for (p, m, n) in [(1, 1, 1), (10, 10, 10), (100, 100, 100)] do
    let A := mat p m 9
    let B := mat m n 10
    ok := ok && (← row "nested folds" s!"{p}, {m}×{n}" reps (fun _ => nestedF A B) (fun _ => nestedK A B))
  for p in [1, 10, 1000, 100000] do
    let cams : Float64^[5, 11] := Tensor.ofFn fun ij => val (ij.1.val * 11 + ij.2.val + 11) / 400
    let X : Float64^[7, 3] := Tensor.ofFn fun ij => val (ij.1.val * 3 + ij.2.val + 12) / 30 + (if ij.2.val = 2 then 40 else 0)
    let w := vec p 13
    let feats := mat p 2 14
    let (tf, xf) ← timeIt reps (fun _ => reprojF cams X w feats)
    let (tk, xk) ← timeIt reps (fun _ => reprojK cams X w feats)
    let same := sameBits2 xf xk
    ok := ok && same
    IO.println s!"| ba reprojection | {p} | {fixed2 (tf.toFloat / p.toFloat)} | {fixed2 (tk.toFloat / p.toFloat)} | \
      {fixed2 (tf.toFloat / (max tk 1).toFloat)}× | {if same then "yes" else "NO"} |"
  for (n, m) in [(1, 4), (100, 4), (10000, 4), (10000, 32)] do
    let X : Float64^[n, m, 3] := Tensor.ofFn fun ijk => val (ijk.1.val * 97 + ijk.2.1.val * 3 + ijk.2.2.val)
    let w := vec m 15
    ok := ok && (← row3 "rowSum3 (small accumulator)" s!"{n}, m = {m}" reps (fun _ => rowSum3F X w)
      (fun _ => rowSum3K X w))
  for n in [1, 100, 100000] do
    let A : Float64^[n, 3, 3] := Tensor.ofFn fun ijk => val (ijk.1.val * 9 + ijk.2.1.val * 3 + ijk.2.2.val + 5)
    let X := mat n 3 16
    ok := ok && (← row3 "matVecMul 3×3" s!"{n}" reps (fun _ => matVecF A X) (fun _ => matVecK A X))
  for n in [1, 100, 100000] do
    let X : Tensor (Float64^⟦3⟧) (Fin n) := Tensor.ofFn fun i => ⊞ (k : Fin 3) => val (i.val * 3 + k.val + 17)
    let Y : Tensor (Float64^⟦3⟧) (Fin n) := Tensor.ofFn fun i => ⊞ (k : Fin 3) => val (i.val * 3 + k.val + 18)
    ok := ok && (← row3 "cross₃ of tensors of R^⟦3⟧" s!"{n}" reps (fun _ => crossF X Y) (fun _ => crossK X Y))
  for p in [1, 10, 1000, 100000] do
    let cams : Float64^[5, 11] := Tensor.ofFn fun ij => val (ij.1.val * 11 + ij.2.val + 11) / 400
    let X : Float64^[7, 3] := Tensor.ofFn fun ij => val (ij.1.val * 3 + ij.2.val + 12) / 30 + (if ij.2.val = 2 then 40 else 0)
    let w := vec p 13
    let feats := mat p 2 14
    let cam : LookupMap p 5 := LookupMap.ofFn fun i => ⟨(i.val * 7919) % 5, Nat.mod_lt _ (by omega)⟩
    let pt : LookupMap p 7 := LookupMap.ofFn fun i => ⟨(i.val * 104729) % 7, Nat.mod_lt _ (by omega)⟩
    let (tf, xf) ← timeIt reps (fun _ => reprojLF cams X w feats cam pt)
    let (tk, xk) ← timeIt reps (fun _ => reprojLK cams X w feats cam pt)
    let same := sameBits2 xf xk
    ok := ok && same
    IO.println s!"| ba reprojection, LookupMap gathers | {p} | {fixed2 (tf.toFloat / p.toFloat)} | \
      {fixed2 (tk.toFloat / p.toFloat)} | {fixed2 (tf.toFloat / (max tk 1).toFloat)}× | {if same then "yes" else "NO"} |"
  for p in [1, 1000, 1000000] do
    let X := mat 1000 3 19
    let obs : LookupMap p 1000 := LookupMap.ofFn fun i => ⟨(i.val * 7919) % 1000, Nat.mod_lt _ (by omega)⟩
    ok := ok && (← row "gather X[obs.get i, j]" s!"{p}×3" reps (fun _ => gatherF X obs) (fun _ => gatherN X obs))
  for m in [1, 1000, 100000, 1000000] do
    let A := mat m 3 20
    ok := ok && (← row "stage3 (inner axis of 3)" s!"{m}×3" reps (fun _ => stage3F A) (fun _ => stage3K A))
  for n in [1, 1000, 100000] do
    let U := mat n 14 21
    ok := ok && (← row14 "diff14 (elements R^⟦14⟧)" s!"{n}" reps (fun _ => diff14F U) (fun _ => diff14K U))
  IO.println (if ok then "all results agree bit for bit" else "SOME RESULTS DIFFER")
  return if ok then 0 else 1
