/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Mathlib.Tactic.Linarith

/-!
# `compile_ofFn`: kernels from the bodies of `Tensor.ofFn`

Bodies of the GradBench benchmarks of NumLeanAD translated to kernels, in every model (the definitions elaborate
only if the translation and its proof succeed), at `Float64` with compiled code, and the error on an unsupported
term. The compiled launches are checked against `Tensor.ofFn` bit for bit, and timed, by
`Benchmarks/OfFnKBench.lean`.
-/

open NumLean NumLean.KernelLang NumLean.Tensor

section Generic

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

def axpy {n : Nat} (a : R) (x y : R^[n]) : R^[n] := Tensor.ofFnK fun i => a * x[i] + y[i]

/-- `det`'s minor: a pair index, `succ`/`castSucc`, an `if` on the index. -/
def minor {m : Nat} (A : R^[m + 2, m + 2]) (j : Fin (m + 2)) : R^[m + 1, m + 1] :=
  Tensor.ofFnK fun rc => A[rc.1.succ, if rc.2.val < j.val then rc.2.castSucc else rc.2.succ]

/-- `ode`: a `dite` with a proof in the index. -/
def odeRhs {n : Nat} (x y : R^[n]) : R^[n] :=
  Tensor.ofFnK fun i => if h : i.val = 0 then x[i] else x[i] * y[(⟨i.val - 1, by omega⟩ : Fin n)]

def sigmoid (x : R) : R := 1 / (1 + ROps.exp (-x))

/-- `lstm`'s cell: `let`s, a function to unfold, four-axis reads. -/
def cell {l b : Nat} (input hidden cell : R^[b]) (W : R^[l, 2, 4, b]) (i : Fin l) : R^[b] :=
  Tensor.ofFnK fun j =>
    let f := sigmoid (input[j] * W[i, 0, 0, j] + W[i, 1, 0, j])
    let g := sigmoid (hidden[j] * W[i, 0, 1, j] + W[i, 1, 1, j])
    cell[j] * f + g * hidden[j]

/-- `lstm`'s cell as in GradBench: three gates, `tanh`. -/
def cellT {l b : Nat} (input hidden cell : R^[b]) (W : R^[l, 2, 4, b]) (i : Fin l) : R^[b] :=
  Tensor.ofFnK fun j =>
    let f := sigmoid (input[j] * W[i, 0, 0, j] + W[i, 1, 0, j])
    let g := sigmoid (hidden[j] * W[i, 0, 1, j] + W[i, 1, 1, j])
    let u := ROps.tanh (hidden[j] * W[i, 0, 2, j] + W[i, 1, 2, j])
    cell[j] * f + g * u

/-- A transpose. -/
def transpose' {m n : Nat} (A : R^[m, n]) : R^[n, m] := Tensor.ofFnK fun ij => A[ij.2, ij.1]

theorem minor_eq {m : Nat} (A : R^[m + 2, m + 2]) (j : Fin (m + 2)) :
    minor A j = Tensor.ofFn fun rc => A[rc.1.succ, if rc.2.val < j.val then rc.2.castSucc else rc.2.succ] :=
  Lemmas.ofFnK_eq _ _

/-- A sum as a left fold, as GradBench's `sum`. -/
@[inline] def sum (n : Nat) (f : Fin n → R) : R := Fin.foldl n (fun s i => s + f i) 0

/-- `kmeans`: the squared distances of the points to the centroids, a fold in the body. -/
def sqDists {n k d : Nat} (P : R^[n, d]) (C : R^[k, d]) : R^[n, k] :=
  Tensor.ofFnK fun ij => sum d fun l =>
    let r := P[ij.1, l] - C[ij.2, l]
    r * r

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

/-- `gmm`'s `qTimesX`: a fold whose length is the index, the triangular index. -/
def qTimesX {d : Nat} (qrow : R^[d]) (lrow : R^[triSize d]) (xc : R^[d]) : R^[d] :=
  Tensor.ofFnK fun j =>
    qrow[j] * xc[j] +
      sum j.val fun i =>
        lrow[triIdx (⟨i.val, Nat.lt_trans i.isLt j.isLt⟩ : Fin d) j i.isLt] *
          xc[(⟨i.val, Nat.lt_trans i.isLt j.isLt⟩ : Fin d)]

/-- Nested folds, a `let` in the body of a loop. -/
def nested {m n p : Nat} (A : R^[p, m]) (B : R^[m, n]) : R^[p] :=
  Tensor.ofFnK fun i => sum m fun j =>
    let t := A[i, j]
    t * sum n fun k => B[j, k] * t

/-- A sum written another way, translated through a `@[kernel_rewrite]` equation. -/
def sumL (n : Nat) (f : Fin n → R) : R := (List.finRange n).foldl (fun s i => s + f i) 0

@[kernel_rewrite] theorem sumL_eq (n : Nat) (f : Fin n → R) : sumL n f = Fin.foldl n (fun s i => s + f i) 0 := by
  rw [sumL, Fin.foldl_eq_foldl_finRange]

def rowSums {m n : Nat} (A : R^[m, n]) : R^[m] := Tensor.ofFnK fun i => sumL n fun j => A[i, j]

/-! #### Small tensors (`ba`) -/

def projectiveToEuclidean (Xcam : R^⟦3⟧) : R^⟦2⟧ :=
  ⊞ (i : Fin 2) => Xcam[i.castSucc] / Xcam[(2 : Fin 3)]

def radialDistort (rad proj : R^⟦2⟧) : R^⟦2⟧ :=
  let rsq := proj.dot proj
  let L := 1 + rad[(0 : Fin 2)] * rsq + rad[(1 : Fin 2)] * rsq * rsq
  L • proj

/-- `ba`'s Rodrigues rotation: `cross₃`, an `if` on a small tensor, `let`s of small tensors. -/
def rodrigues (rot pt : R^⟦3⟧) : R^⟦3⟧ :=
  if 0 < rot.dot rot then
    let theta := ROps.sqrt (rot.dot rot)
    let costheta := ROps.cos theta
    let sintheta := ROps.sin theta
    let w : R^⟦3⟧ := (1 / theta) • rot
    let wxp := SmallTensor.cross₃ w pt
    let tmp := w.dot pt * (1 - costheta)
    costheta • pt + sintheta • wxp + tmp • w
  else
    pt + SmallTensor.cross₃ rot pt

/-- A scalar from small tensors. -/
def norms {n : Nat} (X : R^[n, 3]) : R^[n] :=
  Tensor.ofFnK fun i => let v : R^⟦3⟧ := ⊞ k => X[i, k]; v.dot v

/-- Small tensors as the elements: a kernel of `real[2]`. -/
def projAll {n : Nat} (X : R^[n, 3]) (rad : R^⟦2⟧) : Tensor (R^⟦2⟧) (Fin n) :=
  Tensor.ofFnK fun i => radialDistort rad (projectiveToEuclidean (⊞ k => X[i, k]))

def rodAll {n : Nat} (X R3 : R^[n, 3]) : Tensor (R^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i => rodrigues (⊞ k => R3[i, k]) (⊞ k => X[i, k])

/-- A matrix-vector product per work item (`unrolledSum` unfolded at the literal length). -/
def matVec {n : Nat} (A : R^[n, 3, 3]) (X : R^[n, 3]) : Tensor (R^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i =>
    SmallTensor.matVecMul (⊞ (a : Fin 3) (b : Fin 3) => A[i, a, b]) (⊞ (k : Fin 3) => X[i, k])

/-- A matrix product of a `let`-bound matrix with itself. -/
def matSq {n : Nat} (X : R^[n, 2, 2]) : Tensor (R^⟦2, 2⟧) (Fin n) :=
  Tensor.ofFnK fun i =>
    let M : R^⟦2, 2⟧ := ⊞ (a : Fin 2) (b : Fin 2) => X[i, a, b]
    SmallTensor.matMul M M

/-- A fold with a small accumulator: a local `real[3]` updated in a loop. -/
def rowSum3 {n m : Nat} (X : R^[n, m, 3]) (w : R^[m]) : Tensor (R^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i => Fin.foldl m (fun (acc : R^⟦3⟧) j => acc + w[j] • (⊞ (k : Fin 3) => X[i, j, k])) 0

/-- Reads of captured tensors of small tensors: loads of their flat storage. -/
def crossAll {n : Nat} (X Y : Tensor (R^⟦3⟧) (Fin n)) : Tensor (R^⟦3⟧) (Fin n) :=
  Tensor.ofFnK fun i => SmallTensor.cross₃ X[i] Y[i]

def gram {n m : Nat} (X : Tensor (R^⟦3⟧) (Fin n × Fin m)) : R^[n, m] :=
  Tensor.ofFnK fun ij => (X[ij]).dot X[(ij.1, ij.2)]

/-- A component of a small vector at an index computed by the kernel (a loop variable): `comp`. -/
def sqNorm4 {n : Nat} (X : R^[n, 4]) : R^[n] :=
  Tensor.ofFnK fun i => let v : R^⟦4⟧ := ⊞ k => X[i, k]; sum 4 fun j => v[j] * v[j]

/-- A `let` of a small tensor inside the body of a loop: a local `real[3]` of the loop. -/
def normsInLoop {n m : Nat} (X : R^[n, m, 3]) : R^[n] :=
  Tensor.ofFnK fun i => sum m fun j => let v : R^⟦3⟧ := ⊞ k => X[i, j, k]; v.dot v

theorem rodAll_eq {n : Nat} (X R3 : R^[n, 3]) :
    rodAll X R3 = Tensor.ofFn fun i : Fin n => rodrigues (⊞ k => R3[i, k]) (⊞ k => X[i, k]) :=
  Lemmas.ofFnK_eq _ _

end Generic

/-! ### At `Float64` -/

@[jit_precompile Float64]
def scale2 {m n : Nat} (A : Float64^[m, n]) : Float64^[m, n] := Tensor.ofFnK fun ij => A[ij.1, ij.2] * 2

/-- The constant that `compile_ofFn` declared: a kernel of one integer (the stride `n`) and one buffer of reals. -/
example : scale2.ofFnK_1.sig.params = [.int] ∧ scale2.ofFnK_1.sig.bufs = [.real] := ⟨rfl, rfl⟩

/-- A gather through a lookup map: an operand that is a buffer of integers. -/
def gatherL {m p : Nat} (X : Float64^[m, 3]) (obs : LookupMap p m) : Float64^[p, 3] :=
  Tensor.ofFnK fun ij => X[obs.get ij.1, ij.2]

/-- The same with small tensors as the elements: through `ElemKernel.runArrHost`. -/
def gatherArrL {m p : Nat} (X : Float64^[m, 3]) (obs : LookupMap p m) : Tensor (Float64^⟦3⟧) (Fin p) :=
  Tensor.ofFnK fun i => ⊞ (k : Fin 3) => X[obs.get i, k]

/-! ### Errors -/

/--
error: could not synthesize default value for parameter 'c' using tactics
---
error: compile_ofFn: unsupported scalar term
  g x[i]
The body of the function may use: `let`, `if`/`dite`, `+ - * /`, unary `-`, `x ^ n` (a literal `n : Nat`), `ROps.exp`/`log`/`sqrt`/`sin`/`cos`/`tanh`/`abs`/`min`/`max`, `RCOps.cexp`, numeric literals, reads `x[t]` of captured tensors of scalars, and on indices `Fin.val`, `Fin.succ`, `Fin.castSucc`, `Fin.mk`, pairs and their projections (of a branch of pairs too), natural numbers with `+ - * / %`, comparisons, `¬ ∧ ∨`, folds `Fin.foldl`, small tensors of literal shapes; closed subterms are computed by the caller. Other definitions are unfolded.
-/
#guard_msgs (error) in
example {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] {n : Nat} (g : R → R) (x : R^[n]) : R^[n] :=
  Tensor.ofFnK fun i => g x[i]
