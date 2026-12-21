/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import NumLean.Meta.CodegenCheck
public meta import NumLean
public meta import NumLean.Meta.CodegenCheck

@[expose] public section

open NumLean.SmallTensor.Lemmas

namespace NumLean.Tests.SmallTensorConvert

open NumLean NumLean.Tensor NumLean.FinHTuple NumLean.SmallTensor NumLean.CodegenCheck

/-! Conversions between `R^[…]` and `SmallTensor R s` (`NumLean/SmallTensor/Convert.lean`): the
element-wise `toTensor`/`Tensor.toSmallTensor` round trips, and the zero-copy `Tensor.toSmallTensors`/`Tensor.toTensors`, which
share the storage (checked by the address of `.data`) and read the same elements. -/

/-! ### Generic statements -/

section Generic

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs] {r : Rank} {s : Shape r}
  {Ks : Type} [ArrayType Ks R] [HasDefaultFlatRepr R Ks]
  {J : Type} {nJ : Nat} [IndexType J nJ] [TensorIndexType J nJ r s]

example (x : SmallTensor R s) : Tensor.toSmallTensor (SmallTensor.toTensor (J := J) x) = x := by simp

example (t : Tensor R J) : SmallTensor.toTensor (Tensor.toSmallTensor t : SmallTensor R s) = t := by simp

example (x : SmallTensor R s) (j : J) :
    (SmallTensor.toTensor (J := J) x)[j] = x[TensorIndexType.toFinHTuple j] := by simp

example (t : Tensor R J) (i : FinHTuple s) :
    (Tensor.toSmallTensor t : SmallTensor R s)[i] = t[TensorIndexType.fromFinHTuple (I := J) i] := by simp

example {I : Type} {nI : Nat} [IndexType I nI] (t : Tensor (Tensor R J) I) :
    (Tensor.toSmallTensors t : Tensor (SmallTensor R s) I).data = t.data := rfl

example {I : Type} {nI : Nat} [IndexType I nI] (t : Tensor (Tensor R J) I) :
    Tensor.toTensors (Tensor.toSmallTensors t : Tensor (SmallTensor R s) I) = t := Tensor.Lemmas.toTensors_toSmallTensors t

example {I : Type} {nI : Nat} [IndexType I nI] (t : Tensor (SmallTensor R s) I) :
    Tensor.toSmallTensors (Tensor.toTensors (J := J) t) = t := Tensor.Lemmas.toSmallTensors_toTensors t

-- the element law, for every scalar (floats included), with `RowMajor` found by instance search
example [TensorIndexType.RowMajor J nJ r s] {I : Type} {nI : Nat} [IndexType I nI]
    (t : Tensor (Tensor R J) I) (i : I) : (Tensor.toSmallTensors t : Tensor (SmallTensor R s) I)[i] = Tensor.toSmallTensor t[i] :=
  Tensor.Lemmas.getElem_toSmallTensors t i

example [TensorIndexType.RowMajor J nJ r s] {I : Type} {nI : Nat} [IndexType I nI]
    (t : Tensor (SmallTensor R s) I) (i : I) :
    (Tensor.toTensors t : Tensor (Tensor R J) I)[i] = toTensor t[i] :=
  Tensor.Lemmas.getElem_toTensors t i

end Generic

/-! ### The element law at a symbolic shape, `J = FinHTuple s` -/

section Symbolic

variable {R : Type} {Rs : {r : Rank} → Shape r → Type} [SmallTensorOps R Rs] {r : Rank} {s : Shape r}
  {Ks : Type} [ArrayType Ks R] [HasDefaultFlatRepr R Ks] {I : Type} {nI : Nat} [IndexType I nI]

example : TensorIndexType.RowMajor (FinHTuple s) s.numel r s := inferInstance

example (t : Tensor (Tensor R (FinHTuple s)) I) (i : I) :
    (Tensor.toSmallTensors t : Tensor (SmallTensor R s) I)[i] = Tensor.toSmallTensor t[i] :=
  Tensor.Lemmas.getElem_toSmallTensors t i

example (t : Tensor (SmallTensor R s) I) (i : I) :
    (Tensor.toTensors t : Tensor (Tensor R (FinHTuple s)) I)[i] = toTensor t[i] :=
  Tensor.Lemmas.getElem_toTensors t i

end Symbolic

/-! ### The instances: `Unit`, `Fin n`, `FinHTuple`, products -/

example : TensorIndexType.RowMajor Unit 1 .unit h() := inferInstance
example (n : Nat) : TensorIndexType.RowMajor (Fin n) n .leaf h(n) := inferInstance
example (m n : Nat) : TensorIndexType.RowMajor (Fin m × Fin n) (m * n) _ h(m, n) := inferInstance
example (m n k : Nat) :
    TensorIndexType.RowMajor ((Fin m × Fin n) × Fin k) (m * n * k) _ (HTuple.prod h(m, n) h(k)) :=
  inferInstance

/-! ### At `Float`, `ℝ`: the element law applied -/

example (t : (Float^[3, 3])^[2]) (i : Fin 2) :
    (Tensor.toSmallTensors t : Tensor (Float^⟦3, 3⟧) (Fin 2))[i] = Tensor.toSmallTensor t[i] :=
  Tensor.Lemmas.getElem_toSmallTensors t i

example (t : Tensor (Float^⟦3, 3⟧) (Fin 2)) (i : Fin 2) :
    (Tensor.toTensors t : (Float^[3, 3])^[2])[i] = SmallTensor.toTensor t[i] :=
  Tensor.Lemmas.getElem_toTensors t i

example (t : (ℝ^[3])^[4]) (i : Fin 4) :
    (Tensor.toSmallTensors t : Tensor (ℝ^⟦3⟧) (Fin 4))[i] = Tensor.toSmallTensor t[i] :=
  Tensor.Lemmas.getElem_toSmallTensors t i

example (t : Tensor (ℝ^⟦3⟧) (Fin 4)) (i : Fin 4) :
    (Tensor.toTensors t : (ℝ^[3])^[4])[i] = SmallTensor.toTensor t[i] :=
  Tensor.Lemmas.getElem_toTensors t i

-- the elements, read through the law (the point of it: no `Fin 3` index is needed)
example (t : (ℝ^[3])^[4]) (i j : Fin 4) (k : Fin 3) (h : i = j) :
    (Tensor.toSmallTensors t : Tensor (ℝ^⟦3⟧) (Fin 4))[i][k] = t[j][k] := by
  subst h
  rw [Tensor.Lemmas.getElem_toSmallTensors]
  simp [FinHTuple.ix1]
  rfl

/-! ### At `ℝ`: the round trips are used at `ℝ^[3]` -/

example (x : ℝ^⟦3⟧) : Tensor.toSmallTensor (SmallTensor.toTensor x : ℝ^[3]) = x := by simp

example (t : ℝ^[3]) : (SmallTensor.toTensor (Tensor.toSmallTensor t : ℝ^⟦3⟧) : ℝ^[3]) = t := by
  simp

example (x : ℝ^⟦3, 3⟧) :
    Tensor.toSmallTensor (SmallTensor.toTensor x : ℝ^[3, 3]) = x := by simp

example (t : ℝ^[3]) (i : Fin 3) :
    (Tensor.toSmallTensor t : ℝ^⟦3⟧)[i] = t[i] := by simp [FinHTuple.ix1]; rfl

/-! ### `J = FinHTuple s` -/

example : TensorIndexType (FinHTuple h(3, 3)) 9 _ h(3, 3) := inferInstance

example (x : Float^⟦3, 3⟧) :
    Tensor.toSmallTensor (SmallTensor.toTensor x : Tensor Float (FinHTuple h(3, 3))) = x :=
  SmallTensor.Lemmas.toSmallTensor_toTensor x

/-! ### Addresses -/

/-- Fails unless `a` and `b` are the same object exactly when `expected`. -/
unsafe def checkSame {α : Type} (msg : String) (expected : Bool) (a b : α) : IO Unit :=
  unless (ptrAddrUnsafe a == ptrAddrUnsafe b) == expected do throw (IO.userError msg)

/-! ### Tests of one shape

`J` is the index type of the shape `s`; `ofNat : Nat → R` converts a small number exactly. Element
`i` of a vector of tensors `t4 : (R^[s])^[4]` has component `j` equal to `100 i + (flat position of
j)`. Not hygienic: the generated names are used by the guards. -/

set_option hygiene false in
macro "convert_tests " name:ident R:term ", " ofNat:term ", " s:term ", " J:term ", " k:term :
    command => `(
namespace $name

abbrev X := SmallTensor $R $s
abbrev T := Tensor $R $J

/-- The tensor whose component at the flat position `q` is `100 j + q`. -/
def mkT (j : Nat) : T := Tensor.ofFn fun a => $ofNat (100 * j + (toFin a).val)

/-- The small tensor whose row-major component `q` is `100 j + q`. -/
def mkX (j : Nat) : X := SmallTensor.ofFn fun i => $ofNat (100 * j + i.val.rowMajorIndex $s)

def t4 : Tensor T (Fin 4) := Tensor.ofFn fun i => mkT i.val
def x4 : Tensor X (Fin 4) := Tensor.ofFn fun i => mkX i.val

def t4x : Tensor X (Fin 4) := Tensor.toSmallTensors t4
def x4t : Tensor T (Fin 4) := Tensor.toTensors (J := $J) x4

-- the same storage, in both directions
#eval checkSame "Tensor.toSmallTensors does not share the storage" true t4.data t4x.data
#eval checkSame "Tensor.toTensors does not share the storage" true x4.data x4t.data

-- negative control: a rebuilt tensor has another buffer
def copy4 : Tensor T (Fin 4) := Tensor.ofFn fun i => t4[i]
#eval checkSame "a copy has the same address" false t4.data copy4.data
#eval checkSame "a copy has the address of the conversion" false copy4.data t4x.data

-- the elements agree: `(Tensor.toSmallTensors t)[i][j] = t[i][j]`, for every `j`
#guard (List.finRange 4).all fun i => (List.finRange $k).all fun q =>
  let j : $J := fromFin q
  t4x[i].get (TensorIndexType.toFinHTuple j) == t4[i][j]
#guard (List.finRange 4).all fun i => (List.finRange $k).all fun q =>
  let j : $J := fromFin q
  x4t[i][j] == x4[i].get (TensorIndexType.toFinHTuple j)

-- the elements are the expected ones
#guard (List.finRange 4).all fun i => (List.finRange $k).all fun q =>
  t4x[i].get (unflatten q) == $ofNat (100 * i.val + q.val)

-- element-wise round trips
#guard (List.finRange 4).all fun i => (List.finRange $k).all fun q =>
  (Tensor.toSmallTensor (SmallTensor.toTensor (J := $J) x4[i]) : X).get (unflatten q) ==
    x4[i].get (unflatten q)
#guard (List.finRange 4).all fun i => (List.finRange $k).all fun q =>
  let j : $J := fromFin q
  (SmallTensor.toTensor (Tensor.toSmallTensor t4[i] : X) : T)[j] == t4[i][j]
#guard (List.finRange $k).all fun q =>
  (SmallTensor.toTensor (mkX 3) : T)[(fromFin q : $J)] == (mkT 3)[(fromFin q : $J)]

end $name)

convert_tests f64s3 Float, Nat.toFloat, h(3), Fin 3, 3
convert_tests f64s33 Float, Nat.toFloat, h(3, 3), Fin 3 × Fin 3, 9
convert_tests f64s55 Float, Nat.toFloat, h(5, 5), Fin 5 × Fin 5, 25
convert_tests f32s3 Float32, (fun n => n.toUInt64.toFloat32), h(3), Fin 3, 3
convert_tests f64s2 Float, Nat.toFloat, h(2), Fin 2, 2

/-! ### The conversion is the identity on the storage -/

@[noinline] def ofTensorsV3 (t : Tensor (Tensor Float (Fin 3)) (Fin 4)) :
    Tensor (Float^⟦3⟧) (Fin 4) := Tensor.toSmallTensors t

@[noinline] def toTensorsM33 (t : Tensor (Float^⟦3, 3⟧) (Fin 2)) :
    Tensor (Tensor Float (Fin 3 × Fin 3)) (Fin 2) := Tensor.toTensors t

run_meta do
  for d in [``ofTensorsV3, ``toTensorsM33] do
    assertIRLacks d ["ctor_", "alloc", "Buffer.", "ByteArray.", "app ", "pap ", "_lam_"]
      (family := true) (boxed := false)

/-! ### Dot notation: the conversions that take a tensor are in `Tensor` -/

example (t : Float64^[3, 3]) : (t.toSmallTensor : Float64^⟦3, 3⟧) = Tensor.toSmallTensor t := rfl

example (ts : (Float64^[3])^[4]) :
    (ts.toSmallTensors : Tensor (Float64^⟦3⟧) (Fin 4)).data = ts.data := rfl

example (ts : Tensor (Float64^⟦3⟧) (Fin 4)) : (ts.toTensors : (Float64^[3])^[4]).data = ts.data := rfl

/-! ### The rows of a matrix: `Tensor.row`, `Tensor.sumRows`

Lanyon's Euler grid `R^[n, 3]` read by rows (its `l1Error`, `total`): the component `k` of a row is the entry `(i, k)`,
and at `ℝ` the sum of the rows is the `Finset` sum of the rows. -/

example (u : ℝ^[5, 3]) : u.sumRows = ∑ i : Fin 5, u.row i := Tensor.Lemmas.sumRows_eq u

example (u : ℝ^[5, 3]) (i : Fin 5) : (u.row i)[2] = u[(i, (2 : Fin 3))] := by simp

-- at `Float64`: the rows of `u[i, k] = 10 i + k` and their sum, `(0 + 10 + 20 + 30, 4 + 1, 4 + 2) = (60, 64, 68)`
/-- The grid `u[i, k] = 10 i + k`, 4 rows of 3. -/
def grid : Float64^[4, 3] := Tensor.ofFn fun ik => .ofNat (10 * ik.1.val + ik.2.val)

#guard ((grid.row 2)[0], (grid.row 2)[1], (grid.row 2)[2]) == (20, 21, 22)
#guard (grid.sumRows[0], grid.sumRows[1], grid.sumRows[2]) == (60, 64, 68)

end NumLean.Tests.SmallTensorConvert
