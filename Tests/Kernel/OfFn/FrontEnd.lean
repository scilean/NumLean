/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# The front end of the kernel language: the downstream cases

Cases of Lanyon, SciLeanAMR and SciLeanManual, reduced, each a definition generic in the model that elaborates only if
`compile_ofFn` or `compile_map` translates it:

* **`Bool` conditions** (Lanyon K1): `!`, `&&`, `||` of `ROps.isNaN`, `decide`, SciLean's `req` (`!(decide (a < b) || decide
  (b < a))`), and a `Bool` of the caller (a launch parameter);
* **closed natural numbers as literals** (Lanyon K3): `4 * 3`, a constant, `if` on them decided when translating (`#guard`
  on the parameters of the kernels);
* **complex functions in maps** (SciLeanManual): `RCOps.cexp` (the other complex functions are refused with a message);
* **a kernel over a function argument** (Lanyon K1): a generic `rhs` over a conservation law takes its kernel as an
  auto-parameter, translated where the law is known;

`run` (the group `OfFnFrontEnd.run`) runs each at `Float64` and `Float32` against `Tensor.ofFn` of its body, bit for bit.
-/

@[expose] public section

open NumLean NumLean.KernelLang NumLean.Tensor

namespace NumLean.Tests.KernelLang.OfFnFrontEnd

variable {R Rs : Type} [RealModelOps R Rs]

/-! ### `Bool` conditions -/

def bNot {n : Nat} (u : R^[n]) : R^[n] := Tensor.ofFnK fun i => if !ROps.isNaN u[i] then u[i] else 0
def bAnd {n : Nat} (u : R^[n]) : R^[n] :=
  Tensor.ofFnK fun i => if !ROps.isNaN u[i] && decide (0 < u[i]) then u[i] else 0
def bOr {n : Nat} (u : R^[n]) : R^[n] := Tensor.ofFnK fun i => if ROps.isNaN u[i] || decide (u[i] < 0) then 0 else u[i]
/-- SciLean's `Impl.LinearAlgebra.req`. -/
def req (a b : R) : Bool := !(decide (a < b) || decide (b < a))
def bReq {n : Nat} (u v : R^[n]) : R^[n] := Tensor.ofFnK fun i => if req u[i] v[i] then 0 else u[i] - v[i]
def bParam {n : Nat} (wall : Bool) (u : R^[n]) : R^[n] := Tensor.ofFnK fun i => if wall then 0 else u[i]

/-! ### Closed natural numbers -/

def three : Nat := 3
def cMul {n : Nat} (u : R^[n]) : R^[n] := Tensor.ofFnK fun i => if i.val < 4 * 3 then u[i] else 0
def cConst {n : Nat} (u : R^[n]) : R^[n] := Tensor.ofFnK fun i => if i.val < three then u[i] else 0
/-- Lanyon's `packFaces`: components selected by a test on a closed number, decided when translating. -/
def cPack {n : Nat} (u : R^[n]) : (R^⟦4⟧)^[n] :=
  Tensor.ofFnK fun i => SmallTensor.ofFn1 fun k => if k.val < three then u[i] * u[i] else u[i]

-- one parameter less than before: the bound is a literal
#guard cMul.ofFnK_1.sig.params.length == 0
#guard cConst.ofFnK_1.sig.params.length == 0
#guard cPack.ofFnK_1.sig.params.length == 0
-- the `Bool` of the caller is the one parameter
#guard bParam.ofFnK_1.sig.params.length == 1

/-! ### Complex functions in maps -/

section Complex

variable {K Ks : Type} [ComplexModelOps R K Ks] [PairStorage R K Rs Ks] [ComplexPairMapArith R K] [ComplexPairExpArith R K]

def zExp {n : Nat} (z : K^[n]) : K^[n] := z.map RCOps.cexp
def zExpMul {n : Nat} (z w : K^[n]) : K^[n] := z.zipWith (fun a b => RCOps.cexp (a * b) + a) w

end Complex

/-! ### A kernel over a function argument -/

/-- A scalar conservation law (Lanyon's `ConservationLaw`, reduced). -/
structure Law (R : Type) where
  /-- The flux. -/
  flux : R → R

/-- The body of the right side: a difference of fluxes at the periodic left neighbour. -/
def rhsBody {n : Nat} [NeZero n] (law : Law R) (u : R^[n]) (i : Fin n) : R :=
  law.flux u[i] - law.flux u[(⟨(i.val + n - 1) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩ : Fin n)]

/-- **The right side for every law**: the kernel is an argument, translated where `law` is known. -/
def rhs {n : Nat} [NeZero n] (law : Law R) (u : R^[n])
    (c : ∀ u : R^[n], OfFnKernel R (rhsBody law u) := by compile_ofFn) : R^[n] :=
  Tensor.ofFnK _ (c u)

def burgers : Law R := ⟨fun v => v * v / 2⟩

def rhsBurgers {n : Nat} [NeZero n] (u : R^[n]) : R^[n] := rhs burgers u
def rhsLinear {n : Nat} [NeZero n] (a : R) (u : R^[n]) : R^[n] := rhs ⟨fun v => a * v⟩ u

/-- The kernel object of a site is a constant beside its kernel, and it is that of the kernel. -/
example : rhsBurgers.ofFnK_1.object = rhsBurgers.ofFnK_1.toKernel := rfl

/-! ### An update in place -/

/-- The neighbour `j + 1` on a periodic axis. -/
def nextP {n : Nat} [NeZero n] (j : Fin n) : Fin n := ⟨(j.val + 1) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩

/-- Yee's half step of `Bx` (Lanyon K2): `Bx ← Bx - a (Ez[i, j + 1] - Ez[i, j])`, in the storage of `bx`. -/
def yeeBx {nx ny : Nat} [NeZero ny] (a : R) (ez bx : R^[nx, ny]) : R^[nx, ny] :=
  bx.updateK fun ij v => v - a * (ez[(ij.1, nextP ij.2)] - ez[ij])

/-- An update that reads `u` at a neighbour too: correct, into a fresh tensor (the launch's operands hold `u` twice). -/
def smoothU {n : Nat} [NeZero n] (u : R^[n]) : R^[n] := u.updateK fun j v => v + u[nextP j]

/-- An entry of `yeeBx`, by `getElem_updateK`. -/
example {nx ny : Nat} [NeZero ny] (a : R) (ez bx : R^[nx, ny]) (i : Fin nx × Fin ny) :
    (yeeBx a ez bx)[i] = bx[i] - a * (ez[(i.1, nextP i.2)] - ez[i]) := by
  simp [yeeBx]

open Lean Elab Command in
/-- The value of the definition `n` holds an own buffer of a map (`some` of an `OfFnKernel.OwnBuf`), or `none` of one. -/
def ownBufOf (n : Name) (isSome : Bool) : CommandElabM Bool := do
  let some (.defnInfo d) := (← getEnv).find? n | throwError "no definition {n}"
  let hd := if isSome then ``Option.some else ``Option.none
  return (d.value.find? fun e => e.isAppOf hd && (e.getArg! 0).isAppOf ``KernelLang.OfFnKernel.OwnBuf).isSome

-- the kernel of `yeeBx` has its own buffer (the read `bx[ij]` is at the work item). That of `smoothU` has one too, but
-- its operands also hold the captured `u`, the same tensor at run time: the launch sees it held and stores into a fresh
-- one (`runInPlace` checks the values and the storage)
open Lean Elab Command in
run_cmd do
  unless (← ownBufOf ``yeeBx true) && !(← ownBufOf ``yeeBx false) do throwError "yeeBx: no own buffer"

/-! ### Several outputs -/

/-- Two outputs of one launch (Lanyon K2, `ofFnK₂`): the half steps of `Ey` and `Hz` on a periodic row. -/
def yeePair {n : Nat} [NeZero n] (a : R) (e h : R^[n]) : R^[n] × R^[n] :=
  Tensor.ofFnK₂ fun i => (e[i] - a * (h[i] - h[nextP i]), h[i] + a * e[i])

/-- Three outputs (`ofFnK₃`), with a branch shared by them. -/
def tripleOut {n : Nat} (x : R^[n]) : R^[n] × R^[n] × R^[n] :=
  Tensor.ofFnK₃ fun i => let v := x[i]; if v < 0 then (-v, v * v, 1) else (v, v + v, 0)

/-! ### A periodic stencil -/

/-- The five-point Laplacian of a periodic grid (`ofWindowK`, Lanyon K3), of radius 1. -/
def lap5 {nx ny : Nat} [NeZero nx] [NeZero ny] (u : R^[nx, ny]) : R^[nx, ny] :=
  Tensor.ofWindowK 1 (fun _ : Fin 1 => u) fun _ _ w =>
    w 0 0 1 + w 0 2 1 + w 0 1 0 + w 0 1 2 - 4 * w 0 1 1

/-- A window of radius 2 over two fields (`k = 2`): offsets `-2`, `-1`, `0`, `+1` on both axes, and both fields. -/
def win2 {nx ny : Nat} [NeZero nx] [NeZero ny] (u v : R^[nx, ny]) : R^[nx, ny] :=
  Tensor.ofWindowK 2 (fun c : Fin 2 => if c.val = 0 then u else v) fun _ _ w =>
    w 0 0 2 - w 1 2 1 * w 0 3 4 + w 1 2 2 - w 0 1 0

/-- The previous periodic position. -/
def prevP {n : Nat} [NeZero n] (j : Fin n) : Fin n := ⟨(j.val + n - 1) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩

/-! ### The values, at `Float64` and `Float32` -/

def xs64 (n : Nat) : Float^[n] := Tensor.ofFn fun i =>
  if i.val % 7 == 3 then Float.ofBits 0x7FF8000000000123 else (i.val.toFloat - 17) / 7
def xs32 (n : Nat) : Float32^[n] := Tensor.ofFn fun i =>
  if i.val % 7 == 3 then Float32.ofBits 0x7FC00123 else (i.val.toFloat32 - 17) / 7
def ys64 (n : Nat) : Float^[n] :=
  let x := xs64 n
  Tensor.ofFn fun i => if i.val % 3 == 0 then x[i] else (i.val.toFloat - 9) / 5
def ys32 (n : Nat) : Float32^[n] :=
  let x := xs32 n
  Tensor.ofFn fun i => if i.val % 3 == 0 then x[i] else (i.val.toFloat32 - 9) / 5

/-- Equal bits. -/
def same64 {n : Nat} (u v : Float^[n]) : Bool := (List.finRange n).all fun i => u[i].toBits == v[i].toBits
def same32 {n : Nat} (u v : Float32^[n]) : Bool := (List.finRange n).all fun i => u[i].toBits == v[i].toBits

/-- The cases at one scalar: each launch against `Tensor.ofFn` of its body. -/
def cases {R Rs : Type} [RealModelOps R Rs] (same : {n : Nat} → R^[n] → R^[n] → Bool) (x y : R^[5000]) :
    List (String × Bool) :=
  [("bNot", same (bNot x) (Tensor.ofFn fun i => if !ROps.isNaN x[i] then x[i] else 0)),
   ("bAnd", same (bAnd x) (Tensor.ofFn fun i => if !ROps.isNaN x[i] && decide (0 < x[i]) then x[i] else 0)),
   ("bOr", same (bOr x) (Tensor.ofFn fun i => if ROps.isNaN x[i] || decide (x[i] < 0) then 0 else x[i])),
   ("bReq", same (bReq x y) (Tensor.ofFn fun i => if req x[i] y[i] then 0 else x[i] - y[i])),
   ("bParam true", same (bParam true x) (Tensor.ofFn fun _ => 0)),
   ("bParam false", same (bParam false x) x),
   ("cMul", same (cMul x) (Tensor.ofFn fun i => if i.val < 12 then x[i] else 0)),
   ("cConst", same (cConst x) (Tensor.ofFn fun i => if i.val < 3 then x[i] else 0)),
   ("yeePair", let p := yeePair 0.5 x y
      same p.1 (Tensor.ofFn fun i => x[i] - 0.5 * (y[i] - y[nextP i])) && same p.2 (Tensor.ofFn fun i => y[i] + 0.5 * x[i])),
   ("tripleOut", let p := tripleOut x
      same p.1 (Tensor.ofFn fun i => if x[i] < 0 then -x[i] else x[i]) &&
      same p.2.1 (Tensor.ofFn fun i => if x[i] < 0 then x[i] * x[i] else x[i] + x[i]) &&
      same p.2.2 (Tensor.ofFn fun i => if x[i] < 0 then 1 else 0)),
   ("cPack", (List.finRange 4).all fun k =>
      let p := cPack x
      same (Tensor.ofFn fun i : Fin 5000 => (p[i] : R^⟦4⟧)[(k : Fin 4)])
        (Tensor.ofFn fun i : Fin 5000 => if k.val < 3 then x[i] * x[i] else x[i])),
   ("smoothU", same (smoothU x) (Tensor.ofFn fun i => x[i] + x[nextP i])),
   ("rhsBurgers", same (rhsBurgers x) (Tensor.ofFn (rhsBody burgers x))),
   ("rhsLinear", same (rhsLinear (ROps.sqrt 2) x) (Tensor.ofFn (rhsBody ⟨fun v => ROps.sqrt 2 * v⟩ x)))]

def zs64 (n : Nat) : Complex64^[n] :=
  let x := xs64 n
  let y := ys64 n
  Tensor.ofFn fun i => ⟨x[i], y[i]⟩
def zs32 (n : Nat) : Complex32^[n] :=
  let x := xs32 n
  let y := ys32 n
  Tensor.ofFn fun i => ⟨x[i], y[i]⟩
def sameC64 {n : Nat} (u v : Complex64^[n]) : Bool :=
  (List.finRange n).all fun i => u[i].re.toBits == v[i].re.toBits && u[i].im.toBits == v[i].im.toBits
def sameC32 {n : Nat} (u v : Complex32^[n]) : Bool :=
  (List.finRange n).all fun i => u[i].re.toBits == v[i].re.toBits && u[i].im.toBits == v[i].im.toBits

/-- The complex maps at `Complex64` and `Complex32` (above the floor of the maps, so that they launch). -/
def complexCases (_ : Unit) : List (String × Bool) :=
  let z := zs64 5000
  let w := zs32 5000
  [("zExp 64", sameC64 (zExp z) (Tensor.ofFn fun i => RCOps.cexp z[i])),
   ("zExpMul 64", sameC64 (zExpMul z z) (Tensor.ofFn fun i => RCOps.cexp (z[i] * z[i]) + z[i])),
   ("zExp 32", sameC32 (zExp w) (Tensor.ofFn fun i => RCOps.cexp w[i])),
   ("zExpMul 32", sameC32 (zExpMul w w) (Tensor.ofFn fun i => RCOps.cexp (w[i] * w[i]) + w[i]))]

-- not a closed term: the program would launch these kernels when it starts, in every test group
set_option compiler.extract_closed false in
/-- Every case at both floats. -/
def agree (_ : Unit) : List (String × Bool) :=
  (cases same64 (xs64 5000) (ys64 5000)).map (fun (n, b) => (n ++ " 64", b)) ++
    (cases same32 (xs32 5000) (ys32 5000)).map (fun (n, b) => (n ++ " 32", b)) ++ complexCases ()

def mat64 (m n : Nat) (s : Nat) : Float^[m, n] := Tensor.ofFn fun ij => ((ij.1.val * n + ij.2.val + s) % 97).toFloat / 13

/-- The storage of `f x` is that of `x`, when nothing else holds `x`. -/
@[noinline] unsafe def keepsStorage {m n : Nat} (f : Float^[m, n] → Float^[m, n]) (x : Float^[m, n]) : Bool :=
  let a := ptrAddrUnsafe x.data
  ptrAddrUnsafe (f x).data == a

@[noinline] def yee64 {m n : Nat} [NeZero n] (ez : Float^[m, n]) (bx : Float^[m, n]) : Float^[m, n] := yeeBx 0.25 ez bx

def vec64 (n s : Nat) : Float^[n] := Tensor.ofFn fun i => (i.val + s).toFloat
@[noinline] def up64 {n : Nat} (e u : Float^[n]) : Float^[n] := u.updateK fun j v => v - e[j]
@[noinline] unsafe def keepsStorage1 {n : Nat} (f : Float^[n] → Float^[n]) (x : Float^[n]) : Bool :=
  let a := ptrAddrUnsafe x.data
  ptrAddrUnsafe (f x).data == a

@[noinline] def smooth64 (n : Nat) [NeZero n] (u : Float^[n]) : Float^[n] := smoothU u

/-- One size of `runInPlace`. -/
unsafe def inPlaceAt (m n : Nat) [NeZero m] [NeZero n] : IO Unit := do
  let ez := mat64 m n 3
  -- data of its own for each launch: the compiler shares equal expressions, and a shared tensor is held
  unless keepsStorage (yee64 ez) (mat64 m n 11) do
    throw (IO.userError s!"ofFn front end: updateK at {m} x {n} did not keep the storage")
  unless keepsStorage1 (up64 (vec64 (m * n) 1)) (vec64 (m * n) 2) do
    throw (IO.userError s!"ofFn front end: updateK at {m * n} did not keep the storage")
  -- an update that reads its tensor at a neighbour: a fresh tensor, with the values of `ofFn`, even when nothing else holds it
  if keepsStorage1 (smooth64 (m * n)) (vec64 (m * n) 3) then
    throw (IO.userError s!"ofFn front end: smoothU at {m * n} stored into the tensor that it reads")
  let s3 := vec64 (m * n) 4
  let sm := smooth64 (m * n) (vec64 (m * n) 4)
  unless (List.finRange (m * n)).all (fun i => sm[i].toBits == (s3[i] + s3[nextP i]).toBits) do
    throw (IO.userError s!"ofFn front end: the values of smoothU at {m * n}")
  let bx := mat64 m n 5
  let ref : Float^[m, n] := Tensor.ofFn fun ij => bx[ij] - 0.25 * (ez[(ij.1, nextP ij.2)] - ez[ij])
  let out := yee64 ez bx
  let lap := lap5 ez
  let lapRef : Float^[m, n] := Tensor.ofFn fun ij =>
    ez[(prevP ij.1, ij.2)] + ez[(nextP ij.1, ij.2)] + ez[(ij.1, prevP ij.2)] + ez[(ij.1, nextP ij.2)] - 4 * ez[ij]
  unless (List.finRange m).all (fun i => (List.finRange n).all fun j => lap[(i, j)].toBits == lapRef[(i, j)].toBits) do
    throw (IO.userError s!"ofFn front end: the values of the periodic stencil at {m} x {n}")
  let bx := mat64 m n 5
  let w2 := win2 ez bx
  let at2 (t : Float^[m, n]) (i : Fin m) (j : Fin n) (di dj : Nat) : Float :=
    t[(i + Fin.ofNat m di - Fin.ofNat m 2, j + Fin.ofNat n dj - Fin.ofNat n 2)]
  let w2Ref : Float^[m, n] := Tensor.ofFn fun ij =>
    at2 ez ij.1 ij.2 0 2 - at2 bx ij.1 ij.2 2 1 * at2 ez ij.1 ij.2 3 4 + at2 bx ij.1 ij.2 2 2 - at2 ez ij.1 ij.2 1 0
  unless (List.finRange m).all (fun i => (List.finRange n).all fun j => w2[(i, j)].toBits == w2Ref[(i, j)].toBits) do
    throw (IO.userError s!"ofFn front end: the values of the window of radius 2 at {m} x {n}")
  unless (List.finRange m).all (fun i => (List.finRange n).all fun j => out[(i, j)].toBits == ref[(i, j)].toBits) do
    throw (IO.userError s!"ofFn front end: the values of updateK at {m} x {n}")

/-- **In place**: `yeeBx` (and a 1D update) keeps the storage of `bx` that nothing else holds, at 3 × 5, 64 × 64 and
400 × 400 (below and above the floor of the maps); its values, and those of the windows `lap5` and `win2`, are those of
`Tensor.ofFn`. -/
public unsafe def runInPlace : IO Unit := do
  for (m, n) in [(2, 4), (63, 63), (399, 399)] do  -- 3 × 5, 64 × 64, 400 × 400
    -- sizes that the compiler does not know: a tensor of constants is held by the program
    let m := m + (← IO.rand 0 0)
    let n := n + (← IO.rand 0 0)
    inPlaceAt (m + 1) (n + 1)
  IO.println "ofFn front end: updateK keeps the storage; updateK and ofWindowK have the bits of Tensor.ofFn"

/-- **The group**: every case, bit for bit. -/
def run : IO Unit := do
  let rs := agree ()
  for (name, ok) in rs do
    unless ok do throw <| IO.userError s!"ofFn front end: {name} differs from Tensor.ofFn"
  IO.println s!"ofFn front end: {rs.length} cases, the bits of Tensor.ofFn"

end NumLean.Tests.KernelLang.OfFnFrontEnd
