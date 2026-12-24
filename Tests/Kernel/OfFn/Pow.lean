/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# `compile_ofFn` of a power `x ^ n`

A power with a literal exponent is the IR node `runa (.npow n)`, in every model. The C of the host and the OpenCL
of a device print it as `Float64.powNat` computes it: products for `n ≤ 3` (`x ^ 2` is `x * x`), `pow` above. At
`Float64` and `Float32` the compiled kernel agrees with `Tensor.ofFn` bit for bit (`run`, the group `OfFnPow.run`).
-/

open NumLean NumLean.KernelLang NumLean.Tensor

namespace NumLean.Tests.KernelLang.OfFnPow

section Generic

-- `[KernelOps R]`: without it the launches of the section find the default instance, the interpreter, at every scalar
-- (`interpretedLaunches` counted them when the test program started)
variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- Squares, cubes and a fifth power, in every model. -/
def powers {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] ^ 2 + x[i] ^ 3 - x[i] ^ 5

/-- `kmeans`' squared distances with `r ^ 2` in place of `r * r`. -/
@[inline] def sum (n : Nat) (f : Fin n → R) : R := Fin.foldl n (fun s i => s + f i) 0

def sqDists {n k d : Nat} (P : R^[n, d]) (C : R^[k, d]) : R^[n, k] :=
  Tensor.ofFnK fun ij => sum d fun l => (P[ij.1, l] - C[ij.2, l]) ^ 2

end Generic

-- the generic launch at both floats is compiled with the module too: `agree` and `agree32` run it when the program starts,
-- and a child process of the tests then compiles nothing (`Tests/Kernel/Host/JitCore.lean` counts the libraries it makes)
attribute [jit_precompile Float32, Float64] powers

/-! ### At `Float64`

The kernels are compiled with the module: `agree` and `agree32` are constants, whose launches run when the program starts. -/

@[jit_precompile Float64] def sqK {n : Nat} (x : Float64^[n]) : Float64^[n] := Tensor.ofFnK fun i => (x[i] + 1) ^ 2
@[jit_precompile Float64] def p5K {n : Nat} (x : Float64^[n]) : Float64^[n] := Tensor.ofFnK fun i => x[i] ^ 5 + x[i] ^ 0

/-- `true` iff `needle` occurs in `s`. -/
def has (s needle : String) : Bool := (s.splitOn needle).length > 1

-- `(x + 1) ^ 2`: one multiplication of a temporary, no `pow`; `x ^ 5` calls `pow`, `x ^ 0` is `1`
#guard !has (Kernel.toHostC (ElemKernel.toKernel sqK.ofFnK_1) .f64 .i32) "pow("
#guard !has (Kernel.toOpenCL (ElemKernel.toKernel sqK.ofFnK_1) .f64 .i32) "pow("
#guard has (Kernel.toHostC (ElemKernel.toKernel p5K.ofFnK_1) .f64 .i32) "pow("
#guard has (Kernel.toOpenCL (ElemKernel.toKernel p5K.ofFnK_1) .f32 .i32) "pow("

/-! ### At `Float32`: `x ^ 5` is `powf`, as `Float32.powNat`, not `pow` in double -/

@[jit_precompile Float32] def sqK32 {n : Nat} (x : Float32^[n]) : Float32^[n] := Tensor.ofFnK fun i => (x[i] + 1) ^ 2
@[jit_precompile Float32] def p5K32 {n : Nat} (x : Float32^[n]) : Float32^[n] := Tensor.ofFnK fun i => x[i] ^ 5 + x[i] ^ 0

#guard has (Kernel.toHostC (ElemKernel.toKernel p5K32.ofFnK_1) .f32 .i32) "powf("
#guard !has (Kernel.toHostC (ElemKernel.toKernel sqK32.ofFnK_1) .f32 .i32) "powf("

/-- The values of the compiled kernels and of `Tensor.ofFn`, bit for bit, on values with signed zeros, infinities
and NaN. -/
def agree : Bool :=
  let xs : List Float64 := [0, -0.0, 1, -1, 1.5, 3.0e200, -3.0e-200, 1 / 0, -1 / 0, 0 / 0, 0.1, -7.25]
  let x : Float64^[12] := Tensor.ofFn fun i => xs.getD i.val 0
  let same (a b : Float64^[12]) : Bool := (List.finRange 12).all fun i => a[i].toBits == b[i].toBits
  same (sqK x) (Tensor.ofFn fun i => (x[i] + 1) * (x[i] + 1)) &&
    same (p5K x) (Tensor.ofFn fun i => x[i] ^ 5 + 1) &&
    same (powers x) (Tensor.ofFn fun i => x[i] * x[i] + x[i] * x[i] * x[i] - x[i] ^ 5)

/-- The same at `Float32`, on the specials and on 4096 consecutive floats around `0x1.ff66f2p+1` (bits
`0x407fb379`), where `powf (x, 5)` and `pow` in double rounded to `float` differ. -/
def agree32 : Bool :=
  let sp : List Float32 := [0, -0.0, 1, -1, 1.5, 1 / 0, -1 / 0, 0 / 0, 0.1, -7.25]
  let xs : List Float32 := sp ++ (List.range 4096).map fun k => Float32.ofBits (0x407fb379 - 2048 + k.toUInt32)
  let N := 4106
  let x : Float32^[4106] := Tensor.ofFn fun i => xs.getD i.val 0
  let same (a b : Float32^[4106]) : Bool := (List.finRange N).all fun i => a[i].toBits == b[i].toBits
  same (sqK32 x) (Tensor.ofFn fun i => (x[i] + 1) * (x[i] + 1)) &&
    same (p5K32 x) (Tensor.ofFn fun i => Float32.pow x[i] 5 + 1) &&
    same (powers x) (Tensor.ofFn fun i => x[i] * x[i] + x[i] * x[i] * x[i] - Float32.pow x[i] 5)

/-- The test group: the compiled kernels agree with `Tensor.ofFn`. -/
public def run : IO Unit := do
  unless agree do throw (IO.userError "OfFnPow: a compiled power differs from `Tensor.ofFn` at Float64")
  unless agree32 do throw (IO.userError "OfFnPow: a compiled power differs from `Tensor.ofFn` at Float32")
  IO.println "OfFnPow: ok"

end NumLean.Tests.KernelLang.OfFnPow
