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
# Powers by a natural known when the kernel is built

`x ^ k` is the power of the model (`RUn.npow k`: at the floats products for `k ≤ 3`, C's `pow` above), and
`prodPow(x, k)` is `k` products from `1` at every `k` (`KernelLang.prodPow`; SciLeanAMR's `NUMLEAN_GAPS.md` 47,
its `Impl.prodPow`). The exponent is a numeral, the variable of a staged loop or `↑(k)`. Each kernel is compared
with plain Lean at `Float64`, bit for bit, and `momFn` is a kernel function specified by `prodPow`, with its proof.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Powers

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

def powK : ElemKernel .real := kernel% [u] =>
  let x := u[gid]
  return x ^ 3 + x ^ 2 - x ^ 5 + -x ^ 2

/-- `x ^ k` over a staged index, and of a vector by component. -/
def stagedK : ElemKernel .real := kernel% [u] =>
  let v := vec(u[gid], 2.0) ^ 2
  return (sum% k in [0:4], u[gid] ^ k) + v[0] * v[1]

/-- `k` products, `k` a Lean natural. -/
def prodK (k : Nat) : ElemKernel .real := kernel% [u] =>
  return prodPow(u[gid] - 0.5, ↑(k)) + prodPow(u[gid], 2)

/-- The moment `x ^ k` by products, as a kernel function. -/
kernel_fn momFn {k : Nat} (x : real) : real where
  spec := KernelLang.prodPow x k
  impl := return prodPow(x, ↑(k))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    refine Stmt.Lemmas.eval_assign_eq ?_
    exact Expr.Lemmas.eval_prodPow c ρ k _

def mom7 : KFun [.real] .real := momFn (k := 7)

def momK : ElemKernel .real := kernel% [u] =>
  return mom7(u[gid])

def N : Nat := 9

def u : Float64^[N] := Tensor.ofFn fun i => 0.75 + Util.g64 11 i.val

def bits {n : Nat} (t : Float64^[n]) : Array UInt64 := t.data.toArray.map (·.toBits)

/-- Plain Lean, the same formula: `x ^ k` is `Float64.powNat`. -/
def ref (f : Float64 → Float64) : Float64^[N] := Tensor.ofFn fun i => f u[i]

#guard bits (powK.run () (↑u, ()) (Fin N)) == bits (ref fun x => x ^ 3 + x ^ 2 - x ^ 5 + -x ^ 2)
#guard bits (stagedK.run () (↑u, ()) (Fin N)) ==
  bits (ref fun x => ((x ^ 0 + x ^ 1) + x ^ 2) + x ^ 3 + (x ^ 2) * (2.0 ^ 2))
#guard bits ((prodK 6).run () (↑u, ()) (Fin N)) ==
  bits (ref fun x => ((((((1 * (x - 0.5)) * (x - 0.5)) * (x - 0.5)) * (x - 0.5)) * (x - 0.5)) * (x - 0.5)) + (1 * x) * x)
#guard bits (momK.run () (↑u, ()) (Fin N)) == bits (ref fun x => KernelLang.prodPow x 7)

/-- `true` iff `needle` occurs in `s`. -/
def has (s needle : String) : Bool := (s.splitOn needle).length > 1

-- `x ^ 5` is C's `pow`; `prodPow(x, 7)` is products only
#guard has (Kernel.toHostC powK.toKernel .f64 .i32) "pow("
#guard !has (Kernel.toHostC momK.toKernel .f64 .i32) "pow("
#guard !has (Kernel.toHostC (prodK 6).toKernel .f64 .i32) "pow("

#guard [powK.toKernel, stagedK.toKernel, (prodK 6).toKernel, momK.toKernel].all (·.codegenIssues.isEmpty)

/-! ### Errors -/

/-- error: an exponent is a numeral, the variable of a staged loop or ↑(n), a Lean natural -/
#guard_msgs in
example : ElemKernel .real := kernel% (m : int) [x] =>
  return x[gid] ^ m

end NumLean.Tests.KernelLang.Powers
