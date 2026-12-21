/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Codegen.Lower

/-!
# The C tree of a range of the groups of a launch on the host

`Kernel.lowerHostRange k`: the code of `Kernel.lowerHost k` (`Codegen/Lower.lean`) for the groups `hk_lo, …, hk_hi - 1`
of a launch. A launch by a team of threads runs the ranges of its groups by calls of it, and a launch by the JIT
(`Host/Jit/`) is the range of all groups. For a grid of several axes it is nested loops (`Codegen.rangeNest`), as the
code of a whole launch is, so that the C compiler vectorizes the last axis: the blocks of the outermost axis that lie in
the range in plain loops whose bounds do not depend on the block (a short inner axis, Euler's `R^[n, 3]`, paid for
bounds computed per row), only the two ends of the range clamped.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

/-- The name of the first group of the range of `Kernel.lowerHostRange`. -/
def Codegen.rangeLoName : String := "hk_lo"

/-- The name of the end (exclusive) of the range of `Kernel.lowerHostRange`. -/
def Codegen.rangeHiName : String := "hk_hi"

/-- **The nested loops over the groups `lo, …, hi - 1`, each axis clamped** to the range, of a grid of `r ≥ 1` axes, around
`group`, which reads `g0, …` and `gid`. At the axis `a`, `hk_s<a>` is the number of groups of one step of the axis and `base`
the first group of the block that the outer axes fix; the block meets the range, so `base < hi`, and the steps that meet
it are `(lo - base) / hk_s<a>` (`0` when the block starts in the range) to `(hi - 1 - base) / hk_s<a>`, at most the last
one of the axis. The bounds of an axis are computed once per block. The divisors are not `0` and the numbers are below
the number of groups, because the whole runs only for `lo < hi`. `Codegen.rangeNest` runs the first and the last block
of the outermost axis so. -/
def Codegen.rangeNestClamped (r : Nat) (lo hi : C.Expr) (group : C.Stmt) : C.Stmt :=
  let g (a : Nat) : C.Expr := .var s!"g{a}" .int
  let one : C.Expr := C.Expr.int 1
  let s (a : Nat) : C.Expr := .var s!"hk_s{a}" .int
  let const (n : String) (e : C.Expr) : C.Stmt := .decl true .priv .int n [] (.expr e)
  -- the number of groups of a step of the axes `r - 2, …, 0` (`1` along the last axis, which has no variable)
  let steps := (List.range (r - 1)).reverse.map fun a =>
    const s!"hk_s{a}" (if a + 2 == r then gdim (a + 1) else .bin .mul (gdim (a + 1)) (s (a + 1)))
  let inSteps (a : Nat) (e : C.Expr) : C.Expr := if a + 1 == r then e else .bin .div e (s a)
  let rec go : (fuel a : Nat) → (base : C.Expr) → C.Stmt
    | 0, _, _ => .skip
    | fuel + 1, a, base =>
      let first : C.Expr := .cond (.bin .lt base lo) (inSteps a (.bin .sub lo base)) (C.Expr.int 0)
      let last : C.Expr := inSteps a (.bin .sub (.bin .sub hi one) base)
      let isLast := a + 1 == r
      let pos : C.Expr := .bin .add base (if isLast then g a else .bin .mul (g a) (s a))
      let body : C.Stmt :=
        if isLast then .seq (const "gid" pos) group
        else .seq (const s!"hk_b{a}" pos) (go fuel (a + 1) (.var s!"hk_b{a}" .int))
      C.Stmt.seqOf [const s!"hk_f{a}" first, const s!"hk_l{a}" last,
        const s!"hk_e{a}" (.cond (.bin .lt (.var s!"hk_l{a}" .int) (gdim a))
          (.bin .add (.var s!"hk_l{a}" .int) one) (gdim a)),
        .loop .int s!"g{a}" (.var s!"hk_f{a}" .int) (.var s!"hk_e{a}" .int) 1 body]
  .ite (.bin .lt lo hi) (C.Stmt.seqOf (steps ++ [go r 0 (C.Expr.int 0)])) .skip

/-- **The nested loops over the groups `lo, …, hi - 1`** of a grid of `r ≥ 2` axes, around `group`, which reads `g0, …` and
`gid`. A block of the outermost axis (`hk_B` groups, the product of the inner extents: a row of the grid when `r = 2`)
lies in the range or meets it at one of its ends: the blocks `hk_F, …, hk_L - 1` that lie in it run in plain loops
`0 … gd<a>` over the inner axes, whose bounds are those of every block, so that the C compiler vectorizes the last axis
once for all of them, also when it is short; the part of the range before `hk_F` and after `hk_L` (less than a block
each, or the whole range when no block lies in it) runs in the clamped loops (`Codegen.rangeNestClamped`), one copy of
them for both parts. `hk_F` is `lo / hk_B` rounded up (`0` without a division when `lo = 0`), `hk_L` is `hi / hk_B`
rounded down (`gd0` without a division when `hi` is the number of groups, as for a launch on one thread); the divisor
is not `0`, because the whole runs only for `lo < hi`. Every group of the range runs once: the parts
`lo, …, hk_F hk_B - 1` (`hk_p = 0`) and `hk_L hk_B, …, hi - 1` (`hk_p = 1`), then the blocks, when `hk_F < hk_L`; the
range itself otherwise (the part `hk_p = 0`, an empty one, and no block). Not in the order of the grid: the groups of a
launch may run in any order (`Host.Jit.launchWith`), and the blocks after both ends were the faster in the quiet
rounds on `stage3` (`docs/design/kernels.md`). -/
def Codegen.rangeNest (r : Nat) (lo hi : C.Expr) (group : C.Stmt) : C.Stmt :=
  let v (n : String) : C.Expr := .var n .int
  let const (n : String) (e : C.Expr) : C.Stmt := .decl true .priv .int n [] (.expr e)
  let s0 : C.Expr := (List.range (r - 1)).foldl (fun acc a => if a == 0 then gdim 1 else .bin .mul acc (gdim (a + 1)))
    (C.Expr.int 1)
  let full : C.Expr := .bin .lt (v "hk_F") (v "hk_L")
  -- the plain loops over the blocks `hk_F, …, hk_L - 1`: no bound depends on the block
  let gidDecl := const "gid" (rowMajor r (fun a => .var s!"g{a}" .int) gdim)
  let inner := (List.range (r - 1)).foldr
    (fun a body => .loop .int s!"g{a + 1}" (C.Expr.int 0) (gdim (a + 1)) 1 body) (.seq gidDecl group)
  let plain := C.Stmt.loop .int "g0" (v "hk_F") (v "hk_L") 1 inner
  let p := v "hk_p"
  -- the two ends: `hk_p = 0` the part before the blocks, `hk_p = 1` the one after them
  let ends := C.Stmt.loop .int "hk_p" (C.Expr.int 0) (C.Expr.int 2) 1
    (.block (C.Stmt.seqOf
      [const "hk_rl" (.cond (.bin .eq p (C.Expr.int 0)) lo (v "hk_T")),
       const "hk_rh" (.cond (.bin .eq p (C.Expr.int 0)) (v "hk_H") hi),
       rangeNestClamped r (v "hk_rl") (v "hk_rh") group]))
  let zero := C.Expr.int 0
  .ite (.bin .lt lo hi) (C.Stmt.seqOf
    [const "hk_B" s0,
     const "hk_F" (.cond (.bin .eq lo zero) zero
       (.bin .add (.bin .div lo (v "hk_B")) (.cond (.bin .ne (.bin .mod lo (v "hk_B")) zero) (C.Expr.int 1) zero))),
     const "hk_L" (.cond (.bin .eq hi (.bin .mul (gdim 0) (v "hk_B"))) (gdim 0) (.bin .div hi (v "hk_B"))),
     const "hk_H" (.cond full (.bin .mul (v "hk_F") (v "hk_B")) hi),
     const "hk_T" (.cond full (.bin .mul (v "hk_L") (v "hk_B")) hi),
     ends, plain]) .skip

/-- **The groups `hk_lo, …, hk_hi - 1` of a launch, as `Kernel.lowerHost` runs them**: the body of a range of a
launch on the host (`Host.bodyText`). The same code of a
group as `Kernel.lowerHost`, under the flag as there (two copies, or three, `Codegen.underFlagHost`); the groups of a launch are the union of its ranges, and every group of
a range runs once (the groups of a launch may run in any order, `Host.Jit.launchWith`). For a kernel whose host grid has
`r` axes (`Codegen.gridRank`) it is `r` nested loops: in the copies without bounds tests, plain ones over the blocks of
the outermost axis that lie in the range and loops clamped to the range at its two ends (`Codegen.rangeNest`); in the
copy with them, the clamped loops alone (`Codegen.rangeNestClamped`). `hk_lo` and `hk_hi`
are `size_t` variables of the context (`0 ≤ hk_lo ≤ hk_hi ≤ ng`). Its arguments are those of `Kernel.launchSig k
istore`; the function is never printed with its head (`C.Fn.printBody`). `conds`: as for `Kernel.lowerHost`; a caller that
needs them too (`Host.Plan.of`) passes them. -/
def Kernel.lowerHostRange (k : Kernel) (istore : List (Nat × Bool) := [])
    (conds : Thunk k.GuardedConds := .mk fun _ => k.guardedConds) : C.Fn :=
  let lo : C.Expr := .cast .int (.var Codegen.rangeLoName .uns)
  let hi : C.Expr := .cast .int (.var Codegen.rangeHiName .uns)
  let posParams : Thunk (List Nat) := .mk fun _ => conds.get.positiveParams
  let nest (tests fresh : Bool) : C.Stmt :=
    let group := Codegen.hostGroup k istore posParams tests fresh
    match Codegen.gridRank k with
    -- the copy with bounds tests is the slow path: the clamped loops alone, one copy of the group
    | some r => if tests then Codegen.rangeNestClamped r lo hi group else Codegen.rangeNest r lo hi group
    | none => .loop .int "gid" lo hi 1 group
  { name := Codegen.fnName
    params := Codegen.fnParams k istore false
    body := C.Stmt.seqOf (Codegen.paramLocals k ++ [Codegen.underFlagHost nest (Codegen.ownCopy k istore)]) }

end NumLean.KernelLang
