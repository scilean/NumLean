/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Machine.Util
public meta import Tests.Kernel.Machine.Util
public import NumLean.Kernel.Machine.InBounds
public meta import NumLean.Kernel.Machine.InBounds
public import NumLean.Kernel.Lib.Gemm.Tiled
public meta import NumLean.Kernel.Lib.Gemm.Tiled
public import NumLean.Kernel.Lib.Reduce
public meta import NumLean.Kernel.Lib.Reduce
public import NumLean.Kernel.Lib.Update
public meta import NumLean.Kernel.Lib.Update
public import NumLean.Kernel.Lib.Update.Layout
public meta import NumLean.Kernel.Lib.Update.Layout
public import NumLean.Kernel.Lib.Gemm.Entry
public meta import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gather
public meta import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.Reduce.Lanes
public meta import NumLean.Kernel.Lib.Reduce.Lanes
public import NumLean.Kernel.IR.Axes
public meta import NumLean.Kernel.IR.Axes
public import NumLean.Scalar.Float32
public meta import NumLean.Scalar.Float32
public import NumLean.Kernel.Run.StoreKernel
public meta import NumLean.Kernel.Run.StoreKernel
public import Tests.Kernel.Lib.Examples.Blas
public meta import Tests.Kernel.Lib.Examples.Blas
public import Tests.Kernel.Lib.Examples.Gemv
public meta import Tests.Kernel.Lib.Examples.Gemv
public import Tests.Kernel.Lib.Examples.Update
public meta import Tests.Kernel.Lib.Examples.Update
public import Tests.Kernel.Lib.Examples.Slice
public meta import Tests.Kernel.Lib.Examples.Slice
public import Tests.Kernel.Lib.Examples.Reduce
public meta import Tests.Kernel.Lib.Examples.Reduce
public import Tests.Kernel.Lib.Examples.Gemm
public meta import Tests.Kernel.Lib.Examples.Gemm

/-!
# Loads and stores in bounds: the conditions of the kernels of `Lib/` and of the examples, and the test of a launch

Checks of `Kernel.boundsWhen` and `Kernel.inBounds` (`NumLean/Kernel/Machine/InBounds.lean`), by evaluation:

* the conditions found for `axpyK`, `gemv`, `gemmBatch` (per-element kernels, through `ElemKernel.toKernel`),
  `axpyS`, `updN .axpy r` (store kernels, through `StoreKernel.toKernel`), `sumLanes`, `dotLanes`, `sumLanesN r`,
  `dotLanesN r`, `gemvLanesN r`, `gemmTiled`, `gemmReg` (work-group programs; `axpyK`, `gemv`, `axpyS`,
  `dotLanes` and `gemmReg` are examples of `Tests/Kernel/Lib/Examples/`), as text: `p j` is the parameter
  `j` (which must be non-negative), `size b` the number of elements of the buffer `b`, `osize j` of the output
  `j`, `groups` the number of groups, `gdim k` the extent of the axis `k` of the grid, `gaxis0_r` the number of
  indices along the first of `r` axes (the extent of the first axis for a grid of at most `r` axes), `a*b` a
  product and `⌈a/c⌉` a quotient rounded up of such numbers;
* for the reductions (`sumLanes`, `dotLanes`, `sumLanesN`, `dotLanesN`, `gemvLanesN`), **the launches that the
  operations make** (`sumPartials`, `Ops.sumPartialsRef`, `Ops.dotPartialsRef`, `Ops.gemvRowsRef`: the parameters are
  computed as these definitions compute them; for `dotLanes`, as the sum of `sumPartials` with products), for contiguous, strided and permuted layouts and
  for numbers of entries that are not multiples of the number of lanes: accepted exactly when in bounds;
* for each, launches in which the conditions hold and launches in which they fail, compared with a **brute-force
  check through the semantics** (`brute`): every group of the launch is run, and every load that is performed and
  every store is tested against the size of its buffer. `brute` is the specification of the soundness theorems
  (`Prog.GLoadsInBounds`, `Prog.StoresInBounds`) written as a program; it is not proved equal to it;
* on every launch tried the test accepts only what the brute-force check accepts (the theorem), and for the
  kernels whose indices are sums of a position times a stride it accepts exactly those;
* a kernel that loads its indices from a buffer of integers: the range of the elements decides.

The launches are described by their numbers only (`BufView`s with a size and no data, except the index buffer).
-/

-- the checks below are functions of `Unit`, not constants: a constant is computed when the test program starts
set_option compiler.extract_closed false

@[expose] public section

namespace NumLean.Tests.KernelLang.MachineInBounds

open NumLean NumLean.Tensor NumLean.KernelLang NumLean.KernelLang.InBounds NumLean.Tests.KernelLang.MachineUtil
open NumLean.Tests.KernelLang.Examples

/-- An atom as text. -/
def showAtom : Bound.Atom → String
  | .groups => "groups"
  | .gdim k => s!"gdim{k}"
  | .gaxis0 r => s!"gaxis0_{r}"
  | .size b => s!"size{b}"
  | .dim b k => s!"dim{b}_{k}"
  | .osize j => s!"osize{j}"
  | .param j => s!"p{j}"
  | .erange b => s!"erange{b}"
  | .loc l => s!"loc{l}"
  | .gix r k => s!"gix{r}_{k}"
  | .mul a b => s!"{showAtom a}*{showAtom b}"
  | .cdiv a c => s!"⌈{showAtom a}/{showAtom c}⌉"

/-- A polynomial with natural coefficients as text. -/
def showPoly (p : Bound.Poly) : String :=
  if p.terms.isEmpty then "0" else
  " + ".intercalate (p.terms.map fun (m, c) =>
    if m.isEmpty then toString c
    else (if c = 1 then "" else s!"{c} ") ++ " ".intercalate (m.map showAtom))

/-- A condition as text: `a ≤ b` for the polynomial `b - a`. -/
def showSPoly (p : SPoly) : String := s!"{showPoly p.neg} ≤ {showPoly p.pos}"

/-- A condition as text. -/
def showCond : Cond → String
  | .any [p] => showSPoly p
  | .any ps => "(" ++ " or ".intercalate (ps.map showSPoly) ++ ")"
  | .param j => s!"p{j} ≥ 0"
  | .elems b => s!"elems{b} ≥ 0"

/-- The conditions of a kernel as text, the lists of which one must hold with `or all of` between them. -/
def conds (k : Kernel) (lz : Bool := false) : Option (List String) :=
  (k.boundsWhen lz).map fun alts => ["or all of"].intercalate (alts.map (·.map showCond))

/-! ### The conditions found -/

-- `a x + y`: the buffers and the output have an element for every work item
#guard conds axpyK.toKernel = some ["groups ≤ size0", "groups ≤ size1", "groups ≤ osize0"]

-- `gemv`, parameter `K`, buffers `A`, `x`: `rows K ≤ size A`, `K ≤ size x`
#guard conds gemv.toKernel = some ["p0 ≥ 0", "groups p0 ≤ size0", "p0 ≤ size1", "groups ≤ osize0"]

-- `axpyS`, parameters `a xo xs yo ys`, buffers `y`, `x`: `xo + (n - 1) xs < size x`, and the same for `y`, read and
-- stored to
#guard conds axpyS.toKernel = some
  ["p3 ≥ 0", "p4 ≥ 0", "p1 ≥ 0", "p2 ≥ 0", "1 + groups p2 + p1 ≤ size1 + p2", "1 + groups p4 + p3 ≤ size0 + p4",
    "1 + groups p4 + p3 ≤ osize0 + p4"]

-- `updN .axpy r`: an offset and a stride per axis: `off + Σ (extent_a - 1) stride_a < size`
#guard conds (updN .axpy 0).toKernel = some ["p2 ≥ 0", "p1 ≥ 0", "1 + p1 ≤ size1", "1 + p2 ≤ size0", "1 + p2 ≤ osize0"]
#guard conds (updN .axpy 1).toKernel = some
  ["p3 ≥ 0", "p4 ≥ 0", "p1 ≥ 0", "p2 ≥ 0", "1 + gaxis0_1 p2 + p1 ≤ size1 + p2", "1 + gaxis0_1 p4 + p3 ≤ size0 + p4",
    "1 + gaxis0_1 p4 + p3 ≤ osize0 + p4"]
#guard conds (updN .axpy 2).toKernel = some
  ["p4 ≥ 0", "p5 ≥ 0", "p6 ≥ 0", "p1 ≥ 0", "p2 ≥ 0", "p3 ≥ 0", "1 + gdim1 p3 + gaxis0_2 p2 + p1 ≤ size1 + p2 + p3",
    "1 + gdim1 p6 + gaxis0_2 p5 + p4 ≤ size0 + p5 + p6", "1 + gdim1 p6 + gaxis0_2 p5 + p4 ≤ osize0 + p5 + p6"]

-- `sumLanes 2`, parameters `n P`: the lane `p` of a group reads `x[p + j P]` for `j < (n - p + P - 1) / P`, which
-- is below `n`: `n ≤ size x`. The count is a quotient of a non-negative integer when `4 groups ≤ n + P` (a launch
-- of a sum has `P = 4 groups`). The loads and the stores of the shared array are decided (no condition)
#guard conds (sumLanes 2) = some
  ["p0 ≥ 0", "p1 ≥ 0", "4 gaxis0_1 ≤ p0 + p1", "(p0 ≤ size0 or 4 gaxis0_1 + p0 ≤ 1 + size0)", "gaxis0_1 ≤ osize0"]
#guard conds (sumLanes 2) true = conds (sumLanes 2)

-- `gemmTiled 4`, parameters `I J K`, buffers `A`, `B`, output `C`. With lazy guards: `I K ≤ size A`,
-- `K J ≤ size B`, `I J ≤ size C` (the first alternative of each; the others are the bounds from the grid)
#guard conds (gemmTiled 4) true = some
  ["p2 ≥ 0", "p0 ≥ 0", "p0 p2 ≤ size0", "p1 ≥ 0", "(p1 p2 ≤ size1 or 4 gdim1 + p1 p2 ≤ size1 + p1)",
    "(p0 p1 ≤ osize0 or 4 gdim1 + p0 p1 ≤ osize0 + p1 or 4 gaxis0_2 p1 ≤ osize0)"]
-- every load counted (the loads of `select(i < I && k < K, A[i K + k], 0)` too): the buffers must hold the whole
-- tiles of the grid
#guard conds (gemmTiled 4) = some
  ["p2 ≥ 0", "p0 ≥ 0", "3 + 4 gaxis0_2 p2 ≤ size0", "p1 ≥ 0", "4 gdim1 + 2 p1 + p1 p2 ≤ size1",
    "(p0 p1 ≤ osize0 or 4 gdim1 + p0 p1 ≤ osize0 + p1 or 4 gaxis0_2 p1 ≤ osize0)"]

-- `gemmReg` with lazy guards: the same three conditions, with scalar loads (`v = 1`) and with vector loads
-- (`v = 2`: the vector load at `row (K / 2) + k / 2` is inside `I K` scalars)
#guard conds (gemmReg 2 2 2 2 2) true = some
  ["p2 ≥ 0", "p0 ≥ 0", "p0 p2 ≤ size0", "p1 ≥ 0", "(p1 p2 ≤ size1 or 4 gdim1 + p1 p2 ≤ size1 + p1)",
    "(p0 p1 ≤ osize0 or 4 gdim1 + p0 p1 ≤ osize0 + p1 or 4 gaxis0_2 p1 ≤ osize0)"]
#guard conds (gemmReg 2 2 2 2 2 (v := 2)) true = some
  ["p2 ≥ 0", "p0 ≥ 0", "p0 p2 ≤ size0", "p1 ≥ 0", "(p1 p2 ≤ size1 or 8 gdim1 + p1 p2 ≤ size1 + p1)",
    "(p0 p1 ≤ osize0 or 8 gdim1 + p0 p1 ≤ osize0 + p1 or 8 gaxis0_2 p1 ≤ osize0)"]
#guard (conds (gemmReg 2 2 2 2 2)).isSome

/-! ### The other kernels of `Lib/` have conditions -/

#guard [vecMat.toKernel, outerK.toKernel, gemmBatch.toKernel, sliceK.toKernel, (gatherN 2).toKernel,
  scalS.toKernel, mulS.toKernel, axpySelfS.toKernel, gemvS.toKernel, gerS.toKernel, placeS.toKernel,
  (gerN 2).toKernel, (updN .set 2).toKernel, (updN .xpby 2).toKernel, dotLanes 2, sumLanesN 2 1].all
    fun k => (k.boundsWhen).isSome && (k.boundsWhen true).isSome

/-! ### A brute-force check through the semantics -/

section Brute

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}

/-- Whether the index is inside the buffer (`Ctx.InBuf`, decided). -/
def inBuf (c : Ctx R S) {σ : Ty} (b : Var S.bufs σ) (i : Int) : Bool :=
  decide (0 ≤ i) && decide (i < ((c.bufs.get b).size : Int))

/-- Whether every load that the evaluation of `e` performs is inside its buffer: `Expr.GLoads lz` with
`Ctx.InBuf`, decided by evaluating the expression. -/
def exprOK (lz : Bool) (c : Ctx R S) {Γ : List Ty} (ρ : Env R Γ) : {τ : Ty} → Expr S Γ τ → Bool
  | _, .var _ | _, .param _ | _, .gid | _, .len _ | _, .dim _ _ | _, .odim _ | _, .gaxis _ _ | _, .litInt _
  | _, .litNat _ | _, .litSci _ _ _ | _, .litBool _ => true
  | _, .load b i => exprOK lz c ρ i && inBuf c b (i.eval c ρ)
  | _, .loadv b n i =>
    exprOK lz c ρ i && (List.range n).all fun k => inBuf c b ((n : Int) * i.eval c ρ + (k : Int))
  | _, .runa _ a | _, .ineg a | _, .not a | _, .toReal a | _, .vconst a | _, .vuna _ a => exprOK lz c ρ a
  | _, .rbin _ a b | _, .ibin _ a b | _, .rcmp _ a b | _, .icmp _ a b
  | _, .vbin _ a b | _, .dot a b => exprOK lz c ρ a && exprOK lz c ρ b
  | _, .and a b => exprOK lz c ρ a && ((lz && !a.eval c ρ) || exprOK lz c ρ b)
  | _, .or a b => exprOK lz c ρ a && ((lz && a.eval c ρ) || exprOK lz c ρ b)
  | _, .comp a k => exprOK lz c ρ a && exprOK lz c ρ k
  | _, .select k a b =>
    exprOK lz c ρ k && ((lz && !k.eval c ρ) || exprOK lz c ρ a) && ((lz && k.eval c ρ) || exprOK lz c ρ b)
  | _, .vofFn f => (List.finRange _).all fun j => exprOK lz c ρ (f j)
  | _, .call _ xs => (List.finRange _).all fun j => exprOK lz c ρ (xs j)

/-- Whether every load that the run of the statement performs is inside its buffer (`Stmt.GLoads lz` with
`Ctx.InBuf`) and every store it issues inside the buffer it goes to, of `osz` elements: decided by running the
statement. -/
def stmtOK (lz : Bool) (c : Ctx R S) (osz : Nat → Nat) : {Γ : List Ty} → Stmt S Γ → Env R Γ → Bool
  | _, .skip, _ => true
  | _, .seq a b, ρ => stmtOK lz c osz a ρ && stmtOK lz c osz b (a.eval c ρ)
  | _, .assign _ e, ρ => exprOK lz c ρ e
  | _, .setComp _ k e, ρ => exprOK lz c ρ k && exprOK lz c ρ e
  | _, .letMut e rest, ρ => exprOK lz c ρ e && stmtOK lz c osz rest (e.eval c ρ, ρ)
  | _, .ite k t e, ρ => exprOK lz c ρ k && (bif k.eval c ρ then stmtOK lz c osz t ρ else stmtOK lz c osz e ρ)
  | _, .forRange lo hi body, ρ =>
    let l : Int := lo.eval c ρ
    let h : Int := hi.eval c ρ
    exprOK lz c ρ lo && exprOK lz c ρ hi &&
      (forLoop l (h - l).toNat
        (fun i (st : Env R _ × Bool) => ((body.eval c (i, st.1)).2, st.2 && stmtOK lz c osz body (i, st.1)))
        (ρ, true)).2
  | _, .store b i e, ρ =>
    exprOK lz c ρ i && exprOK lz c ρ e && decide (0 ≤ i.eval c ρ) && decide (i.eval c ρ < (osz b.idx : Int))

variable {shared : List Ty}

/-- Whether every load of the run of a program is inside its buffer and every store inside the buffer it goes to
(`Prog.GLoadsInBounds lz` and `Prog.StoresInBounds`): decided by running the group. -/
def progOK (lz : Bool) (sharedSizes osizes : List Nat) (groupSize : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → Env R (counters d) → GroupState R shared S.outs groupSize Γ → Bool
  | _, _, .skip, _, _ => true
  | _, _, .seq a b, δ, st =>
    progOK lz sharedSizes osizes groupSize gdims params bufs g a δ st &&
      progOK lz sharedSizes osizes groupSize gdims params bufs g b δ (a.eval groupSize gdims params bufs g δ st)
  | _, _, .step s, δ, st =>
    (List.finRange groupSize).all fun lid =>
      stmtOK lz (stepCtx gdims params bufs g δ st.sh lid.val) (storeSize shared sharedSizes osizes) s st.pv[lid]
  | _, _, .letMut e rest, δ, st =>
    ((List.finRange groupSize).all fun lid => exprOK lz (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid] e) &&
      progOK lz sharedSizes osizes groupSize gdims params bufs g rest δ
        { st with pv := Vector.ofFn fun lid : Fin groupSize =>
            (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) }
  | _, _, .forRange lo hi body, δ, st =>
    let l : Int := lo.eval (uniformCtx gdims params bufs g δ) ()
    let h : Int := hi.eval (uniformCtx gdims params bufs g δ) ()
    exprOK lz (uniformCtx gdims params bufs g δ) () lo && exprOK lz (uniformCtx gdims params bufs g δ) () hi &&
      (forLoop l (h - l).toNat
        (fun i (p : GroupState R shared S.outs groupSize _ × Bool) =>
          (body.eval groupSize gdims params bufs g (i, δ) p.1,
            p.2 && progOK lz sharedSizes osizes groupSize gdims params bufs g body (i, δ) p.1))
        (st, true)).2

/-- **The brute-force check of a launch**: every group is run, and every load that is performed (with lazy guards
or without) and every store is tested against the size of its buffer. -/
def brute (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes : List Nat)
    (lz : Bool := false) : Bool :=
  (List.range (axesSize gdims)).all fun g =>
    progOK lz k.sharedSizes osizes k.groupSize gdims params bufs g k.body () k.initState

end Brute

/-- The test accepts only launches that the brute-force check accepts. -/
def sound (l : List (Bool × Bool)) : Bool := l.all fun r => !r.1 || r.2

/-- The test and the brute-force check agree. -/
def agree (l : List (Bool × Bool)) : Bool := l.all fun r => r.1 == r.2

/-- The number of launches the test accepts. -/
def accepted (l : List (Bool × Bool)) : Nat := (l.filter (·.1)).length

/-- The integers `lo, …, lo + n - 1`. -/
def ints (lo : Int) (n : Nat) : List Int := (List.range n).map fun i => lo + (i : Int)

/-! ### `axpyK` -/

/-- `axpyK` over `n` elements with buffers of `sx` and `sy` and an output of `so` elements: the test and the
brute-force check. -/
def axpyL (n sx sy so : Nat) : Bool × Bool :=
  (axpyK.toKernel.inBounds (R := Float32) ((1.0 : Float32), ()) (rbuf sx, rbuf sy, ()) [n] [so] [],
    brute axpyK.toKernel (R := Float32) ((1.0 : Float32), ()) (rbuf sx, rbuf sy, ()) [n] [so])

/-- All launches of `axpyK` with numbers below 4. -/
def axpyAll (_ : Unit) : List (Bool × Bool) :=
  (List.range 4).flatMap fun n => (List.range 4).flatMap fun sx => (List.range 4).flatMap fun sy =>
    (List.range 4).map fun so => axpyL n sx sy so

-- 256 launches: the test accepts exactly the launches in which nothing is out of bounds, 100 of them
#guard let l := axpyAll (); l.length = 256 && agree l && accepted l = 100
#guard axpyL 3 3 3 3 = (true, true)
#guard axpyL 3 2 3 3 = (false, false)
#guard axpyL 3 3 3 2 = (false, false)

/-! ### `gemv` -/

/-- `gemv` with `m` rows of `K`, buffers `A` of `sa` and `x` of `sx` elements, an output of `so`: the test and the
brute-force check. -/
def gemvL (m : Nat) (K : Int) (sa sx so : Nat) : Bool × Bool :=
  (gemv.toKernel.inBounds (R := Float32) (K, ()) (rbuf sa, rbuf sx, ()) [m] [so] [],
    brute gemv.toKernel (R := Float32) (K, ()) (rbuf sa, rbuf sx, ()) [m] [so])

/-- The launches of `gemv` with the rows `ms`, the row lengths `Ks` and small buffers. -/
def gemvAll (ms : List Nat) (Ks : List Int) : List (Bool × Bool) :=
  ms.flatMap fun m => Ks.flatMap fun K => (List.range 10).flatMap fun sa =>
    (List.range 4).flatMap fun sx => (List.range 4).map fun so => gemvL m K sa sx so

-- 3200 launches, with `K = -1` and without rows among them: the test accepts only launches in bounds
#guard (gemvAll [0, 1, 2, 3] (ints (-1) 5)).length = 3200 && sound (gemvAll [0, 1, 2, 3] (ints (-1) 5))
-- with a row and `K ≥ 0` it accepts exactly the launches in bounds, 500 of them
#guard agree (gemvAll [1, 2, 3] (ints 0 4)) && accepted (gemvAll [1, 2, 3] (ints 0 4)) = 500
#guard gemvL 3 3 9 3 3 = (true, true)
#guard gemvL 3 3 8 3 3 = (false, false)
#guard gemvL 3 3 9 2 3 = (false, false)
-- no loop runs for `K = -1`: nothing is loaded, and the test refuses (a negative parameter)
#guard gemvL 3 (-1) 0 0 3 = (false, true)

/-! ### `axpyS` -/

/-- `axpyS` over `n` elements, `y[yo + i ys] += a x[xo + i xs]`, with `x` of `sx` and `y` of `sy` elements and an
output of `so`: the test and the brute-force check. -/
def axpySL (n : Nat) (xo xs yo ys : Int) (sx sy so : Nat) : Bool × Bool :=
  (axpyS.toKernel.inBounds (R := Float32) ((1.0 : Float32), xo, xs, yo, ys, ()) (rbuf sy, rbuf sx, ()) [n] [so] [],
    brute axpyS.toKernel (R := Float32) ((1.0 : Float32), xo, xs, yo, ys, ()) (rbuf sy, rbuf sx, ()) [n] [so])

/-- The launches of `axpyS` over the numbers of elements `ns`, with offsets and strides from `lo` on. -/
def axpySAll (ns : List Nat) (lo : Int) : List (Bool × Bool) :=
  ns.flatMap fun n => (ints lo 3).flatMap fun xo => (ints lo 3).flatMap fun xs => (ints 0 2).flatMap fun yo =>
    (ints lo 3).flatMap fun ys => [0, 2, 4, 6].flatMap fun sx => [0, 3, 5].flatMap fun sy => [3, 5].map fun so =>
      axpySL n xo xs yo ys sx sy so

-- 5184 launches, with negative offsets and strides among them: the test accepts only launches in bounds
#guard (axpySAll [0, 1, 2, 3] (-1)).length = 5184 && sound (axpySAll [0, 1, 2, 3] (-1))
-- with an element and no negative number it accepts exactly the launches in bounds
#guard agree (axpySAll [1, 2, 3] 0) && accepted (axpySAll [1, 2, 3] 0) = 1206
-- `x[1 + 2 i]` for `i < 3` needs 6 elements, `y[2 i]` needs 5
#guard axpySL 3 1 2 0 2 6 5 5 = (true, true)
#guard axpySL 3 1 2 0 2 5 5 5 = (false, false)
#guard axpySL 3 1 2 0 2 6 5 4 = (false, false)

/-! ### `updN .axpy` -/

/-- `updN .axpy 1` over a grid of one axis: the test and the brute-force check. -/
def updAxpy1L (n : Nat) (xo xs yo ys : Int) (sx sy so : Nat) : Bool × Bool :=
  ((updN .axpy 1).toKernel.inBounds (R := Float32) ((1.0 : Float32), xo, xs, yo, ys, ()) (rbuf sy, rbuf sx, ()) [n] [so] [],
    brute (updN .axpy 1).toKernel (R := Float32) ((1.0 : Float32), xo, xs, yo, ys, ()) (rbuf sy, rbuf sx, ()) [n] [so])

/-- The launches of `updN .axpy 1` over the numbers of elements `ns`, with offsets and strides from `lo` on. -/
def updAxpy1All (ns : List Nat) (lo : Int) : List (Bool × Bool) :=
  ns.flatMap fun n => (ints lo 3).flatMap fun xo => (ints lo 3).flatMap fun xs => (ints 0 2).flatMap fun yo =>
    (ints lo 3).flatMap fun ys => [0, 2, 4, 6].flatMap fun sx => [0, 3, 5].flatMap fun sy => [3, 5].map fun so =>
      updAxpy1L n xo xs yo ys sx sy so

#guard (updAxpy1All [0, 1, 2, 3] (-1)).length = 5184 && sound (updAxpy1All [0, 1, 2, 3] (-1))
#guard agree (updAxpy1All [1, 2, 3] 0) && accepted (updAxpy1All [1, 2, 3] 0) = 1206

/-- `updN .axpy 2` over an `a x b` grid, with the offset and the two strides of `x` and of `y`: the test and the
brute-force check. -/
def updAxpy2L (a b : Nat) (xo x0 x1 yo y0 y1 : Int) (sx sy so : Nat) : Bool × Bool :=
  ((updN .axpy 2).toKernel.inBounds (R := Float32) ((1.0 : Float32), xo, x0, x1, yo, y0, y1, ()) (rbuf sy, rbuf sx, ())
      [a, b] [so] [],
    brute (updN .axpy 2).toKernel (R := Float32) ((1.0 : Float32), xo, x0, x1, yo, y0, y1, ()) (rbuf sy, rbuf sx, ())
      [a, b] [so])

/-- Launches of `updN .axpy 2` over small grids, with small strides and buffers. -/
def updAxpy2All (_ : Unit) : List (Bool × Bool) :=
  [1, 2, 3].flatMap fun a => [1, 2].flatMap fun b => (ints 0 2).flatMap fun xo => (ints 0 3).flatMap fun x0 =>
    (ints 0 2).flatMap fun x1 => (ints 0 3).flatMap fun y0 => (ints 0 2).flatMap fun y1 =>
      [3, 6, 8].flatMap fun sx => [4, 6].map fun sy => updAxpy2L a b xo x0 x1 0 y0 y1 sx sy sy

-- 2592 launches over grids of two axes: exactly the launches in bounds
#guard let l := updAxpy2All (); l.length = 2592 && agree l && accepted l = 2236
-- a `3 x 2` grid, `x` row-major with rows of 2, `y` transposed (strides `1` and `3`): 6 elements each
#guard updAxpy2L 3 2 0 2 1 0 1 3 6 6 6 = (true, true)
#guard updAxpy2L 3 2 0 2 1 0 1 3 5 6 6 = (false, false)
#guard updAxpy2L 3 2 0 2 1 0 1 3 6 6 5 = (false, false)

/-! ### `sumLanes` -/

/-- `sumLanes lg` over `G` groups with the parameters `n` and `P`, a buffer of `sx` elements and an output of `so`:
the test and the brute-force check. -/
def sumL (lg G : Nat) (n P : Int) (sx so : Nat) : Bool × Bool :=
  ((sumLanes lg).inBounds (R := Float32) (n, P, ()) (rbuf sx, ()) [G] [so] [],
    brute (sumLanes lg) (R := Float32) (n, P, ()) (rbuf sx, ()) [G] [so])

/-- Launches of `sumLanes 2` with small numbers. -/
def sumAll (_ : Unit) : List (Bool × Bool) :=
  [0, 1, 2].flatMap fun G => (ints 0 7).flatMap fun n => (ints 0 10).flatMap fun P =>
    [0, 3, 6, 9, 40].flatMap fun sx => [1, 2].map fun so => sumL 2 G n P sx so

-- 2100 launches with any `P`: the test accepts only launches in bounds, 985 of the 1507
#guard let l := sumAll (); l.length = 2100 && sound l && accepted l = 985 && (l.filter (·.2)).length = 1507

/-- **A launch as `sumPartials` makes it** (`Lib/Reduce/Run.lean`), with `2 ^ lg` lanes per group: `n` entries,
`P = G * 2 ^ lg` lanes over `G` groups, an output of `G` partial sums; the buffer has `sx` elements. -/
def sumReal (lg G n sx : Nat) : Bool × Bool := sumL lg G n ((G * 2 ^ lg : Nat) : Int) sx G

/-- The launches of a sum of `n < 30` entries over `1`, `2`, `3` groups of `4` lanes, on a buffer of `n` elements
and on one that is an element short. -/
def sumRealAll (_ : Unit) : List (Bool × Bool) :=
  [1, 2, 3].flatMap fun G => (List.range 30).flatMap fun n => [0, 1].map fun d => sumReal 2 G n (n - d)

-- 180 launches, every `n` (the multiples of the number of lanes and the others): the test accepts exactly the
-- launches in bounds, the 93 with a whole buffer
#guard let l := sumRealAll (); l.length = 180 && agree l && accepted l = 93
-- the launch that was refused before the analysis followed the lane
#guard sumL 2 2 30 8 30 2 = (true, true)
#guard sumL 2 2 30 8 29 2 = (false, false)
-- the kernel of `sumPartials` (`sumLanes8`: 256 lanes per group): 1000 entries over 1 and 3 groups, fewer entries
-- than lanes, a multiple of the number of lanes, and the second launch of a sum (3 partial sums, one group)
#guard sumReal 8 1 1000 1000 = (true, true)
#guard sumReal 8 3 1000 1000 = (true, true)
#guard sumReal 8 3 1000 999 = (false, false)
#guard sumReal 8 2 5 5 = (true, true)
#guard sumReal 8 3 768 768 = (true, true)
#guard sumReal 8 1 3 3 = (true, true)

/-! ### `dotLanes` -/

-- `dotLanes 2`, parameters `n P`, buffers `x`, `y`: the conditions of `sumLanes` for both buffers
#guard conds (dotLanes 2) = some
  ["p0 ≥ 0", "p1 ≥ 0", "4 gaxis0_1 ≤ p0 + p1", "(p0 ≤ size0 or 4 gaxis0_1 + p0 ≤ 1 + size0)",
    "(p0 ≤ size1 or 4 gaxis0_1 + p0 ≤ 1 + size1)", "gaxis0_1 ≤ osize0"]

/-- `dotLanes lg` over `G` groups with the parameters `n` and `P`, buffers of `sx` and `sy` elements and an output
of `so`: the test and the brute-force check. -/
def dotL (lg G : Nat) (n P : Int) (sx sy so : Nat) : Bool × Bool :=
  ((dotLanes lg).inBounds (R := Float32) (n, P, ()) (rbuf sx, rbuf sy, ()) [G] [so] [],
    brute (dotLanes lg) (R := Float32) (n, P, ()) (rbuf sx, rbuf sy, ()) [G] [so])

/-- The launches of `dotLanes 2` as `sumPartials` makes them (`n` entries, `P = 4 G` lanes) for `n < 20` over `1`, `2`, `3` groups, on buffers
of `n` elements or an element short. -/
def dotRealAll (_ : Unit) : List (Bool × Bool) :=
  [1, 2, 3].flatMap fun G => (List.range 20).flatMap fun n => [0, 1].flatMap fun dx => [0, 1].map fun dy =>
    dotL 2 G (n : Nat) ((G * 4 : Nat) : Int) (n - dx) (n - dy) G

-- 240 launches: exactly the launches in bounds
#guard let l := dotRealAll (); l.length = 240 && agree l && accepted l = 69
-- `dotLanes 8`, over `G` groups of `256` lanes
#guard dotL 8 3 1000 (3 * 256) 1000 1000 3 = (true, true)
#guard dotL 8 3 1000 (3 * 256) 1000 999 3 = (false, false)

/-! ### The reductions through a layout: `sumLanesN`, `dotLanesN`, `gemvLanesN`

The entry at the row-major position `e` of a layout over `r` axes is at `offset + ∑ index_k(e) * stride_k`, with
`index_0(e) = e / D_0`, `index_k(e) = (e / D_k) % E_k` and `index_{r-1}(e) = e % E_{r-1}` (`Expr.posAt`). The
remainder by the extent `E_k` is below it when `E_k ≥ 1` (a condition), and the quotient of `e < n` by `D_0` is
below `⌈n / D_0⌉`, a number of the launch (`Bound.Atom.cdiv`): the number of indices along the first axis. -/

-- `sumLanesN 2 1`, parameters `n P D0 E0 off s0`: `off + (n - 1) s0 < size x`
#guard conds (sumLanesN 2 1) = some
  ["p0 ≥ 0", "p1 ≥ 0", "4 gaxis0_1 ≤ p0 + p1", "p4 ≥ 0", "p5 ≥ 0",
    "(1 + p0 p5 + p4 ≤ size0 + p5 or 1 + 4 gaxis0_1 p5 + p0 p5 + p4 ≤ size0 + 2 p5)", "gaxis0_1 ≤ osize0"]
-- `sumLanesN 2 2`, parameters `n P D0 D1 E0 E1 off s0 s1`:
-- `off + (⌈n / D0⌉ - 1) s0 + (E1 - 1) s1 < size x`, with `E1 ≥ 1`
#guard conds (sumLanesN 2 2) = some
  ["p0 ≥ 0", "p1 ≥ 0", "4 gaxis0_1 ≤ p0 + p1", "p6 ≥ 0", "p2 ≥ 0", "p7 ≥ 0", "p5 ≥ 0", "1 ≤ p5", "p8 ≥ 0",
    "(1 + p5 p8 + p6 + p7 ⌈p0/p2⌉ ≤ size0 + p7 + p8 or 1 + p0 p8 + p6 + p7 ⌈p0/p2⌉ ≤ size0 + p7 + p8)",
    "gaxis0_1 ≤ osize0"]
-- `sumLanesN 2 3`, parameters `n P D0 D1 D2 E0 E1 E2 off s0 s1 s2`
#guard conds (sumLanesN 2 3) = some
  ["p0 ≥ 0", "p1 ≥ 0", "4 gaxis0_1 ≤ p0 + p1", "p8 ≥ 0", "p2 ≥ 0", "p9 ≥ 0", "p3 ≥ 0", "p6 ≥ 0", "1 ≤ p6", "p10 ≥ 0",
    "p7 ≥ 0", "1 ≤ p7", "p11 ≥ 0",
    "(1 + p6 p10 + p7 p11 + p8 + p9 ⌈p0/p2⌉ ≤ size0 + p9 + p10 + p11 or 1 + p0 p11 + p6 p10 + p8 + p9 ⌈p0/p2⌉ ≤ size0 + p9 + p10 + p11)",
    "gaxis0_1 ≤ osize0"]
-- `dotLanesN 2 2`, parameters `n P D0 D1 E0 E1 xoff xs0 xs1 yoff ys0 ys1`: the condition of `sumLanesN` for each
-- of the two layouts
#guard conds (dotLanesN 2 2) = some
  ["p0 ≥ 0", "p1 ≥ 0", "4 gaxis0_1 ≤ p0 + p1", "p6 ≥ 0", "p2 ≥ 0", "p7 ≥ 0", "p5 ≥ 0", "1 ≤ p5", "p8 ≥ 0",
    "(1 + p5 p8 + p6 + p7 ⌈p0/p2⌉ ≤ size0 + p7 + p8 or 1 + p0 p8 + p6 + p7 ⌈p0/p2⌉ ≤ size0 + p7 + p8)", "p9 ≥ 0",
    "p10 ≥ 0", "p11 ≥ 0",
    "(1 + p5 p11 + p9 + p10 ⌈p0/p2⌉ ≤ size1 + p10 + p11 or 1 + p0 p11 + p9 + p10 ⌈p0/p2⌉ ≤ size1 + p10 + p11)",
    "gaxis0_1 ≤ osize0"]
-- `gemvLanesN 2 1` (the rows of `A x`: a group per row, lanes over the columns), parameters `K D0 E0 off s0`,
-- buffers `A`, `x`: `off + (rows K - 1) s0 < size A` and `K ≤ size x`
#guard conds (gemvLanesN 2 1) = some
  ["p0 ≥ 0", "p3 ≥ 0", "p4 ≥ 0", "1 + gaxis0_1 p0 p4 + p3 ≤ size0 + p4", "p0 ≤ size1", "gaxis0_1 ≤ osize0"]
-- `gemvLanesN 2 2`, parameters `K D0 D1 E0 E1 off s0 s1`: the entry `row K + k` is below `rows K`, and its
-- index along the first axis is below `⌈rows K / D0⌉`
#guard conds (gemvLanesN 2 2) = some
  ["p0 ≥ 0", "p5 ≥ 0", "p1 ≥ 0", "p6 ≥ 0", "p4 ≥ 0", "1 ≤ p4", "p7 ≥ 0",
    "(1 + p4 p7 + p5 + p6 ⌈gaxis0_1*p0/p1⌉ ≤ size0 + p6 + p7 or 1 + gaxis0_1 p0 p7 + p5 + p6 ⌈gaxis0_1*p0/p1⌉ ≤ size0 + p6 + p7)",
    "p0 ≤ size1", "gaxis0_1 ≤ osize0"]
#guard [sumLanesN 8 1, sumLanesN 8 2, sumLanesN 8 3, sumLanesN 8 4, dotLanesN 8 1, dotLanesN 8 2, dotLanesN 8 3,
  gemvLanesN 8 1, gemvLanesN 8 2, gemvLanesN 8 3].all fun k => (k.boundsWhen true).isSome && k.boundsWhen true = k.boundsWhen

/-- The number of elements that a layout with the offset `off` and the strides `strs` over axes of the extents
`dims` reaches: one more than the position of the last entry. -/
def reach (dims : List Nat) (off : Int) (strs : List Int) : Nat :=
  (off + ((dims.zip strs).map fun p => ((p.1 : Int) - 1) * p.2).sum + 1).toNat

/-- **A launch as `Ops.sumPartialsRef` makes it** (`Ops/Reduce.lean`), with `2 ^ lg` lanes per group: the kernel
`sumLanesN lg r` for the `r` normalised axes of the shape `dims` under the layout with the offset `off` and the
strides `strs` (`Axes.normOf`, as in `Layout.axes1`), the parameters `n = ∏ dims`, `P = G * 2 ^ lg` and the
integers of the layout (`Axes.layoutInts`, as in `Layout.ints1`), over `G` groups into `G` partial sums, on a
buffer of `sx` elements. The number of axes of the kernel, the test and the brute-force check. -/
def sumNL (lg G : Nat) (dims : List Nat) (off : Int) (strs : List Int) (sx : Nat) : Nat × Bool × Bool :=
  let axes := Axes.normOf dims [strs]
  let dims1 := axes.map (·.1)
  let r := dims1.length
  let ps : Env Float32 (sumLanesN lg r).sig.params :=
    (((dims.prod : Nat) : Int), ((G * 2 ^ lg : Nat) : Int),
      Env.ints (Axes.layoutInts dims1 off (Axes.strides axes 0)) (3 * r + 1))
  (r, (sumLanesN lg r).inBounds (R := Float32) ps (rbuf sx, ()) [G] [G] [],
    brute (sumLanesN lg r) (R := Float32) ps (rbuf sx, ()) [G] [G])

/-- Layouts of small shapes: the shape, the offset, the strides. Contiguous ones (one axis after the
normalisation), a strided vector, a transposed matrix, every other row of a matrix, a matrix inside a larger one,
and tensors of three axes with their axes permuted or strided. -/
def layouts : List (List Nat × Int × List Int) :=
  [([7], 0, [1]), ([3, 4], 0, [4, 1]), ([2, 3, 4], 0, [12, 4, 1]), ([7], 1, [2]), ([5], 3, [3]),
    ([3, 4], 0, [1, 3]), ([3, 4], 2, [8, 1]), ([3, 5], 1, [7, 1]), ([4, 3], 0, [1, 5]),
    ([2, 3, 4], 0, [1, 2, 6]), ([2, 3, 4], 1, [20, 1, 5]), ([3, 2, 2], 0, [4, 1, 2]), ([2, 3, 4], 0, [12, 1, 3])]

/-- The launches of `Ops.sumPartialsRef` for the layouts `layouts` over `1`, `2`, `3` groups of `4` lanes, on a
buffer that holds the layout exactly, with a spare element, and an element short. -/
def sumNAll (_ : Unit) : List (Nat × Bool × Bool) :=
  layouts.flatMap fun (dims, off, strs) => [1, 2, 3].flatMap fun G => [0, 1, 2].map fun d =>
    sumNL 2 G dims off strs (reach dims off strs + 1 - d)

-- 117 launches, on one, two and three normalised axes (45, 36 and 36 of them), with numbers of entries that are
-- not multiples of the number of lanes: the test accepts exactly the launches in bounds, the 78 on a buffer that
-- holds the layout
#guard let l := sumNAll (); l.length = 117 && agree (l.map (·.2)) && accepted (l.map (·.2)) = 78
#guard let l := sumNAll (); [1, 2, 3].map (fun r => (l.filter (·.1 == r)).length) = [45, 36, 36]
-- `sumLanesN8`, as `Ops.sumPartialsRef` launches it: a `30 x 40` matrix transposed, 1200 entries over 2 groups of 256
-- lanes
#guard sumNL 8 2 [30, 40] 0 [1, 30] 1200 = (2, true, true)
#guard sumNL 8 2 [30, 40] 0 [1, 30] 1199 = (2, false, false)
#guard sumNL 8 3 [5, 6, 7] 2 [1, 10, 60] (reach [5, 6, 7] 2 [1, 10, 60]) = (3, true, true)
#guard sumNL 8 3 [5, 6, 7] 2 [1, 10, 60] (reach [5, 6, 7] 2 [1, 10, 60] - 1) = (3, false, false)

/-- `sumLanesN 2 2` with any integers for its parameters `n P D0 D1 E0 E1 off s0 s1`, over `G` groups, on a buffer
of `sx` elements: the test and the brute-force check. -/
def sumN2L (G : Nat) (n P D0 E1 off s0 s1 : Int) (sx : Nat) : Bool × Bool :=
  ((sumLanesN 2 2).inBounds (R := Float32) (n, P, D0, 1, 0, E1, off, s0, s1, ()) (rbuf sx, ()) [G] [G] [],
    brute (sumLanesN 2 2) (R := Float32) (n, P, D0, 1, 0, E1, off, s0, s1, ()) (rbuf sx, ()) [G] [G])

/-- Launches of `sumLanesN 2 2` with small integers that are not those of a layout: any number of entries, any
divisor and any extent (zero and negative ones among them). -/
def sumN2All (_ : Unit) : List (Bool × Bool) :=
  [1, 2].flatMap fun G => (ints 0 7).flatMap fun n => (ints (-1) 5).flatMap fun D0 => (ints (-1) 4).flatMap fun E1 =>
    (ints 0 3).flatMap fun s0 => (ints 0 2).flatMap fun s1 => [0, 4, 9].map fun sx =>
      sumN2L G n ((4 * G : Nat) : Int) D0 E1 0 s0 s1 sx

-- 5040 launches: the test accepts only launches in bounds, 1316 of the 3096
#guard let l := sumN2All (); l.length = 5040 && sound l && accepted l = 1316 && (l.filter (·.2)).length = 3096

/-- **A launch as `Ops.dotPartialsRef` makes it** (`Ops/Gemv.lean`): `dotLanesN lg r` on the normalised axes of
the shape `dims` for the two layouts (`Axes.normOf`, as in `Layout.axes2`), the parameters `n`, `P = G * 2 ^ lg`
and the integers of `Ops.dotInts`, over `G` groups, on buffers of `sx` and `sy` elements. -/
def dotNL (lg G : Nat) (dims : List Nat) (xoff : Int) (xstrs : List Int) (yoff : Int) (ystrs : List Int)
    (sx sy : Nat) : Nat × Bool × Bool :=
  let axes := Axes.normOf dims [xstrs, ystrs]
  let dims1 := axes.map (·.1)
  let r := dims1.length
  let ps : Env Float32 (dotLanesN lg r).sig.params :=
    (((dims.prod : Nat) : Int), ((G * 2 ^ lg : Nat) : Int),
      Env.ints (Axes.axesInts dims1 (xoff :: Axes.strides axes 0 ++ yoff :: Axes.strides axes 1)) (4 * r + 2))
  (r, (dotLanesN lg r).inBounds (R := Float32) ps (rbuf sx, rbuf sy, ()) [G] [G] [],
    brute (dotLanesN lg r) (R := Float32) ps (rbuf sx, rbuf sy, ()) [G] [G])

/-- The launches of `Ops.dotPartialsRef` for every two layouts of `layouts` of the same shape, over `1` and `3` groups
of `4` lanes, on buffers that hold the layouts exactly or are an element short. -/
def dotNAll (_ : Unit) : List (Nat × Bool × Bool) :=
  layouts.flatMap fun (dims, xo, xs) => (layouts.filter (·.1 == dims)).flatMap fun (_, yo, ys) =>
    [1, 3].flatMap fun G => [0, 1].flatMap fun dx => [0, 1].map fun dy =>
      dotNL 2 G dims xo xs yo ys (reach dims xo xs - dx) (reach dims yo ys - dy)

-- 264 launches on one, two and three normalised axes: exactly the launches in bounds, the 66 on whole buffers
#guard let l := dotNAll (); l.length = 264 && agree (l.map (·.2)) && accepted (l.map (·.2)) = 66
#guard let l := dotNAll (); [1, 2, 3].all fun r => l.any (·.1 == r)
-- `dotLanesN8`: a contiguous `30 x 40` matrix with its transpose
#guard dotNL 8 2 [30, 40] 0 [40, 1] 0 [1, 30] 1200 1200 = (2, true, true)
#guard dotNL 8 2 [30, 40] 0 [40, 1] 0 [1, 30] 1200 1199 = (2, false, false)

/-- **A launch as `Ops.gemvRowsRef` makes it** (`Ops/Gemv.lean`): `gemvLanesN lg r` on the normalised axes of the
matrix of the shape `rows ++ cols` under its layout, the parameter `K = ∏ cols` and the integers of the layout,
a group per row, on a buffer `A` of `sa` elements and a gathered `x` of `sx` elements (`K` in a launch of the
operation). -/
def gemvNL (lg : Nat) (rows cols : List Nat) (off : Int) (strs : List Int) (sa sx : Nat) : Nat × Bool × Bool :=
  let axes := Axes.normOf (rows ++ cols) [strs]
  let dims1 := axes.map (·.1)
  let r := dims1.length
  let ps : Env Float32 (gemvLanesN lg r).sig.params :=
    (((cols.prod : Nat) : Int), Env.ints (Axes.layoutInts dims1 off (Axes.strides axes 0)) (3 * r + 1))
  (r, (gemvLanesN lg r).inBounds (R := Float32) ps (rbuf sa, rbuf sx, ()) [rows.prod] [rows.prod] [],
    brute (gemvLanesN lg r) (R := Float32) ps (rbuf sa, rbuf sx, ()) [rows.prod] [rows.prod])

/-- Matrices for `Ops.gemvRowsRef`: the shapes of the rows and of the columns, the offset and the strides. Contiguous
ones, transposed ones, strided ones, a batch of rows, a matrix of columns with two axes. -/
def matrices : List (List Nat × List Nat × Int × List Int) :=
  [([3], [5], 0, [5, 1]), ([3], [4], 0, [4, 1]), ([1], [9], 0, [9, 1]), ([4], [1], 0, [1, 1]),
    ([3], [5], 0, [1, 3]), ([3], [5], 2, [10, 1]), ([3], [5], 1, [7, 2]), ([4], [6], 0, [1, 4]),
    ([2, 3], [5], 0, [15, 5, 1]), ([2, 3], [5], 0, [1, 2, 6]), ([3], [2, 3], 0, [1, 9, 3]), ([2], [3, 4], 1, [30, 1, 4])]

/-- The launches of `Ops.gemvRowsRef` for `matrices` with `4` lanes over the columns, on buffers that hold the matrix
and the vector exactly or are an element short. -/
def gemvNAll (_ : Unit) : List (Nat × Bool × Bool) :=
  matrices.flatMap fun (rows, cols, off, strs) => [0, 1].flatMap fun da => [0, 1].map fun dx =>
    gemvNL 2 rows cols off strs (reach (rows ++ cols) off strs - da) (cols.prod - dx)

-- 48 launches, with numbers of columns that are not multiples of the number of lanes, on one, two and three
-- normalised axes (20, 20 and 8 of them): exactly the launches in bounds, the 12 on whole buffers
#guard let l := gemvNAll (); l.length = 48 && agree (l.map (·.2)) && accepted (l.map (·.2)) = 12
#guard let l := gemvNAll (); [1, 2, 3].map (fun r => (l.filter (·.1 == r)).length) = [20, 20, 8]
-- `gemvLanesN8`, as `Ops.gemvRowsRef` launches it: 300 columns (not a multiple of 256), contiguous and transposed
#guard gemvNL 8 [3] [300] 0 [300, 1] 900 300 = (1, true, true)
#guard gemvNL 8 [3] [300] 0 [1, 3] 900 300 = (2, true, true)
#guard gemvNL 8 [3] [300] 0 [1, 3] 899 300 = (2, false, false)
#guard gemvNL 8 [3] [300] 0 [1, 3] 900 299 = (2, false, false)

/-! ### `gemmBatch` -/

-- `gemmBatch`, parameters `I J K`, buffers `A`, `B`: the work item `gid` is the entry `(b, i, j)` with
-- `b = gid / (I J)`, below `⌈groups / (I J)⌉` (the number of matrices of the batch), `i = (gid / J) % I` and
-- `j = gid % J`, for `I, J ≥ 1`: `batch I K ≤ size A` and `batch K J ≤ size B`
#guard conds gemmBatch.toKernel = some
  ["p0 ≥ 0", "p1 ≥ 0", "1 ≤ p0", "1 ≤ p1", "p2 ≥ 0",
    "(p0 p2 ⌈groups/p0*p1⌉ ≤ size0 or p0 p2 ⌈groups/p0*p1⌉ + p2 ⌈groups/p1⌉ ≤ size0 + p0 p2 or groups p2 + p0 p2 ⌈groups/p0*p1⌉ ≤ size0 + p0 p2)",
    "(p1 p2 ⌈groups/p0*p1⌉ ≤ size1 or groups + p1 p2 ⌈groups/p0*p1⌉ ≤ size1 + p1 or groups p1 p2 ≤ size1)",
    "groups ≤ osize0"]

/-- `gemmBatch` for a batch of `nb` products of `I x K` by `K x J`, on buffers of `sa` and `sb` elements. -/
def batchL (nb I J K sa sb : Nat) : Bool × Bool :=
  (gemmBatch.toKernel.inBounds (R := Float32) ((I : Int), (J : Int), (K : Int), (1.0 : Float32), ())
      (rbuf sa, rbuf sb, ()) [nb * I * J] [nb * I * J] [],
    brute gemmBatch.toKernel (R := Float32) ((I : Int), (J : Int), (K : Int), (1.0 : Float32), ())
      (rbuf sa, rbuf sb, ()) [nb * I * J] [nb * I * J])

/-- Batches of small products, on buffers of the sizes of the operands or an element short. -/
def batchAll (_ : Unit) : List (Bool × Bool) :=
  [1, 2, 3].flatMap fun nb => [1, 2, 3].flatMap fun I => [1, 2].flatMap fun J => [1, 2, 3].flatMap fun K =>
    [0, 1].flatMap fun da => [0, 1].map fun db => batchL nb I J K (nb * I * K - da) (nb * K * J - db)

-- 216 launches: exactly the launches in bounds, the 54 on whole buffers
#guard let l := batchAll (); l.length = 216 && agree l && accepted l = 54

/-! ### `gemmTiled` -/

/-- `gemmTiled ts` for `I x K` times `K x J`. -/
def tiledL (ts I J K sa sb so : Nat) (lz : Bool) : Bool × Bool :=
  ((gemmTiled ts).inBounds (R := Float32) ((I : Int), (J : Int), (K : Int), ()) (rbuf sa, rbuf sb, ())
      [(I + ts - 1) / ts, (J + ts - 1) / ts] [so] [] [] lz,
    brute (gemmTiled ts) (R := Float32) ((I : Int), (J : Int), (K : Int), ()) (rbuf sa, rbuf sb, ())
      [(I + ts - 1) / ts, (J + ts - 1) / ts] [so] lz)

/-- The launches of `gemmTiled 2` for matrices with extents up to 3, with buffers of the sizes of the matrices or
one element short. -/
def tiledAll (lz : Bool) : List (Bool × Bool) :=
  [1, 2, 3].flatMap fun I => [1, 2, 3].flatMap fun J => [1, 2, 3].flatMap fun K =>
    [0, 1].flatMap fun da => [0, 1].flatMap fun db => [0, 1].map fun dc =>
      tiledL 2 I J K (I * K - da) (K * J - db) (I * J - dc) lz

-- lazy guards: 216 launches with buffers of the sizes of the matrices or one element short; the test accepts
-- exactly the launches in which no load that is performed and no store is out of bounds, the 27 with whole buffers
#guard (tiledAll true).length = 216 && agree (tiledAll true) && accepted (tiledAll true) = 27
-- every load counted: the loads of the tiles beyond the matrices are out of bounds in all but one of these
-- launches, and the test accepts none
#guard sound (tiledAll false) && accepted (tiledAll false) = 0 && ((tiledAll false).filter (·.2)).length = 1
#guard tiledL 2 3 3 3 9 9 9 true = (true, true)
#guard tiledL 2 3 3 3 9 9 9 false = (false, false)
-- with buffers that hold the whole tiles, also without the guards
#guard tiledL 2 3 3 3 100 100 9 false = (true, true)

/-! ### `gemmReg` -/

/-- `gemmReg` for `I x K` times `K x J` over its grid of tiles, with buffers of `sa`, `sb` and `so` elements: the
test and the brute-force check. -/
def regL (wy wx gm gn kv v I J K sa sb so : Nat) (lz : Bool) : Bool × Bool :=
  let bm := wy * (gm * v)
  let bn := wx * (gn * v)
  ((gemmReg wy wx gm gn kv v).inBounds (R := Float32) ((I : Int), (J : Int), (K : Int), ()) (rbuf sa, rbuf sb, ())
      [(I + bm - 1) / bm, (J + bn - 1) / bn] [so] [] [] lz,
    brute (gemmReg wy wx gm gn kv v) (R := Float32) ((I : Int), (J : Int), (K : Int), ()) (rbuf sa, rbuf sb, ())
      [(I + bm - 1) / bm, (J + bn - 1) / bn] [so] lz)

/-- The launches of `gemmReg` for matrices with extents up to 3 (and `K` up to 4), with buffers of the sizes of
the matrices or one element short. -/
def regAll (wy wx gm gn kv v : Nat) (lz : Bool) : List (Bool × Bool) :=
  [1, 2, 3].flatMap fun I => [1, 2, 3].flatMap fun J => [1, 2, 3, 4].flatMap fun K =>
    [0, 1].flatMap fun da => [0, 1].flatMap fun db => [0, 1].map fun dc =>
      regL wy wx gm gn kv v I J K (I * K - da) (K * J - db) (I * J - dc) lz

-- lazy guards, scalar loads (`v = 1`): 288 launches, exactly the 36 with whole buffers
#guard (regAll 2 2 1 1 2 1 true).length = 288 && agree (regAll 2 2 1 1 2 1 true) && accepted (regAll 2 2 1 1 2 1 true) = 36
-- lazy guards, vector loads of two (`v = 2`): the same
#guard agree (regAll 1 2 1 1 1 2 true) && accepted (regAll 1 2 1 1 1 2 true) = 36
-- every load counted: none of these launches is in bounds, and none is accepted
#guard sound (regAll 1 2 1 1 1 2 false) && accepted (regAll 1 2 1 1 1 2 false) = 0 &&
  ((regAll 1 2 1 1 1 2 false).filter (·.2)).length = 0
#guard regL 2 2 1 1 2 1 3 3 4 12 12 9 true = (true, true)
#guard regL 2 2 1 1 2 1 3 3 4 11 12 9 true = (false, false)
#guard regL 1 2 1 1 1 2 3 3 4 12 12 9 true = (true, true)
#guard regL 1 2 1 1 1 2 3 3 4 12 11 9 true = (false, false)
#guard regL 1 2 1 1 1 2 3 3 4 12 12 8 true = (false, false)

/-! ### Indices loaded from a buffer of integers -/

/-- `y[gid] = x[idx[gid]]`: the buffers are `idx` (integers) and `x`. -/
def gatherIdx : ElemKernel .real where
  sig := { params := [], bufs := [.int, .real] }
  body := .ret (.load (.there .here) (.load .here .gid))

-- the elements of `idx` are non-negative (a condition) and at most `erange0`, their proved magnitude
#guard conds gatherIdx.toKernel = some ["groups ≤ size0", "elems0 ≥ 0", "1 + erange0 ≤ size1", "groups ≤ osize0"]

/-- A buffer of integers with the given elements. -/
def ibuf (l : List Int) : BufView Float32 .int := { size := l.length, get := fun i => l.getD i 0 }

/-- `gatherIdx` over `n` elements with the indices `idx`, a buffer `x` of `sx` elements, the magnitude `mag` of
the indices and whether they are known to be non-negative. -/
def gatherL (n : Nat) (idx : List Int) (sx mag : Nat) (nonneg : Bool) : Bool × Bool :=
  (gatherIdx.toKernel.inBounds (R := Float32) () (ibuf idx, rbuf sx, ()) [n] [n] [mag] [nonneg],
    brute gatherIdx.toKernel (R := Float32) () (ibuf idx, rbuf sx, ()) [n] [n])

#guard gatherL 3 [4, 0, 2] 5 4 true = (true, true)
-- the magnitude of the indices is not below the size of `x`
#guard gatherL 3 [4, 0, 2] 4 4 true = (false, false)
-- in bounds, but the indices are not known to be non-negative, or are only known to be below 9
#guard gatherL 3 [4, 0, 2] 5 4 false = (false, true)
#guard gatherL 3 [4, 0, 2] 5 9 true = (false, true)

/-! ### Facts past an assignment (SciLeanAMR gap 21 b)

Under `if g < ptr[0]`, a loop that sums into an accumulator does not assign `g`: what the condition says of `g`
holds after the loop, so the store `y[idx[g]]` after it has the conditions of the one whose index is loaded before the
loop. A fact of a local that the loop assigns is dropped. -/

/-- The index loaded after the loop. -/
def factAfter : Kernel := kernel% [x, idx : int, ptr : int] -> [y] items 4 =>
  for q in [0 : ptr[0]] do
    let g := lid + q * 4
    if g < ptr[0] then
      let mut v : real := 0
      for k in [0 : 2] do
        v := v + x[k]
      y[idx[g]] := v

/-- The index loaded before the loop. -/
def factBefore : Kernel := kernel% [x, idx : int, ptr : int] -> [y] items 4 =>
  for q in [0 : ptr[0]] do
    let g := lid + q * 4
    if g < ptr[0] then
      let i := idx[g]
      let mut v : real := 0
      for k in [0 : 2] do
        v := v + x[k]
      y[i] := v

#guard (conds factAfter true).isSome
-- the same conditions, in another order (the loads of the loop come first)
#guard match conds factAfter true, conds factBefore true with
  | some a, some b => a.isPerm b
  | _, _ => false

/-- `g` changes in the loop: the two sides of the guard say nothing of it after the loop, so its load has no bounds. -/
def factAssigned : Kernel := kernel% [x, idx : int, ptr : int] -> [y] items 4 =>
  for q in [0 : ptr[0]] do
    let mut g := lid + q * 4
    if 0 <= g && g < ptr[0] then
      for k in [0 : 2] do
        g := g + 1000 + k
      y[idx[g]] := x[0]

/-- The same guard, with a loop that leaves `g` alone: it bounds `g` on both sides, and the load has conditions. -/
def factKept : Kernel := kernel% [x, idx : int, ptr : int] -> [y] items 4 =>
  for q in [0 : ptr[0]] do
    let mut g := lid + q * 4
    let mut v : real := 0
    if 0 <= g && g < ptr[0] then
      for k in [0 : 2] do
        v := v + x[k]
      y[idx[g]] := v
      g := g + 1

#guard conds factAssigned true == none
#guard (conds factKept true).isSome

/-! ### `max` and `min` of an evidently larger side keep what the other side says

`max(q, p - 1)` in a loop over `[0, p)` is `p - 1` (`SV.geq`), and it is at least `0` as `q` is: at `p = 0` the loop does
nothing, and the launch needs no `1 ≤ p` for it. -/

/-- The last entry of a row clamped from below, beside a load that is performed. -/
def lastOfRow : ElemKernel .real := kernel% (p : int) [x] =>
  let mut s : real := x[gid]
  for q in [0 : p] do
    s := s + x[max(q, p - 1)]
  return s

#guard conds lastOfRow.toKernel true = some ["groups ≤ size0", "p0 ≥ 0", "p0 ≤ size0", "groups ≤ osize0"]

/-- A neighbour and two selections between `gid` and `m` that take the bounds of different sides (`upperIf`: a bound of
one side where it is at least *some* bound of the other). -/
def twoSides : ElemKernel .real := kernel% (n m : int) [x] =>
  return x[select(gid + 1 < n, gid + 1, 0)] + x[select(gid < 2, gid, m)] + x[select(gid < 2, m, gid)]

/-- The launches of `lastOfRow` and `twoSides` over `groups` cells of `x` of `sx`: the analysis, the brute-force check. -/
def lastL (groups sx : Nat) (p : Int) : Bool × Bool :=
  (lastOfRow.toKernel.inBounds (R := Float32) (p, ()) (rbuf sx, ()) [groups] [groups] [] (lz := true),
    brute lastOfRow.toKernel (R := Float32) (p, ()) (rbuf sx, ()) [groups] [groups] (lz := true))

@[inherit_doc lastL] def twoL (groups sx : Nat) (n m : Int) : Bool × Bool :=
  (twoSides.toKernel.inBounds (R := Float32) (n, m, ()) (rbuf sx, ()) [groups] [groups] [] (lz := true),
    brute twoSides.toKernel (R := Float32) (n, m, ()) (rbuf sx, ()) [groups] [groups] (lz := true))

-- `p = 0`: an empty loop
#guard lastL 1 1 0 = (true, true)
#guard lastL 1 0 0 = (false, false)
-- every launch in bounds with `p ≥ 0` is accepted, and no other
#guard (List.range 5).all fun g => (List.range 9).all fun sx => (List.range 7).all fun p =>
  let r := lastL (g + 1) sx p
  r.1 == r.2
#guard twoL 1 1 1 0 = (true, true)
#guard twoL 1 0 1 0 = (false, false)

/-! ### Clamped neighbour indices: `select`, `min`, `max`

The neighbour of a cell of Lanyon's Euler stage, periodic or clamped to the grid, and Maxwell's neighbour column on a
flat buffer `ez[i * ny + jn]` (`upperIf`, `lowerIf`: a bound of one side and a literal of the other, under a condition
of the launch). -/

/-- The cell two before, periodic (`per = 1`) or clamped, as three scalars. -/
def clampSel : ElemKernel (.vec 3) := kernel% (n per : int) [u] : real[3] =>
  let jm2 := select(per == 1, (gid - 2 + 2 * n) % n, min(max(gid - 2, 0), n - 1))
  return vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])

/-- The clamped cell alone. -/
def clampMinMax : ElemKernel (.vec 3) := kernel% (n : int) [u] : real[3] =>
  let jm2 := min(max(gid - 2, 0), n - 1)
  return vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])

/-- The next column of a grid `nx × ny`, wrapping to `0`, on a flat buffer. -/
def nextColumn : ElemKernel .real := kernel% (ny : int) [ez] : real @[i < _nx, j < _ny] =>
  let jn := select(j + 1 < ny, j + 1, 0)
  return ez[i * ny + jn]

-- `max(gid - 2, 0) ≤ groups - 3` when `groups ≥ 3`, else `≤ groups` (the run without such a bound of `max`,
-- `St.condMax`); `min(…, n - 1) ≥ 0` when `n ≥ 1`
#guard conds clampMinMax.toKernel true = some
  ["3 ≤ groups", "p0 ≥ 0", "1 ≤ p0", "(3 groups ≤ 6 + size0 or 3 p0 ≤ size0)", "groups ≤ osize0",
   "or all of", "p0 ≥ 0", "1 ≤ p0", "(3 + 3 groups ≤ size0 or 3 p0 ≤ size0)", "groups ≤ osize0"]
#guard conds clampSel.toKernel true = some
  ["p1 ≥ 0", "p0 ≥ 0", "2 ≤ 2 p0", "1 ≤ p0", "3 ≤ groups", "(2 + p0 ≤ groups or 2 p0 ≤ 0)",
     "(3 groups ≤ 6 + size0 or 3 p0 ≤ size0)", "groups ≤ osize0",
   "or all of", "p1 ≥ 0", "p0 ≥ 0", "2 ≤ 2 p0", "1 ≤ p0", "(2 ≤ groups + p0 or 3 ≤ 2 p0)",
     "(3 groups + 6 p0 ≤ 6 + size0 or 3 p0 ≤ size0)", "groups ≤ osize0",
   "or all of", "p1 ≥ 0", "p0 ≥ 0", "2 ≤ 2 p0", "1 ≤ p0", "(p0 ≤ 1 + groups or 2 p0 ≤ 3)",
     "(3 + 3 groups ≤ size0 or 3 p0 ≤ size0)", "groups ≤ osize0",
   "or all of", "p1 ≥ 0", "p0 ≥ 0", "2 ≤ 2 p0", "1 ≤ p0", "3 p0 ≤ size0", "groups ≤ osize0"]
-- `jn ≤ ny - 1` when `ny ≥ 1`: the flat index is below `gaxis0_2 ny`; or, without that bound, `jn ≤ gdim1`
#guard conds nextColumn.toKernel true = some
  ["p0 ≥ 0", "1 ≤ p0", "(gaxis0_2 p0 ≤ size0 or 1 + gdim1 + gaxis0_2 p0 ≤ size0 + p0)", "groups ≤ osize0",
   "or all of", "p0 ≥ 0", "1 + gdim1 + gaxis0_2 p0 ≤ size0 + p0", "groups ≤ osize0"]

/-- The previous column, wrapping to `ny - 1` (to `0` on a wall, `w = 1`), on a flat buffer (Maxwell's `exK`). -/
def prevColumn : ElemKernel .real := kernel% (ny w : int) [bz] : real @[i < _nx, j < _ny] =>
  let jp := select(0 < j, j - 1, ny - 1 - (ny - 1) * w)
  return bz[i * ny + jp]

-- `jp ≥ 0` when `(ny - 1)(1 - w) ≥ 0`; `jp ≤ ny - 1` when `ny - 1 ≥ gdim1 - 2` (`upperIfWrap`), or `jp ≤ gdim1 - 2` when
-- `gdim1 - 2 ≥ ny - 1` (the run with the sides exchanged, `St.flip`), or the positive parts (the run without either)
#guard conds prevColumn.toKernel true = some
  ["p0 ≥ 0", "p1 ≥ 0", "1 ≤ p0", "1 + p0 p1 ≤ p0 + p1", "gdim1 ≤ 1 + p0", "gaxis0_2 p0 ≤ size0", "groups ≤ osize0",
   "or all of", "p0 ≥ 0", "p1 ≥ 0", "1 ≤ p0", "1 + p0 p1 ≤ p0 + p1", "1 + p0 ≤ gdim1",
     "gdim1 + gaxis0_2 p0 ≤ 1 + size0 + p0", "groups ≤ osize0",
   "or all of", "p0 ≥ 0", "p1 ≥ 0", "1 ≤ p0", "1 + p0 p1 ≤ p0 + p1", "1 + gdim1 + gaxis0_2 p0 ≤ size0",
     "groups ≤ osize0"]

/-- `prevColumn` on a grid `nx × my` with the parameters `ny`, `w` and a buffer of `se` scalars. -/
def prevColumnL (nx my : Nat) (ny w : Int) (se : Nat) : Bool × Bool :=
  (prevColumn.toKernel.inBounds (R := Float32) (ny, w, ()) (rbuf se, ()) [nx, my] [nx * my] [] (lz := true),
    brute prevColumn.toKernel (R := Float32) (ny, w, ()) (rbuf se, ()) [nx, my] [nx * my] (lz := true))

-- 2240 launches: the test accepts only launches in bounds, 1036 of them
#guard let l := (List.range 4).flatMap fun nx => (List.range 4).flatMap fun my => (ints (-1) 5).flatMap fun ny =>
    (ints 0 2).flatMap fun w => (List.range 14).map fun se => prevColumnL nx my ny w se
  l.length = 2240 && sound l && accepted l = 1036
#guard prevColumnL 3 4 4 1 12 = (true, true)
#guard prevColumnL 3 4 4 0 12 = (true, true)

/-- A selection between the work item and a parameter, `x[select(gid < p, gid, p - 4)]`: its index is at most
`max(groups - 1, p - 4)`, which no single bound of the analysis is; one run takes `p - 4` under `p - 4 ≥ groups - 1`,
the run with the sides exchanged `groups - 1` under the converse (`Kernel.boundsWhen`). -/
def selParam : ElemKernel .real := kernel% (p : int) [x] : real => return x[select(gid < p, gid, p - 4)]

/-- `selParam` over `g` work items with the parameter `p` and a buffer of `sx` scalars. -/
def selParamL (g : Nat) (p : Int) (sx : Nat) : Bool × Bool :=
  (selParam.toKernel.inBounds (R := Float32) (p, ()) (rbuf sx, ()) [g] [g] [] (lz := true),
    brute selParam.toKernel (R := Float32) (p, ()) (rbuf sx, ()) [g] [g] (lz := true))

-- in bounds with `p = 4`, ten work items and ten scalars (the bound `groups` of the positive parts is one too large)
#guard selParamL 10 4 10 = (true, true)
#guard selParamL 10 10 10 = (true, true)
-- `p - 4` is past the end, but the guard never selects it: the analysis does not use the guard (kernels.md, "Open")
#guard selParamL 10 15 10 = (false, true)
-- 1344 launches: the test accepts only launches in bounds, 434 of them (424 before the guard `gid < p` bounded `gid`)
#guard let l := (List.range 8).flatMap fun g => (ints (-2) 14).flatMap fun p => (List.range 12).map fun sx => selParamL g p sx
  l.length = 1344 && sound l && accepted l = 434

/-- `clampSel` over `g` cells with the parameters `n`, `per`, a buffer of `su` scalars and an output of `so` elements. -/
def clampSelL (g : Nat) (n per : Int) (su so : Nat) : Bool × Bool :=
  (clampSel.toKernel.inBounds (R := Float32) (n, per, ()) (rbuf su, ()) [g] [so] [] (lz := true),
    brute clampSel.toKernel (R := Float32) (n, per, ()) (rbuf su, ()) [g] [so] (lz := true))

/-- `nextColumn` on a grid `nx × my` with the parameter `ny` and a buffer of `se` scalars. -/
def nextColumnL (nx my : Nat) (ny : Int) (se : Nat) : Bool × Bool :=
  (nextColumn.toKernel.inBounds (R := Float32) (ny, ()) (rbuf se, ()) [nx, my] [nx * my] [] (lz := true),
    brute nextColumn.toKernel (R := Float32) (ny, ()) (rbuf se, ()) [nx, my] [nx * my] (lz := true))

/-- The launches of `clampSel` and `nextColumn` with small numbers. -/
def clampAll (_ : Unit) : List (Bool × Bool) × List (Bool × Bool) :=
  ((List.range 5).flatMap fun g => (ints (-1) 6).flatMap fun n => (ints 0 2).flatMap fun per =>
      (List.range 16).map fun su => clampSelL g n per su g,
    (List.range 4).flatMap fun nx => (List.range 4).flatMap fun my => (ints (-1) 5).flatMap fun ny =>
      (List.range 14).map fun se => nextColumnL nx my ny se)

-- 960 and 1120 launches, with negative parameters among them: the test accepts only launches in bounds, 340 and 722
#guard let (a, b) := clampAll (); a.length = 960 && b.length = 1120 && sound a && sound b && accepted a = 340 &&
  accepted b = 722
#guard clampSelL 6 6 0 18 6 = (true, true)
#guard clampSelL 6 6 1 18 6 = (true, true)
#guard clampSelL 6 6 1 17 6 = (false, false)
#guard nextColumnL 3 4 4 12 = (true, true)
#guard nextColumnL 3 4 4 11 = (false, false)

/-! ### Quotients and remainders by a literal -/

/-- The coarse cell of a fine one, `x[gid / 2]`. -/
def halfK : ElemKernel .real := kernel% [x] : real => return x[gid / 2]

/-- A vector load at a quotient: three scalars from `3 (gid / 4)`. -/
def quarterVecK : ElemKernel (.vec 3) := kernel% [x] : real[3] => return vload(x, 3, gid / 4)

/-- The block of an entry of a table, `x[t[gid] / M]`. -/
def blockK : ElemKernel .real := kernel% (M : int) [t : int, x] : real => return x[t[gid] / M]

/-- The periodic neighbour at distance 3 on an axis of 8 cells, `x[((gid - 3) % 8 + 8) % 8]`. -/
def wrapK : ElemKernel .real := kernel% [x] : real => return x[((gid - 3) % 8 + 8) % 8]

/-- A remainder of a dividend that a condition of the launch makes non-negative, `x[(p - 3) % 8]`. -/
def remParamK : ElemKernel .real := kernel% (p : int) [x] : real => return x[(p - 3) % 8]

#guard conds halfK.toKernel true = some ["groups ≤ 2 size0", "groups ≤ osize0"]
#guard (conds blockK.toKernel true).isSome
#guard conds wrapK.toKernel true = some ["8 ≤ size0", "groups ≤ osize0"]

/-- `halfK` over `g` work items with a buffer of `sx` scalars. -/
def halfL (g sx : Nat) : Bool × Bool :=
  (halfK.toKernel.inBounds (R := Float32) () (rbuf sx, ()) [g] [g] [] (lz := true),
    brute halfK.toKernel (R := Float32) () (rbuf sx, ()) [g] [g] (lz := true))

/-- `blockK` over `g` work items with the block size `M`, the table `t`, whose elements are known to be at most `mag` in magnitude
and, with `nonneg`, not negative, and a buffer of `sx` scalars. -/
def blockL (g : Nat) (M : Int) (t : List Int) (mag : Nat) (nonneg : Bool) (sx : Nat) : Bool × Bool :=
  (blockK.toKernel.inBounds (R := Float32) (M, ()) (ibuf t, rbuf sx, ()) [g] [g] [mag] [nonneg] (lz := true),
    brute blockK.toKernel (R := Float32) (M, ()) (ibuf t, rbuf sx, ()) [g] [g] (lz := true))

/-- `quarterVecK` over `g` work items with a buffer of `sx` scalars. -/
def quarterVecL (g sx : Nat) : Bool × Bool :=
  (quarterVecK.toKernel.inBounds (R := Float32) () (rbuf sx, ()) [g] [g] [] (lz := true),
    brute quarterVecK.toKernel (R := Float32) () (rbuf sx, ()) [g] [g] (lz := true))

/-- `wrapK` over `g` work items with a buffer of `sx` scalars. -/
def wrapL (g sx : Nat) : Bool × Bool :=
  (wrapK.toKernel.inBounds (R := Float32) () (rbuf sx, ()) [g] [g] [] (lz := true),
    brute wrapK.toKernel (R := Float32) () (rbuf sx, ()) [g] [g] (lz := true))

/-- `remParamK` over `g` work items with the parameter `p` and a buffer of `sx` scalars. -/
def remParamL (g : Nat) (p : Int) (sx : Nat) : Bool × Bool :=
  (remParamK.toKernel.inBounds (R := Float32) (p, ()) (rbuf sx, ()) [g] [g] [] (lz := true),
    brute remParamK.toKernel (R := Float32) (p, ()) (rbuf sx, ()) [g] [g] (lz := true))

-- a launch of a quotient by a literal is accepted exactly when it is in bounds
#guard agree ((List.range 12).flatMap fun g => (List.range 9).map fun sx => halfL g sx)
#guard halfL 11 6 = (true, true)
-- a quotient of a table entry by a parameter: sound for blocks of `-1` to `5` over tables with and without a negative entry
#guard let l := (List.range 5).flatMap fun g => (ints (-1) 7).flatMap fun M => (List.range 12).flatMap fun sx =>
    [blockL g M [9, 0, 4, 7] 9 true sx, blockL g M [9, 0, 4, 7] 9 false sx, blockL g M [3, -1, 2, 0] 3 false sx]
  sound l && accepted l > 0
#guard blockL 4 1 [9, 0, 4, 7] 9 true 10 = (true, true)
#guard blockL 4 1 [9, 0, 4, 7] 9 true 9 = (false, false)
#guard blockL 5 1 [9, 0, 4, 7] 9 true 10 = (false, false)
-- three scalars per quotient: sound, and up to two elements of the buffer more than needed are asked
#guard sound ((List.range 14).flatMap fun g => (List.range 14).map fun sx => quarterVecL g sx)
#guard quarterVecL 12 9 = (false, true)
#guard quarterVecL 12 11 = (true, true)
-- the wrapped index: exact from 8 groups on, else the whole axis is asked
#guard let l := (List.range 12).flatMap fun g => (List.range 11).map fun sx => wrapL g sx; sound l && accepted l = 36
#guard wrapL 8 8 = (true, true)
#guard wrapL 8 7 = (false, false)
#guard let l := (List.range 3).flatMap fun g => (ints (-2) 14).flatMap fun p => (List.range 10).map fun sx => remParamL g p sx
  sound l && accepted l > 0

/-! ### A subterm that occurs often asks its conditions once

`copies n` is a sum of `2 ^ n` copies of `(p₀ - p₁) / 2`. The analysis visits each copy, and the state has the 5 different conditions
(`InBounds.St.need`), not one per copy: `St.ask` walks over the list at every occurrence of a parameter. -/

abbrev copiesSig : Sig := { params := [Ty.int, Ty.int], bufs := [Ty.real] }

def copies : Nat → Expr copiesSig [] .int
  | 0 => .ibin .div (.ibin .sub (.param .here) (.param (.there .here))) (.litInt 2)
  | n + 1 => .ibin .add (copies n) (copies n)

def copiesK (n : Nat) : ElemKernel .real := { sig := copiesSig, body := .ret (.load .here (copies n)) }

#guard ((copiesK 6).toKernel.boundsState true true false).conds.length = 5
#guard ((copiesK 6).toKernel.boundsState true true false).conds.eraseDups.length = 5

end NumLean.Tests.KernelLang.MachineInBounds
