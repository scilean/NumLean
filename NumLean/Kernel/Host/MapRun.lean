module

public import NumLean.Kernel.Host.MapSteps
public import NumLean.Kernel.MapExpr.Basic

/-!
# Element-wise maps of any tree by the compiled steps

The tree of a map (`MapExpr`) is data of a call: the `compile_map` tactic finds it where the map is written, and
`TensorKernelOps` receives it as a value, so no kernel compiled for that tree can exist. This module runs **any**
tree with one compiled library, the 62 steps of `Lib/MapStep.lean` (one operation of the IR on operands that are
entries of buffers at offsets, or a scalar; `Host.MapSteps`), over **chunks** of the tensor, so that the values
between two operations stay in the cache:

* `MapRun.compile t`: the tree as a `MapRun.Node`, the input `x` (and `y` of a zip), the subtrees without an input
  as scalars (`MapRun.Node.sc`, evaluated with the parameters at the call), the operations of `RUn` and `RBin`;
* `MapRun.evalOp`: a node at the entries of one chunk, **one launch of a step per operation**: its value is an
  operand (`MapRun.Opnd`): the input itself, a scalar, or a register (a tensor of the chunk length, taken from a
  pool and given back when it is read). An operation whose operand is a register stores into it in place;
* `MapRun.runRoot`: the last operation, stored into the tensor itself at the chunk (in place; the input `x` is
  then the entry stored to, `MapStep.Src.d`);
* `MapRun.loop`, `Host.mapRange nd params xs ys x0 y0 N C`: **the entries `x0, …, x0 + N - 1` of `xs` replaced by
  the tree at them** (and at `ys[y0 + j]`), chunk after chunk of `C` entries.

Every value of a step is the operation of the IR on the same values in the same order as the tree, so **the
result is the tree at the entries, in every model** (`Host.MapRun.Lemmas.getElem_mapRange`,
`Host/MapRunLemmas.lean`), with no rounding law: the exact law of `TensorKernelOps` when the tree computes `f`.
`MapRun.rootOk`: the trees whose root `runRoot` stores (not an input `y`, not a constant).

The dispatch that makes this the code of `TensorKernelOps` at `Float32` and `Float64` is in
`Host/MapAuto.lean`. There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor

namespace MapRun

variable {R : Type} {nv np : Nat}

/-- The tree has no input: it is a constant of the parameters. -/
def closed : MapExpr R nv np → Bool
  | .var _ => false
  | .param _ | .lit _ => true
  | .add a b | .sub a b | .mul a b | .div a b | .min a b | .max a b => closed a && closed b
  | .neg a | .abs a | .sqrt a | .exp a | .log a | .sin a | .cos a => closed a

/-- **The tree of a map as the library runs it**: the input `x` (the input `0`), the input `y` (any other), a
subtree without an input (a scalar), the operations. -/
inductive Node (R : Type) (nv np : Nat) where
  /-- The input `0`, the entry of the tensor that is updated. -/
  | x
  /-- The input `1` of a zip. -/
  | y
  /-- A subtree without an input. -/
  | sc (t : MapExpr R nv np)
  /-- A unary operation. -/
  | un (op : RUn) (a : Node R nv np)
  /-- A binary operation. -/
  | bin (op : RBin) (a b : Node R nv np)

/-- **The node of a tree.** -/
def compile : MapExpr R nv np → Node R nv np
  | t@(.var i) => if closed t then .sc t else if i.val = 0 then .x else .y
  | t@(.param _) | t@(.lit _) => .sc t
  | t@(.add a b) => if closed t then .sc t else .bin .add (compile a) (compile b)
  | t@(.sub a b) => if closed t then .sc t else .bin .sub (compile a) (compile b)
  | t@(.mul a b) => if closed t then .sc t else .bin .mul (compile a) (compile b)
  | t@(.div a b) => if closed t then .sc t else .bin .div (compile a) (compile b)
  | t@(.min a b) => if closed t then .sc t else .bin .min (compile a) (compile b)
  | t@(.max a b) => if closed t then .sc t else .bin .max (compile a) (compile b)
  | t@(.neg a) => if closed t then .sc t else .un .neg (compile a)
  | t@(.abs a) => if closed t then .sc t else .un .abs (compile a)
  | t@(.sqrt a) => if closed t then .sc t else .un .sqrt (compile a)
  | t@(.exp a) => if closed t then .sc t else .un .exp (compile a)
  | t@(.log a) => if closed t then .sc t else .un .log (compile a)
  | t@(.sin a) => if closed t then .sc t else .un .sin (compile a)
  | t@(.cos a) => if closed t then .sc t else .un .cos (compile a)

/-- The node reads an input. -/
def Node.hasIn : Node R nv np → Bool
  | .x | .y => true
  | .sc _ => false
  | .un _ a => a.hasIn
  | .bin _ a b => a.hasIn || b.hasIn

/-- **The trees whose root `runRoot` stores**: the root reads an input and is not the input `y` (a copy) and not a
scalar (a fill). -/
def Node.rootOk : Node R nv np → Bool
  | .x => true
  | .y | .sc _ => false
  | .un _ a => a.hasIn
  | .bin _ a b => a.hasIn || b.hasIn

/-- The node is the input `x`. -/
def Node.isX : Node R nv np → Bool
  | .x => true
  | _ => false

/-- The node reads the input `x`. -/
def Node.hasX : Node R nv np → Bool
  | .x => true
  | .y | .sc _ => false
  | .un _ a => a.hasX
  | .bin _ a b => a.hasX || b.hasX

/-- **The node can be computed in the chunk of `xs` itself** (no register for the path to `x`): the input `x`, an
operation of such a node, an operation of such a node and a node that does not read `x`, or `x` with itself. Every
operation on the path from the root to `x` is a step in place on `xs` that reads the entry it stores to. -/
def Node.spine : Node R nv np → Bool
  | .x => true
  | .y | .sc _ => false
  | .un _ a => a.spine
  | .bin _ a b => (a.isX && b.isX) || (a.spine && !b.hasX) || (!a.hasX && b.spine)

/-- **The trees that `runChunk` computes**: a spine (`Node.spine`), or a root that stores (`Node.rootOk`). -/
def Node.runs (nd : Node R nv np) : Bool := nd.spine || nd.rootOk

/-- The node has an operation that calls the C library (`exp`, `log`, `sin`, `cos`). -/
def Node.hasLib : Node R nv np → Bool
  | .x | .y | .sc _ => false
  | .un op a => (op == .exp || op == .log || op == .sin || op == .cos) || a.hasLib
  | .bin _ a b => a.hasLib || b.hasLib

/-- The number of operations of the node (a scalar counts none). -/
def Node.ops : Node R nv np → Nat
  | .x | .y | .sc _ => 0
  | .un _ a => a.ops + 1
  | .bin _ a b => a.ops + b.ops + 1

variable [ROps R]

/-- **The value of a node** at the inputs `vx`, `vy`, with the parameters. -/
def Node.eval (params : Fin np → R) (vx vy : R) : Node R nv np → R
  | .x => vx
  | .y => vy
  | .sc t => t.eval (fun _ => 0) params
  | .un op a => op.eval (a.eval params vx vy)
  | .bin op a b => op.eval (a.eval params vx vy) (b.eval params vx vy)

/-! ### Operands and steps -/

/-- **The value of a node at the entries of a chunk**: an input (read at its offset), a scalar, or a register (a
tensor `T` of the chunk length). -/
inductive Opnd (R : Type) (T : Type) where
  /-- The input `x` at the chunk. -/
  | x
  /-- The input `y` at the chunk. -/
  | y
  /-- A scalar. -/
  | sc (v : R)
  /-- A register. -/
  | reg (t : T)

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The entry `p` of a tensor as a launch reads it (`BufView.read`: zero outside the tensor). -/
def rd {q : Nat} (X : R^[q]) (p : Int) : R := (AnyBuf.ofTensor X).view.read p

/-- **The value of an operand at the entry `g` of a chunk** that starts at `ox` in `xs` and at `oy` in `ys`. -/
def Opnd.val {n k C : Nat} (xs : R^[n]) (ys : R^[k]) (ox oy : Int) (g : Nat) : Opnd R (R^[C]) → R
  | .x => rd xs (ox + g)
  | .y => rd ys (oy + g)
  | .sc v => v
  | .reg T => rd T g

/-- The empty tensor that a step is given for a buffer it does not read. -/
def noBuf : R^[0] := Tensor.replicate 0

/-- A register from the pool, or a new one when the pool is empty. -/
@[inline] def take {C : Nat} (pool : List (R^[C])) : R^[C] × List (R^[C]) :=
  match pool with
  | T :: p => (T, p)
  | [] => (Tensor.replicate 0, [])

variable [MapSteps R]

/-- The step `op` of two operands, the pair of operands number `f` of `MapStep.binForms`. -/
@[inline] def binStep (op : RBin) (f : Nat) (od oa ob : Int) (s : R) {m n k : Nat} (D : R^[m]) (A : R^[n])
    (B : R^[k]) (e : Nat) : R^[m] :=
  MapSteps.step (Rt := Rt) (MapStep.binIdx op * 8 + f) od oa ob s D A B e

/-- The step `op` of one operand, the operand number `f` of `MapStep.unForms`. -/
@[inline] def unStep (op : RUn) (f : Nat) (od oa ob : Int) (s : R) {m n k : Nat} (D : R^[m]) (A : R^[n])
    (B : R^[k]) (e : Nat) : R^[m] :=
  MapSteps.step (Rt := Rt) (48 + MapStep.unIdx op * 2 + f) od oa ob s D A B e

section Chunk

variable {n k C : Nat} (xs : R^[n]) (ys : R^[k]) (ox oy : Int) (c : Nat)

/-- **A binary operation of two operands into a register** at the chunk (see the module documentation). -/
def binOp (op : RBin) (l r : Opnd R (R^[C])) (pool : List (R^[C])) : Opnd R (R^[C]) × List (R^[C]) :=
  match l, r with
  | .sc u, .sc v => (.sc (op.eval u v), pool)
  | .reg T, .reg U => (.reg (binStep op 0 0 0 0 0 T U noBuf c), U :: pool)
  | .reg T, .x => (.reg (binStep op 0 0 ox 0 0 T xs noBuf c), pool)
  | .reg T, .y => (.reg (binStep op 0 0 oy 0 0 T ys noBuf c), pool)
  | .reg T, .sc v => (.reg (binStep op 2 0 0 0 v T noBuf noBuf c), pool)
  | .x, .reg U => (.reg (binStep op 1 0 ox 0 0 U xs noBuf c), pool)
  | .y, .reg U => (.reg (binStep op 1 0 oy 0 0 U ys noBuf c), pool)
  | .sc v, .reg U => (.reg (binStep op 3 0 0 0 v U noBuf noBuf c), pool)
  | .x, .x => let (T, p) := take pool; (.reg (binStep op 4 0 ox ox 0 T xs xs c), p)
  | .x, .y => let (T, p) := take pool; (.reg (binStep op 4 0 ox oy 0 T xs ys c), p)
  | .y, .x => let (T, p) := take pool; (.reg (binStep op 4 0 oy ox 0 T ys xs c), p)
  | .y, .y => let (T, p) := take pool; (.reg (binStep op 4 0 oy oy 0 T ys ys c), p)
  | .x, .sc v => let (T, p) := take pool; (.reg (binStep op 5 0 ox 0 v T xs noBuf c), p)
  | .y, .sc v => let (T, p) := take pool; (.reg (binStep op 5 0 oy 0 v T ys noBuf c), p)
  | .sc v, .x => let (T, p) := take pool; (.reg (binStep op 6 0 ox 0 v T xs noBuf c), p)
  | .sc v, .y => let (T, p) := take pool; (.reg (binStep op 6 0 oy 0 v T ys noBuf c), p)

/-- **A unary operation of an operand into a register** at the chunk. -/
def unOp (op : RUn) (a : Opnd R (R^[C])) (pool : List (R^[C])) : Opnd R (R^[C]) × List (R^[C]) :=
  match a with
  | .sc v => (.sc (op.eval v), pool)
  | .reg T => (.reg (unStep op 0 0 0 0 0 T noBuf noBuf c), pool)
  | .x => let (T, p) := take pool; (.reg (unStep op 1 0 ox 0 0 T xs noBuf c), p)
  | .y => let (T, p) := take pool; (.reg (unStep op 1 0 oy 0 0 T ys noBuf c), p)

/-- **A node at the entries of the chunk**: its operand, one step per operation. -/
def evalOp (params : Fin np → R) : Node R nv np → List (R^[C]) → Opnd R (R^[C]) × List (R^[C])
  | .x, pool => (.x, pool)
  | .y, pool => (.y, pool)
  | .sc t, pool => (.sc (t.eval (fun _ => 0) params), pool)
  | .un op a, pool =>
    let (va, pool) := evalOp params a pool
    unOp xs ys ox oy c op va pool
  | .bin op a b, pool =>
    let (va, pool) := evalOp params a pool
    let (vb, pool) := evalOp params b pool
    binOp xs ys ox oy c op va vb pool

/-- **The last operation, of two operands, stored into the chunk of `xs`** (the input `x` is the entry stored to).
Two scalars are not stored (`Node.rootOk`). -/
def rootBin (op : RBin) (l r : Opnd R (R^[C])) (pool : List (R^[C])) : R^[n] × List (R^[C]) :=
  match l, r with
  | .sc _, .sc _ => (xs, pool)
  | .x, .x => (binStep op 7 ox 0 0 0 xs noBuf noBuf c, pool)
  | .x, .y => (binStep op 0 ox oy 0 0 xs ys noBuf c, pool)
  | .x, .reg U => (binStep op 0 ox 0 0 0 xs U noBuf c, U :: pool)
  | .y, .x => (binStep op 1 ox oy 0 0 xs ys noBuf c, pool)
  | .reg T, .x => (binStep op 1 ox 0 0 0 xs T noBuf c, T :: pool)
  | .x, .sc v => (binStep op 2 ox 0 0 v xs noBuf noBuf c, pool)
  | .sc v, .x => (binStep op 3 ox 0 0 v xs noBuf noBuf c, pool)
  | .y, .y => (binStep op 4 ox oy oy 0 xs ys ys c, pool)
  | .y, .reg U => (binStep op 4 ox oy 0 0 xs ys U c, U :: pool)
  | .reg T, .y => (binStep op 4 ox 0 oy 0 xs T ys c, T :: pool)
  | .reg T, .reg U => (binStep op 4 ox 0 0 0 xs T U c, T :: U :: pool)
  | .y, .sc v => (binStep op 5 ox oy 0 v xs ys noBuf c, pool)
  | .reg T, .sc v => (binStep op 5 ox 0 0 v xs T noBuf c, T :: pool)
  | .sc v, .y => (binStep op 6 ox oy 0 v xs ys noBuf c, pool)
  | .sc v, .reg U => (binStep op 6 ox 0 0 v xs U noBuf c, U :: pool)

/-- **The last operation, of one operand, stored into the chunk of `xs`.** A scalar is not stored. -/
def rootUn (op : RUn) (a : Opnd R (R^[C])) (pool : List (R^[C])) : R^[n] × List (R^[C]) :=
  match a with
  | .sc _ => (xs, pool)
  | .x => (unStep op 0 ox 0 0 0 xs noBuf noBuf c, pool)
  | .y => (unStep op 1 ox oy 0 0 xs ys noBuf c, pool)
  | .reg T => (unStep op 1 ox 0 0 0 xs T noBuf c, T :: pool)

/-- **The node stored into the chunk of `xs`**: the entries `ox, …, ox + c - 1` of `xs` replaced by the node at
them (and at the entries `oy, …` of `ys`), for a node with `Node.rootOk`. -/
def runRoot (params : Fin np → R) (nd : Node R nv np) (pool : List (R^[C])) : R^[n] × List (R^[C]) :=
  match nd with
  | .x | .y | .sc _ => (xs, pool)
  | .un op a =>
    let (va, pool) := evalOp xs ys ox oy c params a pool
    rootUn xs ys ox oy c op va pool
  | .bin op a b =>
    let (va, pool) := evalOp xs ys ox oy c params a pool
    let (vb, pool) := evalOp xs ys ox oy c params b pool
    rootBin xs ys ox oy c op va vb pool

/-- **The node computed in the chunk of `xs` itself**, for a node with `Node.spine`: the operations on the path to
`x` are steps in place on `xs` (the operand `x` of `rootUn`, `rootBin` is the entry stored to), the other operands
are computed first into registers (they do not read `x`). -/
def runSpine (params : Fin np → R) : Node R nv np → R^[n] → List (R^[C]) → R^[n] × List (R^[C])
  | .x, xs, pool => (xs, pool)
  | .y, xs, pool | .sc _, xs, pool => (xs, pool)
  | .un op a, xs, pool =>
    let (xs, pool) := runSpine params a xs pool
    rootUn xs ys ox oy c op .x pool
  | .bin op a b, xs, pool =>
    if a.isX && b.isX then rootBin xs ys ox oy c op .x .x pool
    else if a.spine && !b.hasX then
      let (vb, pool) := evalOp xs ys ox oy c params b pool
      let (xs, pool) := runSpine params a xs pool
      rootBin xs ys ox oy c op .x vb pool
    else if !a.hasX && b.spine then
      let (va, pool) := evalOp xs ys ox oy c params a pool
      let (xs, pool) := runSpine params b xs pool
      rootBin xs ys ox oy c op va .x pool
    else (xs, pool)

/-- **The node at the chunk**: in `xs` itself for a spine (`runSpine`), by registers and the last operation
otherwise (`runRoot`). -/
def runChunk (params : Fin np → R) (nd : Node R nv np) (pool : List (R^[C])) : R^[n] × List (R^[C]) :=
  if nd.spine then runSpine ys ox oy c params nd xs pool else runRoot xs ys ox oy c params nd pool

end Chunk

/-- **The chunks**: from the entry `x0 + o` of `xs` (and `y0 + o` of `ys`) on, `fuel` chunks of `C` entries (the
last one shorter), up to `N` entries. -/
def loop (params : Fin np → R) (nd : Node R nv np) {n k C : Nat} (ys : R^[k]) (x0 y0 N : Nat) :
    Nat → Nat → R^[n] → List (R^[C]) → R^[n]
  | 0, _, xs, _ => xs
  | fuel + 1, o, xs, pool =>
    if o < N then
      let (xs, pool) := runChunk xs ys ((x0 + o : Nat) : Int) ((y0 + o : Nat) : Int) (min C (N - o)) params nd pool
      loop params nd ys x0 y0 N fuel (o + C) xs pool
    else xs

end MapRun

open MapRun in
/-- **The entries `x0, …, x0 + N - 1` of `xs` replaced by the node at them** (and at the entries `y0, …` of `ys`),
by the compiled steps over chunks of `C` entries (`C = 0` is taken as `1`), in place when `xs` is not shared. For a
node with `Node.rootOk` (`Host.MapRun.Lemmas.getElem_mapRange`). -/
@[specialize] def mapRange {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [MapSteps R] {nv np : Nat} (params : Fin np → R)
    (nd : Node R nv np) {n k : Nat} (xs : R^[n]) (ys : R^[k]) (x0 y0 N C : Nat) : R^[n] :=
  let C := max 1 (min C N)
  loop (C := C) params nd ys x0 y0 N ((N + C - 1) / C) 0 xs []

/-- **`mapRange` compiled once per scalar**: a call site of a map (`Host/MapAuto.lean`) calls `MapRunner.run`, which
is `mapRange` (`run_eq`) compiled in the library, at the scalar, so that a module that maps does not compile the
steps again (and runs them compiled under `#eval`). -/
class MapRunner (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [ROps R] [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [MapSteps R] where
  /-- `mapRange`. -/
  run : {nv np : Nat} → (Fin np → R) → MapRun.Node R nv np → {n k : Nat} → R^[n] → R^[k] → Nat → Nat → Nat →
    Nat → R^[n]
  /-- `run` is `mapRange`. -/
  run_eq : ∀ {nv np : Nat} (params : Fin np → R) (nd : MapRun.Node R nv np) {n k : Nat} (xs : R^[n]) (ys : R^[k])
    (x0 y0 N C : Nat), run params nd xs ys x0 y0 N C = mapRange params nd xs ys x0 y0 N C

/-- `mapRange` at `Float32`, compiled here. -/
@[noinline] def mapRange32 {nv np : Nat} (params : Fin np → Float32) (nd : MapRun.Node Float32 nv np) {n k : Nat}
    (xs : Float32^[n]) (ys : Float32^[k]) (x0 y0 N C : Nat) : Float32^[n] :=
  mapRange params nd xs ys x0 y0 N C

/-- `mapRange` at `Float64`, compiled here. -/
@[noinline] def mapRange64 {nv np : Nat} (params : Fin np → Float64) (nd : MapRun.Node Float64 nv np) {n k : Nat}
    (xs : Float64^[n]) (ys : Float64^[k]) (x0 y0 N C : Nat) : Float64^[n] :=
  mapRange params nd xs ys x0 y0 N C

/-- `mapRange32`. -/
instance instMapRunnerFloat32 : MapRunner Float32 := ⟨mapRange32, fun _ _ _ _ _ _ _ _ _ _ => rfl⟩

/-- `mapRange64`. -/
instance instMapRunnerFloat64 : MapRunner Float64 := ⟨mapRange64, fun _ _ _ _ _ _ _ _ _ _ => rfl⟩

end NumLean.KernelLang.Host
