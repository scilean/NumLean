/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Ty

/-!
# Primitives: the functions a kernel calls that the language does not define

* `LibOp args ret`: the closed set of operations of NumLean's library that a backend prints, with their meaning
  (`LibOp.spec`), the text of their call (`LibOp.tag`) and the precondition of that text (`LibOp.Pre`). The
  operations on unsigned integers and on small arrays of integers they are made of are `UBin`, `UCmp`, `IVBin`,
  `icomp`, `isetc`.
* `Prim args ret`: a primitive: a name, a meaning in every model, optionally a precondition, a range rule, and
  the library operation it is (`Prim.ofLib`), if any.
* `litNatVal`: the value of a natural literal in a model (the meaning of `Expr.litNat`).

There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-! ### Primitives

A primitive is a function that a kernel calls and that the IR does not define: its meaning is a Lean function,
and a backend prints its call. **A backend prints only the primitives of NumLean's library**, the closed set
`LibOp`: the code generator takes the text of a call from `LibOp.tag`, and a primitive that is one of them carries
the proof that its meaning is that operation's (`Prim.lib_spec`). A primitive made by a user (`lib := none`) has a
meaning and no text: a kernel that calls it runs the semantics (`Kernel.codegenIssues` names it, and
the host runs such a kernel by the interpreter). So no text a user writes reaches compiled code.

**A primitive may have a precondition** (`Prim.pre?`, a predicate on the argument values in every model): the
meaning stays total (`Expr.eval` is `f.spec` for every argument), and what depends on the precondition is the
range rule (`Prim.range_sound`) and the text of the library operation (`LibOp.Pre`, `Prim.lib_pre`). A launch of
compiled code needs a proof that every call of the launch satisfies its precondition (`Kernel.CallsPre`,
`Machine/CallsPre.lean`). -/

/-- The value of the small array of integers `v` at the component `k` (row-major), `0` out of bounds. -/
def icomp {r : Rank} {s : Shape r} (v : SmallTensor Int s) (k : Int) : Int :=
  if h : 0 ≤ k ∧ k.toNat < s.numel then v.getFlat ⟨k.toNat, h.2⟩ else 0

/-- `v` with component `k` replaced by `x`; `v` when `k` is out of bounds. -/
def isetc {r : Rank} {s : Shape r} (v : SmallTensor Int s) (k : Int) (x : Int) : SmallTensor Int s :=
  if 0 ≤ k ∧ k.toNat < s.numel then SmallTensor.ofFlat fun j => if j.val = k.toNat then x else v.getFlat j
  else v

/-- The natural literal `n` in the model: `0` and `1` are the model's `0` and `1` (so they are the `0` and `1` of
NumLean's definitions in every model, by definition), the others are the casts `(n : R)`. -/
def litNatVal {R : Type} [ROps R] : Nat → R
  | 0 => 0
  | 1 => 1
  | n + 2 => ((n + 2 : Nat) : R)

/-- The binary operations of unsigned integers, modulo the width. -/
inductive UBin where
  | add | sub | mul | div | mod | and | or | xor | shl | shr
  deriving DecidableEq, Repr

/-- A binary operation on `UInt32`. -/
def UBin.eval32 : UBin → UInt32 → UInt32 → UInt32
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .div, a, b => a / b
  | .mod, a, b => a % b
  | .and, a, b => a &&& b
  | .or, a, b => a ||| b
  | .xor, a, b => a ^^^ b
  | .shl, a, b => a <<< b
  | .shr, a, b => a >>> b

/-- A binary operation on `UInt64`. -/
def UBin.eval64 : UBin → UInt64 → UInt64 → UInt64
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .div, a, b => a / b
  | .mod, a, b => a % b
  | .and, a, b => a &&& b
  | .or, a, b => a ||| b
  | .xor, a, b => a ^^^ b
  | .shl, a, b => a <<< b
  | .shr, a, b => a >>> b

/-- The C text of a binary operation of unsigned integers of 32 bits (`false`) or 64 bits (`true`). -/
def UBin.tag : UBin → Bool → String
  | .add, _ => "({0} + {1})"
  | .sub, _ => "({0} - {1})"
  | .mul, _ => "({0} * {1})"
  | .div, _ => "(({1}) == 0 ? ({1}) : ({0}) / ({1}))"
  | .mod, _ => "(({1}) == 0 ? ({0}) : ({0}) % ({1}))"
  | .and, _ => "({0} & {1})"
  | .or, _ => "({0} | {1})"
  | .xor, _ => "({0} ^ {1})"
  | .shl, false => "({0} << (({1}) & 31u))"
  | .shl, true => "({0} << (({1}) & 63ul))"
  | .shr, false => "({0} >> (({1}) & 31u))"
  | .shr, true => "({0} >> (({1}) & 63ul))"

/-- The comparisons of unsigned integers. -/
inductive UCmp where
  | lt | le | eq | ne
  deriving DecidableEq, Repr

/-- A comparison of `UInt32`. -/
def UCmp.eval32 : UCmp → UInt32 → UInt32 → Bool
  | .lt, a, b => decide (a < b)
  | .le, a, b => decide (a ≤ b)
  | .eq, a, b => a == b
  | .ne, a, b => a != b

/-- A comparison of `UInt64`. -/
def UCmp.eval64 : UCmp → UInt64 → UInt64 → Bool
  | .lt, a, b => decide (a < b)
  | .le, a, b => decide (a ≤ b)
  | .eq, a, b => a == b
  | .ne, a, b => a != b

/-- The C text of a comparison of unsigned integers. -/
def UCmp.tag : UCmp → String
  | .lt => "({0} < {1})"
  | .le => "({0} <= {1})"
  | .eq => "({0} == {1})"
  | .ne => "({0} != {1})"

/-- The componentwise operations of small arrays of integers. -/
inductive IVBin where
  | add | sub | mul
  deriving DecidableEq, Repr

/-- A componentwise operation on one component. -/
def IVBin.eval : IVBin → Int → Int → Int
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b

/-- The C text of a componentwise operation (on the component being computed, in the unsigned type). -/
def IVBin.tag : IVBin → String
  | .add => "(I)((U)({0@}) + (U)({1@}))"
  | .sub => "(I)((U)({0@}) - (U)({1@}))"
  | .mul => "(I)((U)({0@}) * (U)({1@}))"

/-- **The primitives that a backend prints**: the closed set of NumLean's library (`Lib/Prim.lean`,
`Lib/UInt.lean`, `Lib/IVec.lean`, the literals `Expr.ulit` and `Expr.izero`). Each has a meaning (`LibOp.spec`) and
a text (`LibOp.tag`, a template of `Codegen.primC`), and the text of every one of them is trusted to compute its
meaning (the trusted base of the code generator, `Codegen/Lower.lean`). -/
inductive LibOp : List Ty → Ty → Type where
  /-- `ROps.fma a x y`. -/
  | fma : LibOp [.real, .real, .real] .real
  /-- `ROps.tanh x`. -/
  | tanh : LibOp [.real] .real
  /-- `ROps.isNaN x`: `x != x` (IEEE comparisons; no header needed). -/
  | isNaN : LibOp [.real] .bool
  /-- `ROps.isInf x`: `x - x` is `NaN` and `x` is not (an infinity minus itself is `NaN`). -/
  | isInf : LibOp [.real] .bool
  /-- A binary operation of unsigned integers. -/
  | ubin (op : UBin) (b : Bool) : LibOp [.uint b, .uint b] (.uint b)
  /-- A comparison of unsigned integers. -/
  | ucmp (op : UCmp) (b : Bool) : LibOp [.uint b, .uint b] .bool
  /-- The integer modulo `2 ^ 32`. -/
  | u32 : LibOp [.int] (.uint false)
  /-- The integer modulo `2 ^ 64`. -/
  | u64 : LibOp [.int] (.uint true)
  /-- The unsigned integer as an integer. -/
  | toInt (b : Bool) : LibOp [.uint b] .int
  /-- The unsigned integer as a real. -/
  | ureal (b : Bool) : LibOp [.uint b] .real
  /-- A `u32` as a `u64`. -/
  | widen : LibOp [.uint false] (.uint true)
  /-- A `u64` modulo `2 ^ 32`. -/
  | narrow : LibOp [.uint true] (.uint false)
  /-- The unsigned literal `n` modulo the width. -/
  | ulit (b : Bool) (n : Nat) : LibOp [] (.uint b)
  /-- The component `k` of a small array of integers. -/
  | igetAt {r : Rank} (s : Shape r) (k : Nat) : LibOp [.iarr s] .int
  /-- The component at a computed index. -/
  | iget {r : Rank} (s : Shape r) : LibOp [.iarr s, .int] .int
  /-- The array with the component `k` replaced. -/
  | isetAt {r : Rank} (s : Shape r) (k : Nat) : LibOp [.iarr s, .int] (.iarr s)
  /-- The array with the component at a computed index replaced. -/
  | iset {r : Rank} (s : Shape r) : LibOp [.iarr s, .int, .int] (.iarr s)
  /-- A componentwise operation. -/
  | ibin (op : IVBin) {r : Rank} (s : Shape r) : LibOp [.iarr s, .iarr s] (.iarr s)
  /-- The array of zeros. -/
  | izero {r : Rank} (s : Shape r) : LibOp [] (.iarr s)
  /-- `ROps.floorInt x` for a finite `x` with `0 ≤ ⌊x⌋ < 2^31`: a truncating conversion to `int` (`LibOp.Pre`). -/
  | truncI32 : LibOp [.real] .int
  /-- `ROps.floorInt x` for a finite `x` with `-2^31 ≤ ⌊x⌋ < 2^31`: a truncating conversion to `int` and a
  correction by one for a negative non-integer (`LibOp.Pre`). -/
  | floorI32 : LibOp [.real] .int

/-- **The meaning of a library primitive**, in every model. -/
def LibOp.spec : {args : List Ty} → {ret : Ty} → LibOp args ret → {R : Type} → [ROps R] →
    {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] → Env R args → ret.denote R
  | _, _, .fma, _, _, _, _, xs => ROps.fma xs.1 xs.2.1 xs.2.2.1
  | _, _, .tanh, _, _, _, _, xs => ROps.tanh xs.1
  | _, _, .isNaN, _, _, _, _, xs => ROps.isNaN xs.1
  | _, _, .isInf, _, _, _, _, xs => ROps.isInf xs.1
  | _, _, .ubin op false, _, _, _, _, xs => op.eval32 xs.1 xs.2.1
  | _, _, .ubin op true, _, _, _, _, xs => op.eval64 xs.1 xs.2.1
  | _, _, .ucmp op false, _, _, _, _, xs => op.eval32 xs.1 xs.2.1
  | _, _, .ucmp op true, _, _, _, _, xs => op.eval64 xs.1 xs.2.1
  | _, _, .u32, _, _, _, _, xs => UInt32.ofNat ((xs.1 : Int) % 4294967296).toNat
  | _, _, .u64, _, _, _, _, xs => UInt64.ofNat ((xs.1 : Int) % 18446744073709551616).toNat
  | _, _, .toInt false, _, _, _, _, xs => ((xs.1 : UInt32).toNat : Int)
  | _, _, .toInt true, _, _, _, _, xs => ((xs.1 : UInt64).toNat : Int)
  | _, _, .ureal false, _, _, _, _, xs => litNatVal (xs.1 : UInt32).toNat
  | _, _, .ureal true, _, _, _, _, xs => litNatVal (xs.1 : UInt64).toNat
  | _, _, .widen, _, _, _, _, xs => (xs.1 : UInt32).toUInt64
  | _, _, .narrow, _, _, _, _, xs => (xs.1 : UInt64).toUInt32
  | _, _, .ulit false n, _, _, _, _, _ => UInt32.ofNat n
  | _, _, .ulit true n, _, _, _, _, _ => UInt64.ofNat n
  | _, _, .igetAt _ k, _, _, _, _, xs => icomp xs.1 (k : Int)
  | _, _, .iget _, _, _, _, _, xs => icomp xs.1 xs.2.1
  | _, _, .isetAt _ k, _, _, _, _, xs => isetc xs.1 (k : Int) xs.2.1
  | _, _, .iset _, _, _, _, _, xs => isetc xs.1 xs.2.1 xs.2.2.1
  | _, _, .ibin op _, _, _, _, _, xs =>
    SmallTensor.ofFlat fun k => op.eval ((xs.1 : SmallTensor Int _).getFlat k) ((xs.2.1 : SmallTensor Int _).getFlat k)
  | _, _, .izero s, _, _, _, _, _ => (0 : SmallTensor Int s)
  | _, _, .truncI32, _, _, _, _, xs => ROps.floorInt xs.1
  | _, _, .floorI32, _, _, _, _, xs => ROps.floorInt xs.1

/-- **The text that a backend prints for a call of a library primitive**: a template of `Codegen.primC`. The
templates use the type names `T`, `I`, `U`, `uint`, `ulong`, which every dialect defines. -/
def LibOp.tag : {args : List Ty} → {ret : Ty} → LibOp args ret → String
  | _, _, .fma => "fma"
  | _, _, .tanh => "tanh"
  | _, _, .isNaN => "(({0}) != ({0}))"
  | _, _, .isInf => "((({0}) - ({0})) != (({0}) - ({0})) && ({0}) == ({0}))"
  | _, _, .ubin op b => op.tag b
  | _, _, .ucmp op _ => op.tag
  | _, _, .u32 => "((uint)({0}))"
  | _, _, .u64 => "((ulong)({0}))"
  | _, _, .toInt _ => "((I)({0}))"
  | _, _, .ureal _ => "((T)({0}))"
  | _, _, .widen => "((ulong)({0}))"
  | _, _, .narrow => "((uint)({0}))"
  | _, _, .ulit false n => s!"{n % 2 ^ 32}u"
  | _, _, .ulit true n => s!"{n % 2 ^ 64}ul"
  | _, _, .igetAt _ k => s!"\{0@{k}}"
  | _, _, .iget s => (List.range s.numel).foldr (fun c rest => s!"((\{1}) == {c} ? \{0@{c}} : {rest})") "((I)0)"
  | _, _, .isetAt _ k => s!"#set:{k}"
  | _, _, .iset _ => "#setd"
  | _, _, .ibin op _ => op.tag
  | _, _, .izero _ => "((I)0)"
  | _, _, .truncI32 => "((I)(int)({0}))"
  | _, _, .floorI32 => "#floor32"

/-- **The condition under which the text of a library primitive computes its meaning** (`LibOp.tag` computes
`LibOp.spec` for the argument values `xs` that satisfy it). A primitive that is the operation implies it from its
own precondition (`Prim.lib_pre`). It is `True` for every operation whose text is right for every argument, and
for the conversions to `int`:

* `truncI32`: `x` is finite and `0 ≤ ⌊x⌋ < 2^31`. Then `x ≥ 0` or `x = -0`, where truncation toward zero is the
  floor, and `x < 2^31`, so the C conversion `(int)x` of a `double` or a `float` is defined (C11 6.3.1.4: undefined
  only when the truncated value is not representable; in OpenCL C a cast rounds toward zero) and is `⌊x⌋`;
* `floorI32`: `x` is finite and `-2^31 ≤ ⌊x⌋ < 2^31`. Then `t = (int)x` (truncation) is in `[-2^31, 2^31)`,
  `(T)t` is exact (`t` is `x` itself when `|x| ≥ 2^23`, at `float`), and `x < t` exactly when `x` is a negative
  non-integer, where `⌊x⌋ = t - 1`.

NaN, `±∞` and values out of range are undefined or implementation-defined in C: that is why the condition excludes
them, and why a launch of a kernel that calls such a primitive needs a proof (`Kernel.CallsPre`). The conversion
does not depend on the rounding mode (it truncates) nor on flushing subnormals (a subnormal truncates to `0`
either way). -/
def LibOp.Pre : {args : List Ty} → {ret : Ty} → LibOp args ret → {R : Type} → [ROps R] →
    {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] → Env R args → Prop
  | _, _, .truncI32, _, _, _, _, xs =>
    ROps.IsFinite xs.1 ∧ 0 ≤ ROps.floorInt xs.1 ∧ ROps.floorInt xs.1 < 2 ^ 31
  | _, _, .floorI32, _, _, _, _, xs =>
    ROps.IsFinite xs.1 ∧ -2 ^ 31 ≤ ROps.floorInt xs.1 ∧ ROps.floorInt xs.1 < 2 ^ 31
  | _, _, _, _, _, _, _, _ => True

/-- `spec` is the meaning of the library primitive `op`, in every model. -/
def LibOp.Means {args : List Ty} {ret : Ty} (op : LibOp args ret)
    (spec : {R : Type} → [ROps R] → {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] →
      Env R args → ret.denote R) : Prop :=
  ∀ {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (xs : Env R args),
    spec xs = op.spec xs

/-- **The type of a precondition of a primitive**: a predicate on the argument values, in every model. -/
abbrev PrimPre (args : List Ty) : Type 1 :=
  {R : Type} → [ROps R] → {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] → Env R args → Prop

/-- `y` is one of the integers of the value `x`: `x` itself for an `int`, a component for a small array of integers;
values of the other types have none. -/
def Ty.HasInt {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] :
    (τ : Ty) → τ.denote R → Int → Prop
  | .int, x, y => y = x
  | .iarr _, x, y => ∃ k, (x : SmallTensor Int _).getFlat k = y
  | _, _, _ => False

/-- The precondition `p` holds of the argument values `xs`: `True` for `none`. -/
def Prim.PreOf {args : List Ty} (p : Option (PrimPre args)) {R : Type} [ROps R]
    {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (xs : Env R args) : Prop :=
  match p with
  | none => True
  | some q => q xs

/-- **A primitive of the kernel language**: a name, its meaning (a function on the values of every model), and,
for a primitive of NumLean's library, the library operation it is (`lib`) with the proof that its meaning is that
operation's (`lib_spec`); a backend prints that operation's text (`Prim.tag`). `Expr.call f xs` means `f.spec` of
the values of `xs`; `Prim.call` (`IR/KFun.lean`) builds it from a tuple of arguments. A primitive with
`lib := none` (the default: any primitive a user makes) is printed by no backend, and a kernel that calls it runs
the semantics. A primitive may have a precondition (`pre?`): the meaning is total, the range rule and the text
are sound under the precondition. Library functions are not in the IR: a call of one is ordinary statements
(`KFun`). -/
structure Prim (args : List Ty) (ret : Ty) : Type 2 where
  name : String
  spec : {R : Type} → [ROps R] → {Rt : {r : Rank} → Shape r → Type} → [SmallTensorOps R Rt] →
    Env R args → ret.denote R
  /-- The precondition of a call; `none` (the default) is `True`. An `Option`, so that "the kernel calls a
  primitive with a precondition" is decided on the syntax of the kernel (`Kernel.hasPre`). -/
  pre? : Option (PrimPre args) := none
  /-- For a primitive with an `int` result: the range of the result from the ranges of the arguments (`none`:
  unknown, and a launch that uses the result runs the semantics). The integer analysis uses it to choose the
  machine integers of a launch. The backend's code for the primitive must compute the result exactly whenever the
  arguments and this range fit its integers. -/
  range : ((i : Fin args.length) → Option Range.Itv) → Option Range.Itv := fun _ => none
  /-- The range rule is sound for the specification **under the precondition**: the one proof obligation of an
  integer primitive. -/
  range_sound : ∀ {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (v : (i : Fin args.length) → (args.get i).denote R) (rs : (i : Fin args.length) → Option Range.Itv),
    (∀ i, Range.InR (args.get i) (rs i) (v i)) → Prim.PreOf pre? (Env.ofFn args v) →
      Range.InR ret (range rs) (spec (Env.ofFn args v)) := by
      intros; exact Range.Lemmas.InR.none _ _
  /-- For a primitive with integer results: arguments of which every integer of the result is one, or `0`
  (`none`, the default: not known). The integer analysis bounds the result by the bounds of these arguments where
  the range rule knows nothing of it (`Bound.callBound`): a component read from or stored to a small array of
  integers whose components have a bound only by a polynomial in the numbers of a launch. -/
  picks : Option (List (Fin args.length)) := none
  /-- Every integer of the result is `0` or an integer of an argument of `picks`, **under the precondition**. -/
  picks_sound : ∀ {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (js : List (Fin args.length)), picks = some js → ∀ (v : (i : Fin args.length) → (args.get i).denote R),
      Prim.PreOf pre? (Env.ofFn args v) → ∀ y, ret.HasInt (spec (Env.ofFn args v)) y →
        y = 0 ∨ ∃ j ∈ js, (args.get j).HasInt (v j) y := by
      intro _ _ _ _ _ h; cases h
  /-- The library operation that the primitive is, which a backend prints; `none` for a primitive that no
  backend prints. -/
  lib : Option (LibOp args ret) := none
  /-- The meaning of the primitive is that of its library operation. -/
  lib_spec : ∀ op, lib = some op → op.Means spec := by
    intro op h; cases h <;> intro _ _ _ _ _ <;> rfl
  /-- The precondition implies the condition of the library operation (`LibOp.Pre`), under which its text is
  trusted to compute its meaning. -/
  lib_pre : ∀ op, lib = some op → ∀ {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
      (xs : Env R args), Prim.PreOf pre? xs → op.Pre xs := by
    intro op h; cases h <;> intros <;> trivial

/-- **The precondition of a call** of `f` holds of the argument values `xs` (`True` for a primitive without
one). -/
def Prim.Pre {args : List Ty} {ret : Ty} (f : Prim args ret) {R : Type} [ROps R]
    {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (xs : Env R args) : Prop :=
  Prim.PreOf f.pre? xs

/-- The primitive has a precondition (`pre? ≠ none`). -/
def Prim.hasPre {args : List Ty} {ret : Ty} (f : Prim args ret) : Bool := f.pre?.isSome

/-- The text that a backend prints for a call (a template, see `Codegen.primC`): the text of the library
operation; empty for a primitive that no backend prints. -/
def Prim.tag {args : List Ty} {ret : Ty} (f : Prim args ret) : String :=
  match f.lib with
  | some op => op.tag
  | none => ""

/-- The primitive is one of NumLean's library, which a backend prints. -/
def Prim.isLib {args : List Ty} {ret : Ty} (f : Prim args ret) : Bool := f.lib.isSome

/-- The primitive of a library operation whose text is right for every argument (`hpre`: its `LibOp.Pre` always
holds): its meaning is the operation's, without a precondition. -/
def Prim.ofLib {args : List Ty} {ret : Ty} (name : String) (op : LibOp args ret)
    (hpre : ∀ {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (xs : Env R args),
      op.Pre xs := by intros; trivial) : Prim args ret where
  name := name
  spec := op.spec
  lib := some op
  lib_spec := by intro o h; cases h; intro _ _ _ _ _; rfl
  lib_pre := by intro o h; cases h; intros; exact hpre _

end NumLean.KernelLang
