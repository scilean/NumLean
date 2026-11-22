module

public import NumLean.Kernel.Run.StoreKernel.Run

/-!
# One operation of an element-wise map: the step kernels

The kernels that run the tree of an element-wise map (`MapExpr`) one operation at a time, so that one compiled
library serves every tree (`Kernel/Host/MapRun.lean` runs a tree as a sequence of them over chunks of the tensor).

A step is a store kernel over one axis of `e` work items with three real buffers `D`, `A`, `B` (`D` is the output,
updated in place), three integer offsets `od`, `oa`, `ob` and one real scalar `s`: the work item `g` stores into
`D[od + g]` one operation of the IR (`RBin`, `RUn`) on two (one) **operands**, each one of (`MapStep.Src`):

* `d`: `D[od + g]`, the entry it stores to (read before the store);
* `a`: `A[oa + g]`; `b`: `B[ob + g]`;
* `s`: the scalar `s`.

`MapStep.Code`: the operation and its operands. `MapStep.codes` lists the 62 codes that are compiled: the six
binary operations with the operands `(d, a)`, `(a, d)`, `(d, s)`, `(s, d)`, `(a, b)`, `(a, s)`, `(s, a)`, `(d, d)`, and
the seven unary operations of `d` or of `a`. `mapStepK c` is the kernel of the code `c`; `mapStepN i` is the family
of the compiled codes (`mapStepK (MapStep.code i)`), and `MapStep.index c` the member of a code.

The theorems are in `Lib/MapStepLemmas.lean`, proved in `Lib/Internal/MapStep.lean`. There are none here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace MapStep

/-- Where an operand of a step comes from. -/
inductive Src where
  /-- The entry of the output that the work item stores to. -/
  | d
  /-- The entry `A[oa + g]`. -/
  | a
  /-- The entry `B[ob + g]`. -/
  | b
  /-- The scalar parameter. -/
  | s
  deriving DecidableEq, Repr

/-- The operation of a step and its operands. -/
inductive Code where
  /-- A binary operation of two operands. -/
  | bin (op : RBin) (l r : Src)
  /-- A unary operation of one operand. -/
  | un (op : RUn) (l : Src)
  deriving DecidableEq, Repr

/-- The pairs of operands of the compiled binary steps. -/
def binForms : List (Src × Src) := [(.d, .a), (.a, .d), (.d, .s), (.s, .d), (.a, .b), (.a, .s), (.s, .a), (.d, .d)]

/-- The operands of the compiled unary steps. -/
def unForms : List Src := [.d, .a]

/-- The binary operations, in the order of their numbers. -/
def bins : List RBin := [.add, .sub, .mul, .div, .min, .max]

/-- The unary operations, in the order of their numbers. -/
def uns : List RUn := [.neg, .abs, .sqrt, .exp, .log, .sin, .cos]

/-- The number of a binary operation. -/
def binIdx : RBin → Nat
  | .add => 0 | .sub => 1 | .mul => 2 | .div => 3 | .min => 4 | .max => 5

/-- The number of a unary operation. -/
def unIdx : RUn → Nat
  | .neg => 0 | .abs => 1 | .sqrt => 2 | .exp => 3 | .log => 4 | .sin => 5 | .cos => 6

/-- The number of a pair of operands among `binForms`, `none` for a pair that is not compiled. -/
def binFormIdx : Src → Src → Option Nat
  | .d, .a => some 0 | .a, .d => some 1 | .d, .s => some 2 | .s, .d => some 3
  | .a, .b => some 4 | .a, .s => some 5 | .s, .a => some 6 | .d, .d => some 7
  | _, _ => none

/-- The number of an operand among `unForms`, `none` for one that is not compiled. -/
def unFormIdx : Src → Option Nat
  | .d => some 0 | .a => some 1 | _ => none

/-- **The member of the family `mapStepN` that runs the code `c`**, `none` for a code that is not compiled. -/
def index : Code → Option Nat
  | .bin op l r => (binFormIdx l r).map fun f => binIdx op * 8 + f
  | .un op l => (unFormIdx l).map fun f => 48 + unIdx op * 2 + f

/-- **The code of the member `i`** of `mapStepN` (for `i < 62`; the code of the member `0` beyond). -/
def code (i : Nat) : Code :=
  if i < 48 then
    let f := binForms.getD (i % 8) (.d, .a)
    .bin (bins.getD (i / 8) .add) f.1 f.2
  else if i < 62 then
    .un (uns.getD ((i - 48) / 2) .neg) (unForms.getD ((i - 48) % 2) .d)
  else .bin .add .d .a

/-! ### The specification -/

section Spec

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **The value of an operand** for the work item `g`, on the views of the three buffers (`BufView.read`: zero
outside a buffer). -/
def srcVal (D A B : BufView R .real) (od oa ob : Int) (s : R) (g : Nat) : Src → R
  | .d => D.read (od + g)
  | .a => A.read (oa + g)
  | .b => B.read (ob + g)
  | .s => s

/-- **What a step computes** from the values of its operands. -/
def Code.eval (c : Code) (v : Src → R) : R :=
  match c with
  | .bin op l r => op.eval (v l) (v r)
  | .un op l => op.eval (v l)

end Spec

/-! ### The kernel -/

/-- The signature of a step: the offsets `od`, `oa`, `ob`, the scalar `s`; the buffers `D`, `A`, `B`. -/
@[reducible] def sig : Sig := { params := [.int, .int, .int, .real], bufs := [.real, .real, .real] }

/-- The expression of an operand in the value of a step (whose first two parameters are the slot and its
destination). -/
def srcExpr : Src → Expr (ssig sig) [] .real
  | .d => .load .here (.param (.there .here))
  | .a => .load (.there .here) (.ibin .add (.param (.there (.there (.there .here)))) .gid)
  | .b => .load (.there (.there .here)) (.ibin .add (.param (.there (.there (.there (.there .here))))) .gid)
  | .s => .param (.there (.there (.there (.there (.there .here)))))

/-- The expression of the value of a step. -/
def valExpr : Code → Expr (ssig sig) [] .real
  | .bin op l r => .rbin op (srcExpr l) (srcExpr r)
  | .un op l => .runa op (srcExpr l)

end MapStep

/-- **The kernel of one operation of a map**: the work item `g` stores the operation of the code `c` on its
operands into `D[od + g]`. Parameters: `od`, `oa`, `ob`, `s`; buffers `D` (the output), `A`, `B`. -/
def mapStepK (c : MapStep.Code) : StoreKernel where
  sig := MapStep.sig
  count := .ret (.litInt 1)
  dest := .ret (.ibin .add (.param (.there (.there .here))) .gid)
  val := .ret (MapStep.valExpr c)

/-- **The compiled steps**: the member `i < 62` is the kernel of `MapStep.code i`. -/
def mapStepN (i : Nat) : StoreKernel := mapStepK (MapStep.code i)

end NumLean.KernelLang
