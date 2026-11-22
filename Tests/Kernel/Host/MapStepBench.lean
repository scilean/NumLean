module

public import NumLean
public import NumLean.Kernel.Host.MapRun
public import Tests.Kernel.Host.AxpySelfGerUtil
public import NumLean.Kernel.Host.Attr
public meta import NumLean.Kernel.Host.Attr
public import NumLean.Kernel.Host.MapLemmas
public meta import NumLean.Kernel.Lib.Map

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.MapStepBench

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang.Host.SelfGer NumLean.KernelLang.Host

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- best of reps, exclusive input each rep -/
@[specialize] def timeEx {n : Nat} (reps iters : Nat) (mk0 : Unit → R^[n]) (f : R^[n] → R^[n]) (sink : R^[n] → Float) :
    IO (Float × Float) := do
  let mut best : Float := 1e30
  let mut acc : Float := 0
  for _ in [0:reps] do
    let mut x := mk0 ()
    x := f x  -- warm, makes it exclusive
    let t0 ← IO.monoNanosNow
    for _ in [0:iters] do
      x := f x
    let t1 ← IO.monoNanosNow
    acc := acc + sink x
    let dt := (t1 - t0).toFloat / iters.toFloat
    if dt < best then best := dt
  pure (best, acc)

@[specialize] def bench [MapSteps R] [TensorKernelOps Rs R] (name : String) (ofFloat : Float → R) (bits : R → UInt64) (toFloat : R → Float)
    {np : Nat} (t : MapExpr R 1 np) (params : Fin np → R) (f : R → R) (hk : IsMap₁ t params f) (n : Nat) (Cs : List Nat) : IO Unit := do
  let n := n + (← IO.rand 0 0)
  let it := itersFor n
  let sink (y : R^[n]) : Float := if h : 0 < n then toFloat y[(⟨n - 1, by omega⟩ : Fin n)] else 0
  have hid : (Layout.id h(n)).Injective := Layout.Lemmas.injective_id _
  let mk0 := fun (_ : Unit) => (mk ofFloat n 3 : R^[n])
  let nd := MapRun.compile t
  let _ := hk
  let fl := fun (x : R^[n]) => ArrayType.tensorMap f x (Layout.id h(n)) hid
  let (tl, _) ← timeEx 3 it mk0 fl sink
  let ref := (fl (mk0 ())).toVector.toList.map bits
  let mut line := s!"{name} n={n}: lean {showNs tl}"
  for C in Cs do
    let fk := fun (x : R^[n]) => mapRange params nd x (MapRun.noBuf (R := R)) 0 0 n C
    let (tk, _) ← timeEx 3 it mk0 fk sink
    let same := (fk (mk0 ())).toVector.toList.map bits == ref
    line := line ++ s!" | C={C} {showNs tk} x{showG (tl / tk)}{if same then "" else " DIFF"}"
  IO.println line

def aff64 : MapExpr Float64 1 0 := .add (.mul (.var 0) (.lit 2.5)) (.lit 1.0)
def aff32 : MapExpr Float32 1 0 := .add (.mul (.var 0) (.lit 2.5)) (.lit 1.0)
def sq64 : MapExpr Float64 1 0 := .mul (.var 0) (.var 0)
def sq32 : MapExpr Float32 1 0 := .mul (.var 0) (.var 0)
def exp64 : MapExpr Float64 1 0 := .exp (.var 0)
def exp32 : MapExpr Float32 1 0 := .exp (.var 0)
/-- `((x * 0.5 + 0.25) * x - 1.5) / (x * x + 1)` -/
def rat64 : MapExpr Float64 1 0 := .div (.sub (.mul (.add (.mul (.var 0) (.lit 0.5)) (.lit 0.25)) (.var 0)) (.lit 1.5)) (.add (.mul (.var 0) (.var 0)) (.lit 1.0))
def rat32 : MapExpr Float32 1 0 := .div (.sub (.mul (.add (.mul (.var 0) (.lit 0.5)) (.lit 0.25)) (.var 0)) (.lit 1.5)) (.add (.mul (.var 0) (.var 0)) (.lit 1.0))
def sqr64 : MapExpr Float64 1 0 := .sqrt (.add (.mul (.var 0) (.var 0)) (.lit 1.0))
def sqr32 : MapExpr Float32 1 0 := .sqrt (.add (.mul (.var 0) (.var 0)) (.lit 1.0))
def mix64 : MapExpr Float64 1 0 := .add (.mul (.lit 2.0) (.sin (.var 0))) (.exp (.var 0))
def mix32 : MapExpr Float32 1 0 := .add (.mul (.lit 2.0) (.sin (.var 0))) (.exp (.var 0))

def affF64 : MapExpr Float64 1 0 := .add (.mul (.var 0) (.lit 2.5)) (.lit 1.0)
@[kernel_extern] def affK64 : ElemKernel .real := affF64.elemKernel
def affF32 : MapExpr Float32 1 0 := .add (.mul (.var 0) (.lit 2.5)) (.lit 1.0)
@[kernel_extern] def affK32 : ElemKernel .real := affF32.elemKernel

/-- the fused kernel of `aff` against NumLean's loop, exclusive inputs -/
def fused (n : Nat) : IO Unit := do
  let n := n + (← IO.rand 0 0)
  let it := max 5 (itersFor n)
  have hid : (Layout.id h(n)).Injective := Layout.Lemmas.injective_id _
  let mk64 := fun (_ : Unit) => (mk id n 3 : Float64^[n])
  let sink64 (y : Float64^[n]) : Float := if h : 0 < n then y[(⟨n - 1, by omega⟩ : Fin n)] else 0
  let (tk, _) ← timeEx 5 it mk64 (Host.mapK affF64 (fun i => nomatch i) affK64.host64) sink64
  let (tl, _) ← timeEx 5 it mk64 (fun x => Buffer.tensorMap (fun v => v * 2.5 + 1.0) x (Layout.id h(n)) hid) sink64
  let (ts, _) ← timeEx 5 it mk64 (fun x => mapRange (fun i => nomatch i) (MapRun.compile affF64) x (MapRun.noBuf (R := Float64)) 0 0 n 2048) sink64
  IO.println s!"fused aff f64 n={n}: fused {showNs tk} lean {showNs tl} steps {showNs ts}"
  let mk32 := fun (_ : Unit) => (mk Float.toFloat32 n 3 : Float32^[n])
  let sink32 (y : Float32^[n]) : Float := if h : 0 < n then y[(⟨n - 1, by omega⟩ : Fin n)].toFloat else 0
  let (tk, _) ← timeEx 5 it mk32 (Host.mapK affF32 (fun i => nomatch i) affK32.host32) sink32
  let (tl, _) ← timeEx 5 it mk32 (fun x => Buffer.tensorMap (fun v => v * 2.5 + 1.0) x (Layout.id h(n)) hid) sink32
  let (ts, _) ← timeEx 5 it mk32 (fun x => mapRange (fun i => nomatch i) (MapRun.compile affF32) x (MapRun.noBuf (R := Float32)) 0 0 n 4096) sink32
  IO.println s!"fused aff f32 n={n}: fused {showNs tk} lean {showNs tl} steps {showNs ts}"

def allocBench : IO Unit := do
  for n in [1000, 2048, 4096] do
    let n := n + (← IO.rand 0 0)
    let it := 100000
    let t0 ← IO.monoNanosNow
    let mut acc : Float := 0
    for i in [0:it] do
      let z : Float64^[n] := Tensor.replicate (Float.ofNat i)
      if h : 0 < n then acc := acc + z[(⟨n - 1, by omega⟩ : Fin n)]
    let t1 ← IO.monoNanosNow
    IO.println s!"replicate f64 {n}: {showNs ((t1 - t0).toFloat / it.toFloat)} ({acc})"

def cxBench : IO Unit := do
  for n in [1000, 10000, 100000, 1000000] do
    let n := n + (← IO.rand 0 0)
    let it := max 5 (itersFor (4 * n))
    let c : Complex64 := ⟨0.5, -0.25⟩
    let mk0 := fun (_ : Unit) => (Tensor.ofFn fun i => (⟨Float.ofNat i.val * 0.001, 1.0 - Float.ofNat i.val * 0.002⟩ : Complex64) : Complex64^[n])
    let sink (y : Complex64^[n]) : Float := if h : 0 < n then y[(⟨n - 1, by omega⟩ : Fin n)].re else 0
    let (t1, _) ← timeEx 3 it mk0 (fun x => x.cmap fun z => z * c + c) sink
    let (t2, _) ← timeEx 3 it mk0 (fun x => x.cmap fun z => z + c) sink
    let mk1 := fun (_ : Unit) => (Tensor.ofFn fun i => Float.ofNat i.val * 0.001 : Float64^[2 * n])
    let sink1 (y : Float64^[2 * n]) : Float := if h : 0 < 2 * n then y[(⟨0, by omega⟩ : Fin (2 * n))] else 0
    let (t3, _) ← timeEx 3 it mk1 (fun x => Buffer.tensorMap (fun v => v * 0.5 + 0.25) x (Layout.id h(2 * n)) (Layout.Lemmas.injective_id _)) sink1
    IO.println s!"complex64 n={n}: z*c+c {showNs t1} | z+c {showNs t2} | (real loop on 2n: {showNs t3})"

def main (args : List String) : IO Unit := do
  if args.head? == some "alloc" then allocBench; return
  if args.head? == some "cx" then cxBench; return
  if args.head? == some "fused" then
    for n in [1000, 10000, 100000, 1000000, 10000000, 30000000] do fused n
    return
  let Cs := [512, 1024, 2048, 4096, 8192, 16384]
  let sizes : List Nat := match args.head? >>= String.toNat? with | some n => [n] | none => [256, 1000, 4096, 10000, 100000, 1000000, 10000000]
  for n in sizes do
    bench (Rs := Buffer Float64) "aff f64" id Float.toBits id aff64 (fun i => nomatch i) (fun v => v * 2.5 + 1.0) (fun _ => rfl) n Cs
    bench (Rs := Buffer Float32) "aff f32" Float.toFloat32 (fun x => x.toBits.toUInt64) Float32.toFloat aff32 (fun i => nomatch i) (fun v => v * 2.5 + 1.0) (fun _ => rfl) n Cs
    bench (Rs := Buffer Float64) "sq f64" id Float.toBits id sq64 (fun i => nomatch i) (fun v => v * v) (fun _ => rfl) n Cs
    bench (Rs := Buffer Float64) "rat f64" id Float.toBits id rat64 (fun i => nomatch i) (fun v => ((v * 0.5 + 0.25) * v - 1.5) / (v * v + 1.0)) (fun _ => rfl) n Cs
    bench (Rs := Buffer Float32) "rat f32" Float.toFloat32 (fun x => x.toBits.toUInt64) Float32.toFloat rat32 (fun i => nomatch i) (fun v => ((v * 0.5 + 0.25) * v - 1.5) / (v * v + 1.0)) (fun _ => rfl) n Cs
    bench (Rs := Buffer Float64) "sqrt f64" id Float.toBits id sqr64 (fun i => nomatch i) (fun v => ROps.sqrt (v * v + 1.0)) (fun _ => rfl) n Cs
    bench (Rs := Buffer Float64) "exp f64" id Float.toBits id exp64 (fun i => nomatch i) ROps.exp (fun _ => rfl) n Cs
    bench (Rs := Buffer Float32) "exp f32" Float.toFloat32 (fun x => x.toBits.toUInt64) Float32.toFloat exp32 (fun i => nomatch i) ROps.exp (fun _ => rfl) n Cs
    bench (Rs := Buffer Float64) "mix f64" id Float.toBits id mix64 (fun i => nomatch i) (fun v => 2.0 * ROps.sin v + ROps.exp v) (fun _ => rfl) n Cs

end NumLean.Tests.KernelLang.Host.MapStepBench

def main (args : List String) : IO Unit := NumLean.Tests.KernelLang.Host.MapStepBench.main args
