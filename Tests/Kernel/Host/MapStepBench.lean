module

public import NumLean
public import NumLean.Kernel.Host.MapRun
public import Tests.Kernel.Host.AxpySelfGerUtil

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
  let fl := fun (x : R^[n]) => TensorKernelOps.tensorMap (Ks := Rs) f t params hk x (Layout.id h(n)) hid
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

def main (args : List String) : IO Unit := do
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
