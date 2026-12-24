/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Host.JitCore
public import Tests.Kernel.Host.JitRegister.Kernels

/-!
# Kernels compiled with a module: their launches need no compiler

`run` (the group `KernelLang.Host.JitRegister.run`), each case in a child process with an empty cache:

* `off`: with `NUMLEAN_JIT=off` the kernels of `JitRegister/Kernels.lean` launch above `semanticsSmall` work items, where
  the interpreter stops the program: so their registered code runs, at both scalars, with two outputs, and with the
  proof of a precondition into a fresh output and from initial contents; the bits are those of Lean's loops, and
  nothing is compiled or loaded;
* `on`: the same with the JIT on: the registered code is used before the cache and the compiler are asked (nothing is
  compiled or loaded), also when the target of the CPU is another than the one registered;
* `one`, `three`: the same with `NUMLEAN_THREADS` `1` and `3`: the same bits; a large launch uses the pool of threads
  (`Host.Jit.launchTeam`) unless the process may use one thread only, a small one never;
* `default`: with `NUMLEAN_JIT_TARGET=default` the kernel registered for wider vectors only is not found;
* `bare`, `pre`, `family`: the launch of a kernel that is not registered, and one without the proof of a precondition, stop
  above `semanticsSmall`; the message has the kernel (its C, or the family and the argument of `Kernel.memo`) and the reason;
* `elementary`: elementary functions of constants have the bits of the C library, not those that the C compiler folds;
* `memo`: launches through `Kernel.memo` build each kernel of the family once;
* `casePlain`: **a file that imports the registered kernels, under `lean` without any native code** (`lake env lean`):
  the registrations are not run by the interpreter (it would end the process asking for the address of a C function);
  and with NumLean's native code but not that of the module (the editor): the launches are the JIT's.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitRegister

open NumLean.KernelLang NumLean NumLean.Tensor
open NumLean.Tests.KernelLang.Host.JitCore (bits64 bits32 counts since timed)

/-- The number of entries of a launch: above `semanticsSmall`. -/
def size : Nat := 100000

/-- A vector with entries in `[0, 16)`. -/
def vec {n : Nat} : Float^[n] := Tensor.ofFn fun i => Float.ofNat ((i.val * 7919 + 13) % 4001) * 0.00399

/-- The vector at `Float32`. -/
def vec32 {n : Nat} : Float32^[n] :=
  Tensor.ofFn fun i => (Float.ofNat ((i.val * 7919 + 13) % 4001) * 0.00399).toFloat32

/-- The entry `i` of `x`, zero outside. -/
def at0 {n : Nat} (x : Float^[n]) (i : Int) : Float := if h : 0 ≤ i ∧ i.toNat < n then x[(⟨i.toNat, h.2⟩ : Fin n)] else 0

/-- The launches of the registered kernels against Lean's loops; nothing is compiled or loaded. -/
def caseRegistered : IO Unit := do
  let base ← counts
  -- a small launch runs on the calling thread
  let _ ← timed fun _ => stencilG 0.3 (vec : Float^[1000])
  let w0 ← (Host.Par.workers : BaseIO UInt32)
  let n := size
  let x : Float^[n] := vec
  let y : Float32^[n] := vec32
  JitCore.same "stencil 64" (bits64 (stencilG 0.3 x))
    (bits64 (Tensor.ofFn fun i => 0.3 * (at0 x (i.val - 1) + x[i] + at0 x (i.val + 1)) : Float^[n]))
  let s := stencilG (0.3 : Float32) y
  let i : Fin n := ⟨17, by decide⟩
  unless s[i].toBits == ((0.3 : Float32) * (y[(⟨16, by decide⟩ : Fin n)] + y[i] + y[(⟨18, by decide⟩ : Fin n)])).toBits do
    throw <| IO.userError "jit register: stencil 32"
  let groups := n / 4
  let (u, v, ()) := MultiOut.pair.runAllNew () (AnyBuf.ofTensor x, ()) [groups] [n, n]
    (MultiOut.pair_independentAll _ groups n n)
  JitCore.same "pair, the first output" (bits64 u) (bits64 (Tensor.ofFn fun i => x[i] * 2.0 : Float^[n]))
  JitCore.same "pair, the second output" (bits64 v) (bits64 (Tensor.ofFn fun i => x[i] + 1.0 : Float^[n]))
  -- the precondition, decided for every entry that the launch reads
  if h : ∀ g : Fin n, let v := ((AnyBuf.ofTensor x).view).read (g.val : Int)
      ROps.IsFinite v ∧ 0 ≤ ROps.floorInt v ∧ ROps.floorInt v < 16 then
    have hp := Floor.floorLoad_callsPre 0 16 () (Ins.views (Floor.floorLoad 0 16).sig.bufs (AnyBuf.ofTensor x, ())) [n]
      fun g hg => h ⟨g, by simpa [axesSize] using hg⟩
    let want := bits64 (Tensor.ofFn fun i => x[i].floor : Float^[n])
    JitCore.same "floorIn with the proof, a fresh output" (bits64 (floorPreG x hp)) want
    JitCore.same "floorIn with the proof, from initial contents" (bits64 (floorPreFrom x (Tensor.replicate 3.0) hp)) want
  else throw <| IO.userError "jit register: the precondition does not hold"
  let target ← Host.Jit.theTarget
  if target != "" then
    JitCore.same "wide" (bits64 (wideG x)) (bits64 (Tensor.ofFn fun i => x[i] * x[i] + 0.5 : Float^[n]))
  -- `wide` is registered for `avx2,fma` only: a CPU with a wider target finds it (the lookup alone, whatever this CPU has)
  let piece (f : Kernel → String) : String := Host.Jit.bindHoles (f wide.toKernel)
  let body := piece (Host.bodyText · .f64 .i64)
  let entry := piece fun k => Host.Jit.entryPiece k (Host.Plan.of k) .f64 Host.Jit.bodyName
  let found (ts : List String) : IO Bool := return (← Host.Jit.findAt body entry (Host.Jit.textKey body entry) ts) != 0
  unless (← found (Host.Jit.targetsOf fun _ => true)) && !(← found ["avx512f"]) && !(← found [""]) do
    throw <| IO.userError "jit register: the code for `avx2,fma` is not the one found for a CPU with `avx512f`"
  -- the launches above are worth several threads, when the process may use them
  let w ← (Host.Par.workers : BaseIO UInt32)
  let cap ← (Host.Par.threads : BaseIO UInt32)
  unless w0 == 0 && (w > 0) == (cap > 1) do
    throw <| IO.userError s!"jit register: {w0} workers after a small launch, {w} after the large ones, at most {cap} threads"
  let (c, l) ← since base
  unless c + l == 0 do throw <| IO.userError s!"jit register: compiled {c}, loaded {l}, expected nothing"
  IO.println s!"jit register: the registered kernels run at {n} entries (target `{target}`), nothing compiled or loaded; {w} workers"

/-- The six values of `elementary`, computed by Lean at run time: `c` is `1`, and no compiler sees it. -/
@[noinline] def elementaryWant {R Rs : Type} [RealModelOps R Rs] (c : R) : List R :=
  [ROps.exp (c * 6.2), ROps.cos (c * 0.85), ROps.sin (c * 0.68), ROps.log (c * 1.7), ROps.tanh (c * 0.43),
    ROps.cos (c * 2.3)]

/-- **Elementary functions of constants**: the registered code, the code of the JIT and the interpreter compute the
functions of the C library of the process, at both scalars. -/
def caseElementary : IO Unit := do
  let one : Float := (← IO.getEnv "NUMLEAN_TEST_JITREG_CHILD").elim 0 fun _ => 1
  let n := 6
  let x : Float^[n] := Tensor.ofFn fun _ => one
  let y : Float32^[n] := Tensor.ofFn fun _ => one.toFloat32
  let base ← counts
  let (a, _) ← timed fun _ => elementaryG x
  let (b, _) ← timed fun _ => elementaryG y
  let (c, l) ← since base
  unless c + l == 0 do throw <| IO.userError "jit elementary: the registered kernel was not found"
  let (a', _) ← timed fun _ => elementaryJitG x
  let (b', _) ← timed fun _ => elementaryJitG y
  let (c, l) ← since base
  unless c + l == 2 do throw <| IO.userError s!"jit elementary: compiled {c}, loaded {l}, expected 2 kernels"
  let want := (elementaryWant one).map Float.toBits
  let want32 := (elementaryWant one.toFloat32).map Float32.toBits
  let show64 (z : Float^[n]) : List UInt64 := (List.finRange n).map fun i => z[i].toBits
  let show32 (z : Float32^[n]) : List UInt32 := (List.finRange n).map fun i => z[i].toBits
  for (what, got) in [("registered", show32 b), ("jit", show32 b')] do
    unless got == want32 do throw <| IO.userError s!"jit elementary: {what} at Float32: {got}, expected {want32}"
  for (what, got) in [("registered", show64 a), ("jit", show64 a')] do
    unless got == want do throw <| IO.userError s!"jit elementary: {what} at Float64: {got}, expected {want}"
  IO.println "jit elementary: functions of constants have the bits of the C library, registered and by the JIT"

/-- **`Kernel.memo`**: a launch through it does not build the kernel again, whoever computes the argument. -/
def caseMemo : IO Unit := do
  let built : IO Nat := return (← Host.Jit.count 3).toNat
  let x : Float^[100] := vec
  let b0 ← built
  for i in List.range 50 do
    for (p, q) in [(1, 3), (2, 3), (1, 4)] do
      -- the argument is computed anew
      let p' := (toString (p + i)).toNat! - i
      let (y, _) ← timed fun _ => scaleByG p' q x
      JitCore.same s!"scaleBy {p} {q}" (bits64 y) (bits64 (Tensor.ofFn fun j => Float.ofNat ((p + 1) * q) * x[j] : Float^[100]))
  let b ← built
  unless b - b0 == 3 do throw <| IO.userError s!"jit memo: 150 launches of 3 kernels built {b - b0}"
  IO.println "jit memo: 150 launches of 3 kernels of a family build 3 kernels"

/-- **A case in a child process** (`NUMLEAN_TEST_JITREG_CHILD`). -/
def child (c : String) : IO Unit := do
  match c with
  | "registered" => caseRegistered
  | "wide" => IO.println s!"ran {(wideG (vec : Float^[size]))[(⟨0, by decide⟩ : Fin size)]}"
  | "memo" => caseMemo
  | "elementary" => caseElementary
  | "family" => IO.println s!"ran {(scaleByG 2 5 (vec : Float^[size]))[(⟨0, by decide⟩ : Fin size)]}"
  | "bare" => IO.println s!"ran {(bareG (vec : Float^[size]))[(⟨0, by decide⟩ : Fin size)]}"
  | "pre" => IO.println s!"ran {(floorG (vec : Float^[size]))[(⟨0, by decide⟩ : Fin size)]}"
  | _ => throw <| IO.userError s!"jit register: no case {c}"

/-- Runs the case `c` with the cache in `dir` and the environment `env`. -/
def runChild (c : String) (dir : System.FilePath) (env : Array (String × Option String)) : IO IO.Process.Output := do
  IO.Process.output { cmd := (← IO.appPath).toString, env := #[("NUMLEAN_TEST_JITREG_CHILD", some c),
    ("XDG_CACHE_HOME", some dir.toString), ("NUMLEAN_ALLOW_SEMANTICS", none), ("NUMLEAN_JIT_TARGET", none)] ++ env }

/-- The case `c` in a child that must succeed. -/
def expectRuns (what : String) (dir : System.FilePath) (env : Array (String × Option String))
    (c : String := "registered") : IO Unit := do
  let out ← runChild c dir env
  IO.print out.stdout
  unless out.exitCode == 0 do throw <| IO.userError s!"jit register: {what} exited with {out.exitCode}:\n{out.stderr}"

/-- The case `c` in a child that must stop with a message that contains `needles`. -/
def expectStops (c : String) (dir : System.FilePath) (env : Array (String × Option String)) (needles : List String) :
    IO Unit := do
  let out ← runChild c dir env
  if out.exitCode == 0 then throw <| IO.userError s!"jit register: the case {c} ran:\n{out.stdout}"
  unless needles.all fun n => (out.stderr.splitOn n).length > 1 do
    throw <| IO.userError s!"jit register: the case {c} stopped without naming {needles}:\n{out.stderr}"
  IO.println s!"jit register: the case {c} stops, naming {needles}"

/-- The file of `casePlain`: the registered kernels are imported, and one is launched when `launch`. -/
def plainSource (launch : Bool) : String :=
  "import Tests.Kernel.Host.JitRegister.Kernels\n" ++
  "open NumLean NumLean.Tensor NumLean.Tests.KernelLang.Host.JitRegister\n" ++
  "/-- info: 5 -/\n#guard_msgs in\n#eval 2 + 3\n" ++
  (if launch then
    "/-- info: true -/\n#guard_msgs in\n#eval (wideG (Tensor.ofFn fun i => Float.ofNat i.val : Float^[100000]))[(3 : Fin 100000)] == 9.5\n"
  else "")

/-- A file that imports registered kernels under `lean`, without native code and with that of NumLean only. -/
def casePlain (base : System.FilePath) : IO Unit := do
  for (tag, native) in [("without native code", false), ("with the native code of NumLean", true)] do
    let (code, out) ← JitCore.runLean (if native then "PlainN" else "Plain") (plainSource native) native base (base / "plain")
    unless code == 0 && out.isEmpty do
      throw <| IO.userError s!"jit register: a file that imports registered kernels, {tag}: exit {code}:\n{out}"
    IO.println s!"jit register: a file that imports registered kernels elaborates {tag}"

/-- **The group.** -/
def run : IO Unit := do
  let base ← IO.FS.createTempDir
  try
    let off := #[("NUMLEAN_JIT", some "off")]
    expectRuns "with the JIT off" (base / "off") off
    expectRuns "with the JIT on" (base / "on") #[("NUMLEAN_JIT", none)]
    expectRuns "for the default target" (base / "default") #[("NUMLEAN_JIT", some "off"), ("NUMLEAN_JIT_TARGET", some "default")]
    expectRuns "on one thread" (base / "one") #[("NUMLEAN_JIT", some "off"), ("NUMLEAN_THREADS", some "1")]
    expectRuns "on three threads" (base / "three") #[("NUMLEAN_JIT", some "off"), ("NUMLEAN_THREADS", some "3")]
    expectStops "wide" (base / "wide") #[("NUMLEAN_JIT", some "off"), ("NUMLEAN_JIT_TARGET", some "default")] ["semanticsSmall"]
    expectStops "bare" (base / "bare") off
      ["semanticsSmall", "no module of the program registered it", "with 1 buffers, 0 parameters and the C `"]
    expectStops "family" (base / "family") off ["semanticsSmall", "scaleBy", "at (2, 5)`"]
    expectStops "pre" (base / "pre") off ["semanticsSmall", "precondition"]
    expectRuns "Kernel.memo" (base / "memo") #[("NUMLEAN_JIT", none)] "memo"
    expectRuns "elementary functions of constants" (base / "elementary") #[("NUMLEAN_JIT", none)] "elementary"
    casePlain base
  finally
    IO.FS.removeDirAll base

end NumLean.Tests.KernelLang.Host.JitRegister
