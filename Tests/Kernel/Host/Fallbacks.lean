/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# No silent fall-backs: interpreted launches, launches with bounds tests, the CPU

The paths of a launch that give the right value slowly are reported (`docs/design/kernels.md`, "No silent
fall-backs"). Each case runs in a child process (this test program, `NUMLEAN_TEST_FALLBACK_CHILD=<case>`), since the
environment and the counts are those of a process:

* `interp`: a launch of four work items that the host's test refuses (an offset of `10 ^ 30`), twice. The child prints
  `interpretedLaunches` before (empty: the test program interprets nothing when it starts) and after: one description,
  two launches. Without settings nothing is printed on standard error; under
  `NUMLEAN_JIT=warn` one line, at the first launch; under `NUMLEAN_STRICT_COMPILED=1` the child stops with the reason
  and the variable (exit code `1`), and with `NUMLEAN_ALLOW_SEMANTICS=1` beside it runs with the line of the opt-in.

* `tested`: `offK` over `13` entries at the offsets `1`, `2`, `1` (the last loads are out of bounds: the C with bounds
  tests, `Host.Verdict.i64`) and `0` (without). The child prints `Host.Jit.testedLaunches`: one kernel, three launches,
  the first by the general way, the others by the fast path of C. Under `NUMLEAN_JIT=warn` one line.

The kernels of this module (`kernels_of%`), the verdicts of `offK` and of three `Tensor.ofFnK` call sites (`Tensor.ofFnKVerdict`) are checked when this module is
compiled. The type of `Host.Jit.cpuSupports` is pinned when this module is compiled (gap `nf-cpu-supports`, closed by
`e71a802c`): an action, so `native_decide` has no value of it to evaluate.

Run: `NUMLEAN_TEST_GROUP=KernelLang.Host.Fallbacks.run .lake/build/bin/tests`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.Fallbacks

open NumLean NumLean.KernelLang NumLean.Tensor

/-! ### The CPU is asked in `BaseIO` -/

/-- `cpuSupports` and `theTarget` are actions: what the CPU has is no value of the logic. -/
example : (Host.Jit.cpuSupports : String → BaseIO Bool) = Host.Jit.cpuSupports := rfl
example : (Host.Jit.theTarget : BaseIO String) = Host.Jit.theTarget := rfl
example : (Host.Jit.cpuTargets : BaseIO (List String)) = Host.Jit.cpuTargets := rfl

/-! ### The kernels -/

/-- A load at an offset that is a parameter. -/
def offK : ElemKernel .real := kernel% (p : int) [x] => return x[gid + p]

/-- `13` entries. -/
def input : Float^[13] := Tensor.ofFn fun i => Float.ofNat i.val + 0.5

/-- A digest of the bits of a tensor. -/
def digest {m : Nat} (t : Float^[m]) : UInt64 :=
  (List.finRange m).foldl (fun h i => mixHash h t[i].toBits) 7

/-- The launch of `offK` at the offset `p` over `n` work items. -/
@[noinline] def offRun (p : Int) (n : Nat) : UInt64 :=
  digest (offK.runFlat (p, ()) (↑input, ()) [n])

/-! ### Verdicts

`offK` at the offset `p` over `13` work items of a buffer of `13`: in bounds at `p = 0`; at `p = 1` the last load is not,
so the C runs with its bounds tests. -/

/-- The buffers of `offK`. -/
def offIns : Ins Float offK.toKernel.sig.bufs := (↑input, ())

#guard Host.verdict offK.toKernel ((0 : Int), ()) offIns [13] [13] false == .i64In
#guard Host.verdict offK.toKernel ((1 : Int), ()) offIns [13] [13] false == .i64

/-! The verdict of a `Tensor.ofFnK` call site, from its function (`Tensor.ofFnKVerdict`). -/

/-- A map over the entries: in bounds by typing. -/
def twice (x : Float^[13]) : Host.Verdict := Tensor.ofFnKVerdict fun i : Fin 13 => x[i] * 2

/-- The next entry by a selection, at a literal size: in bounds. -/
def next (x : Float^[13]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin 13 => x[(⟨if i.val + 1 < 13 then i.val + 1 else 0, by split <;> omega⟩ : Fin 13)]

/-- The same at a size known at run time, as Lanyon's Maxwell: the analysis bounds the selected index by the hull of its
branches, `i + 1 ≤ n`, so the launch runs with bounds tests (the guard of the selection is not used: open,
`docs/design/kernels.md`). When this changes to `.i64In`, the gap is closed. -/
def nextN {n : Nat} (x : Float^[n]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin n => x[(⟨if i.val + 1 < n then i.val + 1 else 0, by split <;> omega⟩ : Fin n)]

#guard twice input == .i64In
#guard next input == .i64In
#guard nextN input == .i64

/-! ### The kernels of this module (`kernels_of%`) -/

namespace Given

/-- A launch of a kernel that is an argument: it is known when the definition is called only. -/
def runGiven (k : ElemKernel .real) (ps : Env Float k.sig.params) (ins : Ins Float k.sig.bufs) :
    Float^[axesSize [4] * Ty.real.outWidth] :=
  k.runFlat ps ins [4]

end Given

/-- A private helper that launches: found by the name it has in the source. -/
private def privTriple (x : Float^[13]) : Float^[13] := Tensor.ofFnK fun i => x[i] * 3

/-- The kernels that the declarations of this module launch: `offK`, by hand in `offRun`, and the kernel of the private
`privTriple`. (`child` launches through `offRun`; `twice`, `next`, `nextN` launch nothing.) -/
def mine : List (Lean.Name × Kernel) :=
  kernels_of% NumLean.Tests.KernelLang.Host.Fallbacks without NumLean.Tests.KernelLang.Host.Fallbacks.Given

#guard mine.map (·.1) ==
  [`NumLean.Tests.KernelLang.Host.Fallbacks.offRun, `NumLean.Tests.KernelLang.Host.Fallbacks.privTriple]
#guard (mine.map (fun (_, k) => k.toHostC .f64 .i32)).head? == some (offK.toKernel.toHostC .f64 .i32)

/-- error: kernels_of%: the kernels of 1 declarations cannot be read closed -/
#guard_msgs (substring := true) in
example : List (Lean.Name × Kernel) := kernels_of% NumLean.Tests.KernelLang.Host.Fallbacks.Given

/-! ### The children -/

-- A case is a closed term: extracted, it would be computed when the program starts, not when the case runs.
set_option compiler.extract_closed false in
/-- **The child** of the case `c`: runs it and prints what it counted. -/
def child (c : String) : IO Unit := do
  match c with
  | "interp" =>
    IO.println s!"before: {← interpretedLaunches}"
    let mut vs : Array UInt64 := #[]
    -- two offsets, so that the compiler does not share one launch between the two
    for p in [10 ^ 30, 10 ^ 30 + 1] do
      vs := vs.push (offRun p 4)
    IO.println s!"values: {vs}"
    IO.println s!"interpreted: {← interpretedLaunches}"
  | "tested" =>
    IO.println s!"before: {← Host.Jit.testedLaunches}"
    let mut vs : Array UInt64 := #[]
    for p in [1, 2, 1, 0] do
      vs := vs.push (offRun p 13)
    IO.println s!"values: {vs}"
    IO.println s!"tested: {← Host.Jit.testedLaunches}"
    IO.println s!"interpreted: {← interpretedLaunches}"
  | _ => throw <| IO.userError s!"no fallback case {c}"

/-- Runs the case `c` in a child process with the variables `env` (and none of those of the test). -/
def spawn (c : String) (env : List (String × String)) : IO IO.Process.Output := do
  let app ← IO.appPath
  let vars := ["NUMLEAN_JIT", "NUMLEAN_STRICT_COMPILED", "NUMLEAN_ALLOW_SEMANTICS"].map fun v => (v, env.lookup v)
  IO.Process.output { cmd := app.toString, env := (("NUMLEAN_TEST_FALLBACK_CHILD", some c) :: vars).toArray }

/-- Whether `sub` occurs in `s`. -/
def has (s sub : String) : Bool := (s.splitOn sub).length > 1

/-- The number of occurrences of `sub` in `s`. -/
def count (s sub : String) : Nat := (s.splitOn sub).length - 1

/-- **The test** (see the module documentation). -/
def run : IO Unit := do
  let fail (m : String) : IO Unit := throw <| IO.userError s!"Fallbacks: {m}"
  -- interpreted launches
  let o ← spawn "interp" []
  unless o.exitCode == 0 && has o.stdout "before: []" && has o.stdout "(host), 2)]" && count o.stdout "(host)" == 1 &&
      !has o.stderr "NumLean:" do
    fail s!"interp: two small refused launches are not counted once each, silently (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "interp" [("NUMLEAN_JIT", "warn")]
  unless o.exitCode == 0 && count o.stderr "runs the reference semantics" == 1 &&
      has o.stderr "(host) runs the reference semantics" && has o.stderr "not below 2^63" do
    fail s!"interp: under NUMLEAN_JIT=warn not one line with the reason (exit {o.exitCode}):\n{o.stderr}"
  let o ← spawn "interp" [("NUMLEAN_STRICT_COMPILED", "1")]
  unless o.exitCode == 1 && has o.stdout "before: []" && !has o.stdout "values:" &&
      has o.stderr "NUMLEAN_STRICT_COMPILED=1" && has o.stderr "(host) has no compiled code for this launch" do
    fail s!"interp: under NUMLEAN_STRICT_COMPILED=1 a small launch does not stop (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "interp" [("NUMLEAN_STRICT_COMPILED", "1"), ("NUMLEAN_ALLOW_SEMANTICS", "1")]
  unless o.exitCode == 0 && has o.stdout "values:" && has o.stderr "running the reference semantics" do
    fail s!"interp: the opt-in does not run a strict launch (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  -- launches with bounds tests
  let o ← spawn "tested" []
  unless o.exitCode == 0 && has o.stdout "before: []" && has o.stdout "parameters and the C" && has o.stdout ", 3)]" &&
      count o.stdout "parameters and the C" == 1 && has o.stdout "interpreted: []" && !has o.stderr "NumLean:" do
    fail s!"tested: three launches with bounds tests are not counted once each, silently (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "tested" [("NUMLEAN_JIT", "warn")]
  unless o.exitCode == 0 && count o.stderr "runs with bounds tests" == 1 && has o.stdout ", 3)]" do
    fail s!"tested: under NUMLEAN_JIT=warn not one line (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  IO.println "Fallbacks: launches with bounds tests are counted and reported under NUMLEAN_JIT=warn"
  IO.println "Fallbacks: small interpreted launches are counted, reported under NUMLEAN_JIT=warn, stopped under NUMLEAN_STRICT_COMPILED=1"

end NumLean.Tests.KernelLang.Host.Fallbacks
