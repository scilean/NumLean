/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import Lake
open Lake DSL

package «NumLean» where
  version := v!"0.1.0"
  license := "Apache-2.0"
  keywords := #["math"]
  leanOptions := #[
    ⟨`backward.do.legacy, false⟩
  ]
  -- `-mfma` lets clang compile `fma`/`fmaf` (`Float.fma`, `Float32.fma`) to an inline `vfmadd`; without it
  -- the x86-64 baseline has no FMA3 and the code calls libm, which is correct but slower.
  -- `-ffp-contract=off` is required together with it, so that clang never fuses an `a * b + c` of
  -- Lean code into an FMA: that would change the rounding the proofs assume.
  -- Binaries need an x86-64 CPU with FMA3 (Haswell or newer). Downstream packages must set the
  -- same flags (section 'Using NumLean from another Lake project' of `docs/README.md`).
  moreLeancArgs := #["-mfma", "-ffp-contract=off"]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.37.0-rc2"

/-- **The fork-join pool of the compiled host kernels** (`c/numlean_par.c`, `NumLean/Kernel/Host/Par.lean`): one
object file, compiled with the system C compiler `cc` (Lean's toolchain has no headers of the C library).
`-std=gnu11` and no `_FORTIFY_SOURCE`: the object is linked against the C library that Lean links programs with,
which is older than the headers of the system. The trace covers the header. -/
target numleanPar pkg : System.FilePath := do
  let src ← inputTextFile (pkg.dir / "c" / "numlean_par.c")
  let header := TextFilePath.mk (pkg.dir / "c" / "numlean_par.h")
  let withHeader := do return (← getLeanTrace).mix (← computeTrace header)
  buildO (pkg.buildDir / "c" / "numlean_par.o") src #["-I", (← getLeanIncludeDir).toString]
    #["-std=gnu11", "-fPIC", "-O2", "-U_FORTIFY_SOURCE", "-ffp-contract=off", "-pthread"] "cc" withHeader

/-- **The host JIT** (`c/numlean_jit.c`, `NumLean/Kernel/Host/Jit.lean`): the table of the process from keys to the
compiled code of kernels, the loading of code compiled at run time (`dlopen`, after comparing the C text on disk with
the text of the kernel), the locks of a key and of a file of the disk cache, the memo of kernels made at run time.
Built like `numleanPar`, without the assertions of `lean.h` (`-DNDEBUG`, as Lake compiles the C of the library): every launch
goes through it. -/
target numleanJit pkg : System.FilePath := do
  let src ← inputTextFile (pkg.dir / "c" / "numlean_jit.c")
  let header := TextFilePath.mk (pkg.dir / "c" / "numlean_par.h")
  let withHeader := do return (← getLeanTrace).mix (← computeTrace header)
  buildO (pkg.buildDir / "c" / "numlean_jit.o") src #["-I", (← getLeanIncludeDir).toString]
    #["-std=gnu11", "-fPIC", "-O2", "-DNDEBUG", "-U_FORTIFY_SOURCE", "-ffp-contract=off", "-pthread"] "cc" withHeader

-- `precompileLibrary`: the library is compiled into one shared library (`libNumLean_NumLean.so`), which Lake
-- loads for every module that imports it from outside of it (the tests, the benchmarks, a user's project). The
-- interpreter of Lean (`#eval`, `#guard`) then calls the compiled code of the library: the kernels that the library
-- registers, whose C exists only inside the C of their modules, run under `#eval` as in a program
-- (`Tests/Kernel/Host/EvalCompiled.lean`). It needs the shared libraries of the dependencies (Mathlib, Batteries,
-- ...), which Lake builds from their C on the first build. The modules of the library itself are elaborated without
-- it.
--
-- `moreLinkObjs`: the pool of the compiled host kernels (`numleanPar`) and the JIT (`numleanJit`) are in that shared library, and Lake links it
-- into every executable that imports a module of the library, in NumLean and in every package that requires NumLean
-- (Lake adds the `moreLinkObjs` of the library of every imported module): nothing is needed in the lakefile of such
-- a package. The JIT needs `dlopen`, which the C library has (glibc 2.34 and later).
lean_lib NumLean where
  precompileLibrary := true
  -- the linter of the JIT's call sites (`Kernel/Run/JitUnfold.lean`) is on inside NumLean only (`weak.`: the
  -- modules that do not import it ignore it); a package that imports NumLean has it off unless it sets it
  leanOptions := #[⟨`weak.linter.numlean.jitSites, true⟩]
  moreLinkObjs := #[numleanPar, numleanJit]

@[default_target]
lean_lib NumLeanAll where

lean_lib NumLean.Storage.Internal.Native where
  precompileModules := true

lean_lib NumLean.Scalar.Internal.FastLiterals where
  precompileModules := true

lean_lib NumLean.Scalar.Internal.ElementaryCalls where
  precompileModules := true

-- the digest of a C text (SHA-256 in Lean): the modules of the library that register kernels compute it when they are elaborated,
-- without the native code of the library
lean_lib NumLean.Kernel.Host.Jit.Digest where
  precompileModules := true

/-! ## The tuning tables of the build

The tuning table of the host (`NumLean/Kernel/TuningFiles.lean`, `NumLean/Kernel/Host/Tuning/Built.lean`) is fixed when
NumLean is built: the target `numleanTuningHost` reads the setting (`NUMLEAN_TUNING_HOST`, else `NUMLEAN_TUNING`:
unset or `default`, `native`, or a path) and the file it selects, and writes the built file
`.lake/numlean-tuning/host.txt`, which `Host.Tuning.Built` reads when it is elaborated. The target runs in every
`lake build` (it reads one file); the content of the built file is the trace of the library `NumLeanTuningBuilt`,
so a new setting rebuilds that module and, through it, every module that imports it, and nothing else. -/

/-- The setting of the tuning of a backend: `NUMLEAN_TUNING_<BACKEND>`, else `NUMLEAN_TUNING` (as
`NumLean.KernelLang.Tuning.envName`). -/
def tuningSetting (backend : String) : IO (Option String) := do
  match ← IO.getEnv ("NUMLEAN_TUNING_" ++ backend.toUpper) with
  | some v => return some v
  | none => IO.getEnv "NUMLEAN_TUNING"

/-- A device name made safe as a directory (as `NumLean.KernelLang.Tuning.sanitize`). -/
def tuningSanitize (s : String) : String :=
  let t := s.trimAscii.toString.map fun c => if c.isAlphanum || c == '.' || c == '-' || c == '_' then c else '_'
  if t.isEmpty then "unknown" else t

/-- The cache of the tuning files of this user (as `NumLean.KernelLang.Tuning.cacheDir`). -/
def tuningCacheDir : IO (Option System.FilePath) := do
  if let some d ← IO.getEnv "XDG_CACHE_HOME" then
    if d ≠ "" then return some (System.FilePath.mk d / "numlean")
  if let some h ← IO.getEnv "HOME" then
    if h ≠ "" then return some (System.FilePath.mk h / ".cache" / "numlean")
  return none

/-- The CPU of the machine that builds (as `NumLean.KernelLang.Host.Tuning.device`). -/
def tuningCpu : IO String := do
  try
    let text ← IO.FS.readFile "/proc/cpuinfo"
    for line in text.splitOn "\n" do
      if line.startsWith "model name" then
        match line.splitOn ":" with
        | _ :: rest => return (":".intercalate rest).trimAscii.toString
        | [] => pure ()
    return "cpu"
  catch _ => return "cpu"

/-- The tuning file of a directory of a CPU: `tuning-v2.txt` (the format of `Host.Tuning.spec`), else the
`tuning-v1.txt` of an older tuner, which the format 2 reads (it has no schedules: the default ones apply). -/
def tuningFileIn (dir : System.FilePath) : IO System.FilePath := do
  let v2 := dir / "tuning-v2.txt"
  if ← v2.pathExists then return v2
  let v1 := dir / "tuning-v1.txt"
  if ← v1.pathExists then return v1
  return v2

/-- **The built file of the host**: comments that name the setting, then, unless the setting is the default, the
section `@device *` with the text of the file that the setting selects. A path that names no file is an error of
the build; `native` without a file of this CPU in the cache is the default tables (the comment says so). -/
def hostTuningText : IO String := do
  let head := "# The tuning of the backend `host` for this build: written by NumLean's lakefile.lean (target\n" ++
    "# numleanTuningHost) from NUMLEAN_TUNING_HOST, else NUMLEAN_TUNING; read by NumLean.Kernel.Host.Tuning.Built.\n"
  let file (f : System.FilePath) (what : String) : IO String := do
    let text ← IO.FS.readFile f
    return head ++ s!"# setting: {what}, the file {f}\n@device *\n" ++ text
  let cpu := tuningSanitize (← tuningCpu)
  match ← tuningSetting "host" with
  | none | some "" | some "default" => return head ++ "# setting: default (the default tables)\n"
  | some "native" =>
    match ← tuningCacheDir with
    | some d =>
      let f ← tuningFileIn (d / "host" / cpu)
      if ← f.pathExists then file f "native"
      else return head ++ s!"# setting: native, but no file {f}: the default tables\n"
    | none => return head ++ "# setting: native, but neither XDG_CACHE_HOME nor HOME is set: the default tables\n"
  | some p =>
    let p : System.FilePath := p
    if ← p.isDir then
      let f ← tuningFileIn (p / "host" / cpu)
      unless ← f.pathExists do
        throw <| IO.userError s!"NumLean: the tuning setting names the directory {p}, which has no {f}"
      file f s!"the directory {p}"
    else
      unless ← p.pathExists do
        throw <| IO.userError s!"NumLean: the tuning setting names the file {p}, which does not exist"
      file p "a path"

/-- **The built file of the host tuning**: written (when its content changes) and traced by its content. -/
target numleanTuningHost pkg : System.FilePath := do
  let text ← hostTuningText
  let f := pkg.dir / ".lake" / "numlean-tuning" / "host.txt"
  IO.FS.createDirAll (pkg.dir / ".lake" / "numlean-tuning")
  -- written only when it changes (the nested actions of `&&` would both run: no `(← …) && (← …)`)
  let old ← if ← f.pathExists then some <$> IO.FS.readFile f else pure none
  unless old == some text do
    IO.FS.writeFile f text
  inputTextFile f

/-- The types of the tuning (`Kernel/TuningFiles.lean`, `Kernel/Host/Tuning.lean`): a library of their own, precompiled,
so that the library of the built tables can import them (their imports are Lean's only). -/
lean_lib NumLeanTuning where
  roots := #[`NumLean.Kernel.TuningFiles, `NumLean.Kernel.Host.Tuning]
  precompileModules := true

/-- The tables of the build (`Kernel/Host/Tuning/Built.lean`), whose trace is the built file. Declared after
`NumLeanTuning`, whose root `NumLean.Kernel.Host.Tuning` is a prefix of its module: Lake gives a module to the last
library that can build it. -/
lean_lib NumLeanTuningBuilt where
  roots := #[`NumLean.Kernel.Host.Tuning.Built]
  precompileModules := true
  extraDepTargets := #[`numleanTuningHost]

lean_exe floatArrayTensorBenchmark where
  root := `Benchmarks.FloatArrayTensorBenchmark
  supportInterpreter := true

lean_exe kernelMapBenchmark where
  root := `Benchmarks.KernelMapBenchmark
  supportInterpreter := true

lean_exe groupStageBenchmark where
  root := `Benchmarks.GroupStageBenchmark
  supportInterpreter := true

lean_exe elemSplitBenchmark where
  root := `Benchmarks.ElemSplitBenchmark
  supportInterpreter := true

lean_exe eulerStageBenchmark where
  root := `Benchmarks.EulerStageBenchmark
  supportInterpreter := true

lean_exe gemmBatchConjBenchmark where
  root := `Benchmarks.GemmBatchConjBenchmark
  supportInterpreter := true

lean_exe bufferBenchmark where
  root := `Benchmarks.BufferBenchmark
  supportInterpreter := true

lean_exe complex64GemvBenchmark where
  root := `Benchmarks.Complex64GemvBenchmark
  supportInterpreter := true

lean_exe prodIndexBenchmark where
  root := `Benchmarks.ProdIndexBenchmark
  supportInterpreter := true

lean_exe finIndexBench where
  root := `Benchmarks.FinIndexBench
  supportInterpreter := true

lean_exe scalarCompareBenchmark where
  root := `Benchmarks.ScalarCompareBenchmark
  supportInterpreter := true

lean_exe floorBenchmark where
  root := `Benchmarks.FloorBenchmark
  supportInterpreter := true

lean_exe fmaBenchmark where
  root := `Benchmarks.FmaBenchmark
  supportInterpreter := true

lean_exe doubleDoubleBenchmark where
  root := `Benchmarks.DoubleDoubleBenchmark
  supportInterpreter := true

lean_exe tensorOpsBenchmark where
  root := `Benchmarks.TensorOpsBenchmark
  supportInterpreter := true

lean_exe blas1FixedCostBenchmark where
  root := `Benchmarks.Blas1FixedCostBenchmark
  supportInterpreter := true

lean_exe sliceRangeOpsBenchmark where
  root := `Benchmarks.SliceRangeOpsBenchmark
  supportInterpreter := true

lean_exe copySliceBenchmark where
  root := `Benchmarks.CopySliceBenchmark
  supportInterpreter := true

lean_exe forAllBenchmark where
  root := `Benchmarks.ForAllBenchmark
  supportInterpreter := true

lean_exe shortRowBenchmark where
  root := `Benchmarks.ShortRowBenchmark
  supportInterpreter := true

lean_exe ndArrayPushBenchmark where
  root := `Benchmarks.NDArrayPushBenchmark
  supportInterpreter := true

lean_exe bucketBenchmark where
  root := `Benchmarks.BucketBenchmark
  supportInterpreter := true

lean_exe reserveBenchmark where
  root := `Benchmarks.ReserveBenchmark
  supportInterpreter := true

lean_lib Tools where

lean_exe numleanTune where
  root := `Tools.NumLeanTune

-- The benchmarks of the host backend of the kernel language (`Benchmarks/Kernel/Host/`): `lake exe hostTableBench`,
-- …; `Benchmarks/Kernel/Host/table.sh` writes the performance table. `Common` and `TableLayouts` are libraries
-- (the tuner of `Tools` imports them).
lean_lib Benchmarks.Kernel.Host.Common where

lean_lib Benchmarks.Kernel.Host.TableLayouts where

lean_exe hostTableBench where
  root := `Benchmarks.Kernel.Host.TableBench

lean_exe hostParBench where
  root := `Benchmarks.Kernel.Host.ParBench

lean_exe hostInstanceBench where
  root := `Benchmarks.Kernel.Host.InstanceBench

lean_exe hostLaunchBench where
  root := `Benchmarks.Kernel.Host.LaunchBench

lean_exe hostUserBench where
  root := `Benchmarks.Kernel.Host.UserBench

lean_exe hostComplexBench where
  root := `Benchmarks.Kernel.Host.ComplexBench

lean_exe hostScatterAddBench where
  root := `Benchmarks.Kernel.Host.ScatterAddBench

lean_exe hostCopyBench where
  root := `Benchmarks.Kernel.Host.CopyBench

lean_exe hostScanBench where
  root := `Benchmarks.Kernel.Host.ScanBench

lean_exe hostBlockUpdateBench where
  root := `Benchmarks.Kernel.Host.BlockUpdateBench

lean_exe hostMapBench where
  root := `Benchmarks.Kernel.Host.MapBench

lean_exe hostComplexMapBench where
  root := `Benchmarks.Kernel.Host.ComplexMapBench

lean_exe hostFillBench where
  root := `Benchmarks.Kernel.Host.FillBench

lean_exe cellIndexBenchmark where
  root := `Benchmarks.Kernel.Host.CellIndexBenchmark

lean_exe hostRealActionBench where
  root := `Tests.Interface.Complex64RealActionBench

@[test_driver]
lean_exe tests where
  root := `Tests

lean_lib Tests.Loop.HTupleRangeIterators where

lean_lib Tests.Loop.HTupleRangeRank3 where

lean_lib Tests.Index.TupleOrderNotation where

lean_lib Tests.Loop.ForAllNotation where

lean_lib Tests where

lean_lib Benchmarks.SmallTensor.Common where

lean_exe smallTensorFemBenchmark where
  root := `Benchmarks.SmallTensor.FemQuad
  supportInterpreter := true

lean_exe smallTensorP2PBenchmark where
  root := `Benchmarks.SmallTensor.P2P
  supportInterpreter := true

lean_exe idxStencilBenchmark where
  root := `Benchmarks.IdxStencilBenchmark
  supportInterpreter := true

lean_exe adaptiveFloatDetBenchmark where
  root := `Benchmarks.AdaptiveFloatDetBenchmark
  supportInterpreter := true

lean_exe sparseBenchmark where
  root := `Benchmarks.SparseBenchmark
  supportInterpreter := true

lean_exe indirectBenchmark where
  root := `Benchmarks.IndirectBenchmark
  supportInterpreter := true

lean_exe sparseIndexBench where
  root := `Benchmarks.SparseIndexBench
  supportInterpreter := true

lean_exe ofFnKBench where
  root := `Benchmarks.OfFnKBench
  supportInterpreter := true

lean_exe hostJitBench where
  root := `Benchmarks.Kernel.Host.JitBench

-- The launches of `KernelOps` at the host against the code compiled with the package, and their first launches.
lean_lib Benchmarks.Kernel.Host.KernelLaunchBench where
  globs := #[.submodules `Benchmarks.Kernel.Host.KernelLaunchBench]

lean_exe hostKernelLaunchBench where
  root := `Benchmarks.Kernel.Host.KernelLaunchBench

-- Time steps with several launches of `Tensor.ofFnK` on small grids (the kernels are those of Lanyon).
lean_lib Benchmarks.Kernel.Host.StepBench where
  globs := #[.submodules `Benchmarks.Kernel.Host.StepBench]

lean_exe hostStepBench where
  root := `Benchmarks.Kernel.Host.StepBench
