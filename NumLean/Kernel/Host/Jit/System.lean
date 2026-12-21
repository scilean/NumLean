/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Text

/-!
# The system side of the host JIT: the compiler, the cache, the locks, the loading

**Everything of the JIT that depends on the operating system is here and in `c/numlean_jit.c`** (Linux x86-64: a
port to macOS or Windows changes these two files). The rest of the JIT (`Jit/Text.lean`, `Jit/Launch.lean`, the
call sites) calls `resolve` and the `extern`s below.

**Resolving a text** (`resolve name p t text`, at the first launch of a cell): the entry of the text of a kernel
(`numlean_jit_entry`, `Host.Jit.text`) at the CPU target `t`, as an address, under the key of the text (its hash,
`hashText`, `textKey`):

1. the table of the process (`find`): keys (with the target) to entries: of the libraries loaded at run time, **with their
   texts**, found only for the same text (compared byte for byte), so two texts of one key do not meet; and of the kernels
   that a module registers when it is initialised, by the key alone (`Host/Jit/Register.lean`);
2. under the lock of the key in the process (`keyLock`: two threads that miss on the same key wait for each other,
   two keys do not), the table again; then, under a lock of the file `D.lock` (`flock`: two processes do not both
   compile one key), the cache on disk, `$XDG_CACHE_HOME/numlean/jit/` (else `~/.cache/numlean/jit/`): the shared
   library `D.so` (and its source `D.c`, for the reader; not compared), `D` the hash of the key, the target, the
   compiler, where it finds its programs, and the flags (`diskKey`), loaded when the text that the library holds itself (`numlean_jit_text`,
   `textSymbol`) is the text of the kernel (compared byte for byte on the open library, `loadChecked`). **The
   directory is used only when it is private** (`cacheDir`: made `0700`; `dirPrivate`: it and its parents are the
   user's or root's and nobody else can write in them, but for a sticky directory such as `/tmp` above one of the
   user's): a library is opened (`dlopen`, which runs its constructors) before its text is compared, so a
   directory that another user can write would let that user run code in the process. Otherwise (and with neither
   `XDG_CACHE_HOME` nor `HOME`) the process compiles each text in a temporary directory of its own, removed once the
   library is loaded, and nothing is shared between processes;
3. else the text is compiled (with `textSymbol`) into a file of a name of its own, **opened there** (`loadChecked`:
   a path no library had, so the library open is the one just compiled, whatever `dlopen` keeps of other paths),
   then written to the disk (`fileSync`) and renamed to `D.so` (so a reader never sees half a library; one that was cut all
   the same is refused before the open, `loadChecked`), its source to `D.c`.

The compiler (`findCompiler`): `NUMLEAN_CC`, else the `clang` of the Lean toolchain (`lean --print-prefix`), else
`cc`; asked once per process, and run in an environment of its own (`compilerOutput`: four variables, of which `PATH` and
`LD_LIBRARY_PATH`, that choose the programs which run, are in the key). The setting `NUMLEAN_JIT` (`mode`): `on` (the default), `off` (nothing is compiled or
loaded at run time: a launch without a body runs as it does without the JIT), `warn` (the messages of the JIT on
standard error: a line per kernel compiled or loaded, a compilation that failed, a cache refused or compiled again;
in the default mode the JIT prints nothing, `note`). The targets of the CPU (`cpuTargets`): of `avx512f`, `avx2,fma` and the default
one those that it runs; the JIT compiles for the widest. `NUMLEAN_JIT_TARGET=default` leaves the default one only.

**What is trusted here** is part of the assumption of `Host.Jit.launchWith` (`Jit/Launch.lean`): clause (1)
(the body found for a text is the body of that text) and clause (3) (the compiler). The `extern`s are
`c/numlean_jit.c`; `Tests/Kernel/Host/JitCore.lean` calls each of them once (the C signature of an `extern` is not
checked by Lean). **`add` and `resolve` are `unsafe`**: a program could otherwise put any address into the table
under the text of a kernel. The compiler of the process (`ccSet`, `NUMLEAN_CC`) is the environment of the process,
as the compiler itself is (clause (3)).

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

/-! ### The C side (`c/numlean_jit.c`) -/

/-- The entry of the key in the table of the process: one that a module registered (`register`), or one of the JIT (`add`) when
its text is `text` (compared byte for byte); `0` when the table has no entry of the key, or one of the JIT with another text. -/
@[extern "numlean_jit_find"] opaque find (key : @& String) (text : @& String) : BaseIO USize

/-- The entry of the key, whose text is `text`, is `entry` from now on (the first entry of a key stays: a second `add`
of the key does nothing). `unsafe`: the address must be the entry of the text (only `resolve` adds). -/
@[extern "numlean_jit_add"] unsafe opaque add (key : @& String) (text : @& String) (entry : USize) : BaseIO Unit

/-- The entry of the key, of which no text is kept, is `entry` from now on (the first entry of a key stays): every text of the key
finds it. `unsafe`: the address must be the entry of the text of the key (only `registerDigest` calls it, which says what is
believed of the key, `Host/Jit/Register.lean`). -/
@[extern "numlean_jit_register"] unsafe opaque register (key : @& String) (entry : USize) : BaseIO Unit

/-- Make the directory `path` and those above it that are missing, each `0700` from its first moment, whatever the
umask (`mkdir`); a directory that exists stays as it is. An error shows in `dirPrivate`. -/
@[extern "numlean_jit_create_private_dir"] opaque createPrivateDir (path : @& String) : BaseIO Unit

/-- **The contents of the file are on the disk** when it returns (`fsync`); an error when the file cannot be opened. -/
@[extern "numlean_jit_file_sync"] opaque fileSync (path : @& String) : IO Unit

/-- **The directory `path` is private to the user of the process**: it and every directory above it are owned by
the user or by root and writable by their owner only, except a sticky directory (as `/tmp`) above a directory of
the user's. `path` must be the name that `realpath` gives (`IO.FS.realPath`): `false` for a relative path and for one
through a symbolic link, whose target may be below a directory that this walk does not see. `false` when it does not exist. A
directory that is private when it is checked is assumed to stay private while it is used: only its owner (the user,
or root) could change that, and neither is an adversary of the process. -/
@[extern "numlean_jit_dir_private"] opaque dirPrivate (path : @& String) : BaseIO Bool

/-- The CPU that runs has every feature of the comma-separated list `t` (`avx512f`, `avx2`, `fma`, …; a feature
that `c/numlean_jit.c` does not know: no). An action, not a value: another machine answers otherwise. -/
@[extern "numlean_jit_cpu_supports"] opaque cpuSupports (t : @& String) : BaseIO Bool

/-- **Take the lock of the key** in the process: a handle, released by `keyUnlock`. Two threads that take the lock
of one key wait for each other; locks of two keys are independent. -/
@[extern "numlean_jit_key_lock"] opaque keyLock (key : @& String) : BaseIO USize

/-- Release the lock of a key (the handle of `keyLock`). -/
@[extern "numlean_jit_key_unlock"] opaque keyUnlock (h : USize) : BaseIO Unit

/-- **Take the lock of a file** between processes (`flock`, exclusive; the file is created): a descriptor, released
by `fileUnlock`; an error when the file cannot be opened. -/
@[extern "numlean_jit_file_lock"] opaque fileLock (path : @& String) : IO USize

/-- Release the lock of a file (the descriptor of `fileLock`). -/
@[extern "numlean_jit_file_unlock"] opaque fileUnlock (fd : USize) : BaseIO Unit

/-- **Load a shared library of a JIT kernel** whose text is `text`: the file is checked to have every byte that its
headers speak of (`dlopen` of a library that was cut ends the process with SIGBUS), the library is opened (`dlopen`), and its entry
returned, given the functions of the process, **only if** the text the library holds itself (`numlean_jit_text`,
`numlean_jit_text_len`: `textSymbol`, appended to the source that is compiled) is exactly `text`. The comparison is
on the library that is open, so it holds whatever the files are: a library replaced on disk after the open is not
the one compared, and a `dlopen` that gives back a library the process loaded before (glibc does, for a path it
has loaded) is compared too. An error otherwise (the library closed). -/
@[extern "numlean_jit_load_checked"] opaque loadChecked (so : @& String) (text : @& String) : IO USize

/-- The number of kernels this process compiled (`0`), loaded from the cache on disk (`1`), refused at the load
because the text on disk was another (`2`). -/
@[extern "numlean_jit_count"] opaque count (i : USize) : BaseIO USize

/-- Count a compilation (`0`), a load from the disk (`1`) or a refusal (`2`). -/
@[extern "numlean_jit_count_add"] opaque countAdd (i : USize) : BaseIO Unit

/-- The compiler of the process, once found (`""` before). -/
@[extern "numlean_jit_cc_get"] opaque ccGet : BaseIO String

/-- Keep the compiler of the process (the first one kept stays). -/
@[extern "numlean_jit_cc_set"] opaque ccSet (cc : @& String) : BaseIO Unit

/-! ### Settings -/

/-- The setting `NUMLEAN_JIT`. -/
inductive Mode where
  /-- Compile and load at run time (the default). -/
  | on
  /-- Nothing at run time: a launch without a body runs as without the JIT. -/
  | off
  /-- As `on`, and the messages of the JIT on standard error (`note`). -/
  | warn
  deriving DecidableEq, Repr

/-- `NUMLEAN_JIT`: `off`, `warn`, else `on`. Read at every resolution (a resolution is slow anyway). -/
def mode : BaseIO Mode := do
  match ← IO.getEnv "NUMLEAN_JIT" with
  | some "off" => return .off
  | some "warn" => return .warn
  | _ => return .on

/-- **Every message of the JIT** goes through here, the one place that decides whether it is shown: on standard
error under `NUMLEAN_JIT=warn`, **nowhere otherwise** (the default `on` prints nothing, ever). A build-time `#eval`
turns standard error into a message of the module, so a line printed by default would break a `#guard_msgs` of a
package that launches a JIT kernel at build time. To show a line in the default mode again, or to write it to the
file descriptor `2` from C (which `#eval` does not capture; a new trusted site), change this function only. -/
def note (msg : String) : BaseIO Unit := do
  if (← mode) == .warn then discard <| (IO.eprintln msg).toBaseIO

/-- **The flags of the compilation**: those Lake compiles the C of NumLean with (`-O3 -DNDEBUG -mfma
-ffp-contract=off`, `lakefile.lean`), a shared library without the C library (`-nostdlib`: the text needs nothing
of it), and no stack protector (whose check would be a symbol of the C library). -/
def flags : Array String :=
  #["-O3", "-DNDEBUG", "-mfma", "-ffp-contract=off", "-fPIC", "-shared", "-nostdlib", "-fvisibility=hidden",
    "-fno-stack-protector", "-fstack-clash-protection", "-ffunction-sections", "-fdata-sections", "-w"]

/-- **The targets of the texts of the JIT**, the widest first, the default one (`""`) last: the only ones that a launch looks
up (`Host.Jit.findEntry`), and so the only ones that a module may compile a kernel for (`Host.Jit.registerEntry`). A CPU
that has a target of the list has those after it. Every target has the bits of the default one (`Host.Jit.text`). -/
def targets : List String := ["avx512f", "avx2,fma", ""]

/-- The targets that a CPU runs, the widest first; `supports` says whether it has every feature of a target. -/
def targetsOf (supports : String → Bool) : List String := targets.filter fun t => t.isEmpty || supports t

/-- **The targets of the CPU** of this process, the widest first (never empty); `NUMLEAN_JIT_TARGET=default` leaves the
default one only. An action: the list depends on the
machine and on the environment, so no value of the logic holds it. -/
def cpuTargets : BaseIO (List String) := do
  if (← IO.getEnv "NUMLEAN_JIT_TARGET") == some "default" then return [""]
  let has ← targets.filterM (cpuSupports ·)
  return targetsOf has.contains

/-- The widest target of the CPU of this process: the one that the JIT compiles for. -/
def theTarget : BaseIO String :=
  return (← cpuTargets).headD ""

/-- The file that the command `cmd` names: itself when it has a `/`, else the first file of that name in the directories
of `PATH` (a directory of that name is passed over); `cmd` when there is none. -/
def whichCommand (cmd : String) : IO String := do
  if cmd.contains '/' then return cmd
  for d in ((← IO.getEnv "PATH").getD "").splitOn ":" do
    let f := (d : System.FilePath) / cmd
    if !d.isEmpty && (← f.pathExists) && !(← f.isDir) then return f.toString
  return cmd

/-- The variables of the environment that the compiler is given (`compilerOutput`): where it finds its programs and its
shared libraries, the home directory, and the directory of its temporary files. -/
def compilerEnv : List String := ["PATH", "LD_LIBRARY_PATH", "HOME", "TMPDIR"]

/-- **The output of the compiler `cc`** on `args`, in an environment of the variables `compilerEnv` only. A compiler reads
many others that change what it makes (`CPATH`, `C_INCLUDE_PATH`, `GCC_EXEC_PREFIX`, `COMPILER_PATH`,
`CCC_OVERRIDE_OPTIONS`, …), of which the key of the disk (`diskKey`) knows nothing: a library made with them would be
loaded by every later process. Flags are given by a script named in `NUMLEAN_CC`: the key has its path, size and time. The
values of `PATH` and `LD_LIBRARY_PATH` are in the key too (`findCompiler`), since they choose the compiler that a script
calls and the assembler and linker that GCC calls. Not in the key: `HOME` and `TMPDIR`, and a program replaced under its
path, other than the file that `NUMLEAN_CC` names. -/
def compilerOutput (cc : String) (args : Array String) : IO IO.Process.Output := do
  let mut env : Array (String × Option String) := #[]
  for v in compilerEnv do
    if let some x ← IO.getEnv v then env := env.push (v, some x)
  IO.Process.output { cmd := cc, args := args, env := env, inheritEnv := false }

/-- The compiler: `NUMLEAN_CC`, else the `clang` of the Lean toolchain, else `cc`; and what identifies it in the key
of the disk, separated by a line break: the path of its file (`whichCommand`), its size and time of modification, and the
values of `PATH` and `LD_LIBRARY_PATH`. -/
def findCompiler : IO String := do
  let found ← ccGet
  if found != "" then return found
  let cc ← do
    match ← IO.getEnv "NUMLEAN_CC" with
    | some cc => if cc != "" then pure cc else fromLean
    | none => fromLean
  let id ← try
      let file ← whichCommand cc
      let md ← System.FilePath.metadata file
      pure s!"{file} {md.byteSize} {md.modified.sec}"
    catch _ => pure cc
  let var (v : String) : IO String := return s!"\n{v}={(← IO.getEnv v).getD ""}"
  ccSet (cc ++ "\n" ++ id ++ (← var "PATH") ++ (← var "LD_LIBRARY_PATH"))
  ccGet
where
  fromLean : IO String := do
    try
      let out ← IO.Process.output { cmd := "lean", args := #["--print-prefix"] }
      if out.exitCode == 0 then
        let p : System.FilePath := (out.stdout.trimAscii.toString : System.FilePath) / "bin" / "clang"
        if ← p.pathExists then return p.toString
      return "cc"
    catch _ => return "cc"

/-- The shared cache directory: `$XDG_CACHE_HOME/numlean/jit`, else `$HOME/.cache/numlean/jit`, else none. -/
def sharedCacheDir : IO (Option System.FilePath) := do
  let base ← do
    match ← IO.getEnv "XDG_CACHE_HOME" with
    | some d => if d != "" then pure (some (d : System.FilePath)) else home
    | none => home
  return base.map (· / "numlean" / "jit")
where
  home : IO (Option System.FilePath) := do
    return (← IO.getEnv "HOME").bind fun h => if h.isEmpty then none else some ((h : System.FilePath) / ".cache")

/-- Whether the refusal of the cache was reported in this process (`cacheDir`): one line per process. -/
initialize cacheNotice : IO.Ref Bool ← IO.mkRef false

/-- `rwx------`: the mode of the directories of the cache. -/
def ownerOnly : IO.FileRight := { user := { read := true, write := true, execution := true } }

/-- **The shared directory the JIT compiles into and loads from**: the cache (`sharedCacheDir`), by the name that
`realpath` gives. It is created if needed, with the missing directories above it (also `$XDG_CACHE_HOME`), each `0700`
(`createPrivateDir`; the umask `0002` of Debian and Ubuntu would leave them writable by the group); an older `numlean` and
`jit` of the user's are given that mode (`IO.setAccessRights`). Only when it is private to the user
(`dirPrivate`); `none` otherwise (a directory of another user, one that the group can write above it, neither
`XDG_CACHE_HOME` nor `HOME`): the process then compiles each text in a temporary directory of its own, removed once
its library is loaded (`resolveKeyed`), and keeps nothing between processes. A cache refused because it is not
private is reported once per process (`cacheNotice`, a `note`: under `NUMLEAN_JIT=warn`), naming the directory:
else every process would compile every kernel again, and nothing would say why. Called by a resolution that missed the table of the
process only (never with `NUMLEAN_JIT=off`), so never on the path of a launch. -/
def cacheDir : IO (Option System.FilePath) := do
  let some d ← sharedCacheDir | return none
  try
    createPrivateDir d.toString
    for p in [d.parent.getD d, d] do
      try IO.setAccessRights p ownerOnly catch _ => pure ()
    let real ← IO.FS.realPath d
    if ← dirPrivate real.toString then return some real
    if ← cacheNotice.modifyGet fun shown => (!shown, true) then
      note s!"NumLean JIT: the cache directory {d} is not private (it or a directory above it is another \
        user's, or the group or the others can write in it): compiled kernels are not kept between processes"
  catch _ => pure ()
  return none

/-- **The format of a library of the cache**, part of its key (`diskKey`): **bump it whenever the layout of the
library or the symbols that the load checks change** (`textSymbol`, `loadChecked`, the entry points of
`c/numlean_jit.c`), so that an entry of an older format is never found (it would be refused at every load and
compiled again). `2`: the library holds its text (`numlean_jit_text`, `numlean_jit_text_len`). `3`: it exports the entry
(`numlean_jit_entry`). `4`: the compiler was run in an environment of its own (`compilerOutput`). -/
def cacheFormat : String := "4"

/-- The key of the cache on disk: the hash of the format (`cacheFormat`), the key of the text, the target, the
compiler and the flags. -/
def diskKey (key t cc : String) : String :=
  hashText ("format " ++ cacheFormat ++ "\n" ++ key ++ "\n" ++ t ++ "\n" ++ cc ++ "\n" ++ " ".intercalate flags.toList)

/-- The key of the table of the process for a key and a target. -/
def tableKey (key t : String) : String := if t.isEmpty then key else key ++ "@" ++ t

/-- The name of a precision in the messages. -/
def precName : Prec → String
  | .f32 => "f32"
  | .f64 => "f64"

/-! ### Resolution -/

/-- **The run-time helpers of the compiler** (`cc -print-libgcc-file-name`: `libgcc.a`, or `libclang_rt.builtins.a`
of a clang): a library without the C library (`-nostdlib`) still needs them where the compiler calls a helper,
and the process that loads the library does not export them. Linked statically into the library; none when the compiler names no such file. -/
def runtimeLib (cc : String) : IO (Array String) := do
  try
    let out ← compilerOutput cc #["-print-libgcc-file-name"]
    let path := out.stdout.trimAscii.toString
    if out.exitCode == 0 && !path.isEmpty && (← (path : System.FilePath).pathExists) then return #[path]
    return #[]
  catch _ => return #[]

/-- **Compile `txt` in the directory `dir` and load it**: the source (`txt` and its own text, `textSymbol`) into
a temporary file of a name of its own, compiled into a library of a name of its own, **opened there**
(`loadChecked`: a path that no library had, so the library opened is the one just compiled), then renamed to `D.so`
and `D.c` (so a reader never sees half a library), in a directory that stays (`shared`) once it is on the disk (`fileSync`). Its entry; `0` when the compiler fails (the reason a `note`). Under the lock of the file `D.lock` when `dir` is shared. -/
def compileInto (name : String) (cc : String) (dir : System.FilePath) (dk txt : String) (shared : Bool := true) :
    IO USize := do
  let tag := s!"{dk}.{← IO.Process.getPID}.{← IO.rand 0 1000000000}"
  let tc := dir / (tag ++ ".c")
  let ts := dir / (tag ++ ".so")
  let drop : IO Unit := do
    try IO.FS.removeFile tc catch _ => pure ()
    try IO.FS.removeFile ts catch _ => pure ()
  IO.FS.writeFile tc (txt ++ textSymbol txt)
  let out ← compilerOutput cc (flags ++ #["-o", ts.toString, tc.toString] ++ (← runtimeLib cc))
  if out.exitCode != 0 then
    note s!"NumLean JIT: the compilation of `{name}` failed ({cc}):\n{out.stderr}"
    drop
    return 0
  let b ← try loadChecked ts.toString txt catch e => do drop; throw e
  -- published under the key: the library first (its contents before its name: else a machine that loses its power
  -- keeps the name of a file without them), then its source
  try
    if shared then fileSync ts.toString
    IO.FS.rename ts (dir / (dk ++ ".so"))
    IO.FS.rename tc (dir / (dk ++ ".c"))
  catch _ => drop
  return b

/-- **The entry of the text `txt` at the target `t` under the key `key`** (`textKey`): from the table of the process, else from the
cache on disk, else compiled (see the module documentation). `0` with `NUMLEAN_JIT=off`, and when the compilation or the load
fails (the reason a `note`, under `NUMLEAN_JIT=warn`). The key is an argument because the caller has it for all targets, and for the
test of two texts of one key (`Tests/Kernel/Host/JitCore.lean`). `unsafe`: it adds the entry to the table under the text (`add`). -/
unsafe def resolveKeyed (name : String) (p : Prec) (t : String) (txt : String) (key : String) : IO USize := do
  let tk := tableKey key t
  let b ← find tk txt
  if b != 0 then return b
  let md ← mode
  if md == .off then return 0
  let h ← keyLock tk
  try
    let b ← find tk txt
    if b != 0 then return b
    let ccId ← findCompiler
    let cc := (ccId.splitOn "\n").headD "cc"
    let t0 ← IO.monoNanosNow
    -- the body and whether it was loaded from the disk
    let (b, loaded) ← match ← cacheDir with
      | none => do
        -- no private cache: a directory of this process, removed once the library is loaded (the library stays
        -- mapped; nothing is left on the disk)
        let d ← IO.FS.createTempDir
        let b ← try compileInto name cc d "k" txt (shared := false) finally (try IO.FS.removeDirAll d catch _ => pure ())
        if b != 0 then countAdd 0
        pure (b, false)
      | some dir => do
        let dk := diskKey key t ccId
        let so := dir / (dk ++ ".so")
        let fd ← fileLock (dir / (dk ++ ".lock")).toString
        try
          -- the cache on disk, when the library is the library of the text of the kernel
          let fromDisk ← do
            if ← so.pathExists then
              try
                let b ← loadChecked so.toString txt
                countAdd 1
                pure (some b)
              catch e =>
                countAdd 2
                note s!"NumLean JIT: the cache of `{name}` ({so}) is not the text of the kernel: compiled again ({e})"
                pure none
            else pure none
          match fromDisk with
          | some b => pure (b, true)
          | none => do
            let b ← compileInto name cc dir dk txt
            if b != 0 then countAdd 0
            pure (b, false)
        finally
          fileUnlock fd
    if b == 0 then return 0
    if md == .warn then
      let t1 ← IO.monoNanosNow
      note s!"NumLean JIT: {if loaded then "loaded" else "compiled"} `{name}` at {precName p}\
        {if t.isEmpty then "" else s!" [{t}]"} in {(t1 - t0) / 1000000} ms"
    add tk txt b
    -- the first body of the key stays; another text under the key (a collision) keeps its own
    let b' ← find tk txt
    return (if b' != 0 then b' else b)
  catch e =>
    note s!"NumLean JIT: `{name}`: {e}"
    return 0
  finally
    keyUnlock h

/-- `resolveKeyed` under the digest of the text `txt` itself. `unsafe` as it is. -/
unsafe def resolve (name : String) (p : Prec) (t : String) (txt : String) : IO USize :=
  resolveKeyed name p t txt (hashText txt)

end NumLean.KernelLang.Host.Jit
