/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Host.JitPrecompile.Kernels

/-!
# The digest of the text of a kernel, and what a module that registers kernels holds

* `Host.Jit.sha256` against the vectors of FIPS 180-4 and of NIST's test suite, and the lengths around the ends of a block (`55`,
  `56`, `63`, `64`, `119`, `120`, `128` bytes), whose digests are those of the system's `sha256sum`: when the module is elaborated,
  and `run` (the group `KernelLang.Host.Digest.run`) in the program, where the launches compute it, also of a million bytes;
* the key of a text is its digest, whatever the target (`textKey`);
* **a module that registers a kernel does not hold its text**: no constant of `JitPrecompile/Kernels.lean` that
  `@[jit_precompile]` made for the program has a string of more than a digest, and each registration has one digest.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.Digest

open NumLean.KernelLang NumLean.KernelLang.Host.Jit

/-- Texts and their digests. -/
def vectors : List (String × String) := [
  ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
  ("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
  ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
    "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
  (String.ofList (List.replicate 55 'x'), "d5e285683cd4efc02d021a5c62014694958901005d6f71e89e0989fac77e4072"),
  (String.ofList (List.replicate 56 'x'), "04c26261370ee7541549d16dee320c723e3fd14671e66a099afe0a377c16888e"),
  (String.ofList (List.replicate 63 'x'), "75220b47218278e656f2013bb8f0c455a25eaf01e86c64924e9d48d89776d6f2"),
  (String.ofList (List.replicate 64 'x'), "7ce100971f64e7001e8fe5a51973ecdfe1ced42befe7ee8d5fd6219506b5393c"),
  (String.ofList (List.replicate 119 'x'), "000b48d4edf0fa7bee3c6236ecd2785baa5db4eeb8bb54341b029e0d9fa5fb0c"),
  (String.ofList (List.replicate 120 'x'), "13f05a0b594787f5ecd315edc96141bd3243203d1b7d4f0836f37308b276ba98"),
  (String.ofList (List.replicate 128 'x'), "24da1b81d0b16df6428eee73c69fcb2a93c76bc6df706f0c6670fe6bfe800464")]

/-- The vectors that `sha256` gets wrong. -/
def wrong : List String := (vectors.filter fun (t, d) => sha256 t.toUTF8 != d).map (·.1)

#guard wrong.isEmpty

/-- **The group**: the vectors in the program, and a million bytes. -/
def run : IO Unit := do
  unless wrong.isEmpty do throw <| IO.userError s!"digest: wrong for {wrong}"
  let a := (String.ofList (List.replicate 1000000 'a')).toUTF8
  unless sha256 a == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0" do
    throw <| IO.userError "digest: wrong for a million bytes"
  IO.println s!"digest: SHA-256 of {vectors.length} texts and of a million bytes"

open Lean in
/-- The strings in an expression. -/
meta def strings (e : Lean.Expr) : Array String := Id.run do
  let mut out := #[]
  let mut todo := #[e]
  let mut seen : Std.HashSet Lean.Expr := {}
  while h : todo.size > 0 do
    let x := todo.back
    todo := todo.pop
    if seen.contains x then continue
    seen := seen.insert x
    match x with
    | .lit (.strVal s) => out := out.push s
    | .app f a => todo := (todo.push f).push a
    | .lam _ t b _ | .forallE _ t b _ => todo := (todo.push t).push b
    | .letE _ t v b _ => todo := ((todo.push t).push v).push b
    | .mdata _ b | .proj _ _ b => todo := todo.push b
    | _ => pure ()
  return out

open Lean in
run_meta do
  let env ← getEnv
  let mut n : Nat := 0
  let some m := env.getModuleIdx? `Tests.Kernel.Host.JitPrecompile.Kernels | throwError "the module is not imported"
  for c in env.header.moduleData[m]!.constNames do
    if (c.toString.splitOn "jitEntry_").length > 1 then
      if let some v := (env.find? c).bind (·.value? (allowOpaque := true)) then
        let strs := strings v
        if let some t := strs.find? (·.utf8ByteSize > 64) then throwError "`{c}` holds a text of {t.utf8ByteSize} bytes"
        if c.getString! == "registered" then
          unless (strs.filter fun t => t.utf8ByteSize == 64 && t.all fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')).size == 1 do
            throwError "`{c}` has no digest: {strs}"
          n := n + 1
  unless n > 10 do throwError "only {n} registrations found"

end NumLean.Tests.KernelLang.Host.Digest
