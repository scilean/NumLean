/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

/-!
# The digest of a text: SHA-256

`Host.Jit.sha256 b` is the SHA-256 digest (FIPS 180-4) of the bytes `b`, 64 hexadecimal digits. It is the key of the C text of a
kernel (`Host.Jit.hashText`): a module that registers a kernel stores the digest of the text and not the text, which can
have megabytes (`Host/Jit/Register.lean`).

It is a Lean function, not C, because a module is compiled with the interpreter where the native code of NumLean is not loaded (the
library itself), and there it has to give the same digest as in a program. That it is SHA-256 is tested against the vectors
of the standard (`Tests/Kernel/Host/Digest.lean`), not proved; what is assumed of it is in the docstring of
`Host.Jit.registerDigest`.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

namespace Sha256

/-- The constants of the rounds. -/
def roundConstants : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]

/-- The state of the digest: eight words. -/
structure State where
  (a b c d e f g h : UInt32)

/-- The state before the first block. -/
def State.initial : State :=
  ⟨0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19⟩

/-- `x` rotated to the right by `n` bits, `0 < n < 32`. -/
@[inline] def rotr (x n : UInt32) : UInt32 := (x >>> n) ||| (x <<< (32 - n))

/-- The word of the four bytes from the position `i` on, the first one the highest. -/
@[inline] def wordAt (m : ByteArray) (i : Nat) : UInt32 :=
  ((m.get! i).toUInt32 <<< 24) ||| ((m.get! (i + 1)).toUInt32 <<< 16) |||
    ((m.get! (i + 2)).toUInt32 <<< 8) ||| (m.get! (i + 3)).toUInt32

/-- The message with its padding: the byte `0x80`, zeros, and the number of bits in the last eight bytes, up to a multiple of 64
bytes. -/
def pad (m : ByteArray) : ByteArray :=
  let bits := (8 * m.size).toUInt64
  let zeros := (119 - m.size % 64) % 64
  let m := zeros.fold (fun _ _ m => m.push 0) (m.push 0x80)
  (List.range 8).foldl (fun m k => m.push (bits >>> (56 - 8 * k).toUInt64).toUInt8) m

/-- The rounds from `t` on, `n` of them, from the working variables `a, …, h`; `w0, …, w15` are the words `t, …, t + 15` of the
message schedule, which is computed as the rounds go (no array: the words are arguments, so the compiled loop is on registers). -/
def rounds : (n t : Nat) → (a b c d e f g h : UInt32) →
    (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 : UInt32) → State
  | 0, _, a, b, c, d, e, f, g, h, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ => ⟨a, b, c, d, e, f, g, h⟩
  | n + 1, t, a, b, c, d, e, f, g, h, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15 =>
    let t1 := h + (rotr e 6 ^^^ rotr e 11 ^^^ rotr e 25) + ((e &&& f) ^^^ (~~~e &&& g)) + roundConstants[t]! + w0
    let t2 := (rotr a 2 ^^^ rotr a 13 ^^^ rotr a 22) + ((a &&& b) ^^^ (a &&& c) ^^^ (b &&& c))
    rounds n (t + 1) (t1 + t2) a b c (d + t1) e f g w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15
      (w0 + (rotr w1 7 ^^^ rotr w1 18 ^^^ (w1 >>> 3)) + w9 + (rotr w14 17 ^^^ rotr w14 19 ^^^ (w14 >>> 10)))

/-- The state after the `n` blocks from the position `p` on. -/
def blocks (m : ByteArray) : (n p : Nat) → State → State
  | 0, _, s => s
  | n + 1, p, s =>
    let r := rounds 64 0 s.a s.b s.c s.d s.e s.f s.g s.h (wordAt m p) (wordAt m (p + 4)) (wordAt m (p + 8))
      (wordAt m (p + 12)) (wordAt m (p + 16)) (wordAt m (p + 20)) (wordAt m (p + 24)) (wordAt m (p + 28))
      (wordAt m (p + 32)) (wordAt m (p + 36)) (wordAt m (p + 40)) (wordAt m (p + 44)) (wordAt m (p + 48))
      (wordAt m (p + 52)) (wordAt m (p + 56)) (wordAt m (p + 60))
    blocks m n (p + 64) ⟨s.a + r.a, s.b + r.b, s.c + r.c, s.d + r.d, s.e + r.e, s.f + r.f, s.g + r.g, s.h + r.h⟩

/-- The eight hexadecimal digits of `x`. -/
def hex (x : UInt32) : String :=
  String.ofList ((List.range 8).reverse.map fun i => Nat.digitChar ((x >>> (4 * i).toUInt32) &&& 15).toNat)

end Sha256

open Sha256 in
/-- **The SHA-256 digest of the bytes `m`**, 64 hexadecimal digits. -/
def sha256 (m : ByteArray) : String :=
  let m := pad m
  let s := blocks m (m.size / 64) 0 .initial
  String.join ([s.a, s.b, s.c, s.d, s.e, s.f, s.g, s.h].map hex)

end NumLean.KernelLang.Host.Jit
