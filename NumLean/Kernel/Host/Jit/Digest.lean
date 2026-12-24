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

It is a Lean function, not C, because a module is compiled with the interpreter where the native code of NumLean is
not loaded (the library itself), and there it has to give the same digest as in a program. That it is SHA-256 is
tested against the vectors of the standard (`Tests/Kernel/Host/Digest.lean`), not proved; what is assumed of it is in
the docstring of `Host.Jit.registerDigest`.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

namespace Sha256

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

/-- Sixteen words of the message schedule. -/
structure Words where
  (w0 w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 : UInt32)

/-- The sixteen words of the block at the position `p`. -/
def Words.read (m : ByteArray) (p : Nat) : Words :=
  ⟨wordAt m p, wordAt m (p + 4), wordAt m (p + 8), wordAt m (p + 12),
    wordAt m (p + 16), wordAt m (p + 20), wordAt m (p + 24), wordAt m (p + 28),
    wordAt m (p + 32), wordAt m (p + 36), wordAt m (p + 40), wordAt m (p + 44),
    wordAt m (p + 48), wordAt m (p + 52), wordAt m (p + 56), wordAt m (p + 60)⟩

/-- The word `t + 16` of the schedule from the words `t`, `t + 1`, `t + 9`, `t + 14`. -/
@[inline] def expand (x0 x1 x9 x14 : UInt32) : UInt32 :=
  x0 + (rotr x1 7 ^^^ rotr x1 18 ^^^ (x1 >>> 3)) + x9 + (rotr x14 17 ^^^ rotr x14 19 ^^^ (x14 >>> 10))

/-- The next sixteen words of the schedule. -/
def Words.next (w : Words) : Words :=
  let v0 := expand w.w0 w.w1 w.w9 w.w14
  let v1 := expand w.w1 w.w2 w.w10 w.w15
  let v2 := expand w.w2 w.w3 w.w11 v0
  let v3 := expand w.w3 w.w4 w.w12 v1
  let v4 := expand w.w4 w.w5 w.w13 v2
  let v5 := expand w.w5 w.w6 w.w14 v3
  let v6 := expand w.w6 w.w7 w.w15 v4
  let v7 := expand w.w7 w.w8 v0 v5
  let v8 := expand w.w8 w.w9 v1 v6
  let v9 := expand w.w9 w.w10 v2 v7
  let v10 := expand w.w10 w.w11 v3 v8
  let v11 := expand w.w11 w.w12 v4 v9
  let v12 := expand w.w12 w.w13 v5 v10
  let v13 := expand w.w13 w.w14 v6 v11
  let v14 := expand w.w14 w.w15 v7 v12
  let v15 := expand w.w15 v0 v8 v13
  ⟨v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15⟩

/-- A round with the constant `k` and the word `w`. -/
@[inline] def State.round (s : State) (k w : UInt32) : State :=
  let t1 := s.h + (rotr s.e 6 ^^^ rotr s.e 11 ^^^ rotr s.e 25) + ((s.e &&& s.f) ^^^ (~~~s.e &&& s.g)) + k + w
  let t2 := (rotr s.a 2 ^^^ rotr s.a 13 ^^^ rotr s.a 22) + ((s.a &&& s.b) ^^^ (s.a &&& s.c) ^^^ (s.b &&& s.c))
  ⟨t1 + t2, s.a, s.b, s.c, s.d + t1, s.e, s.f, s.g⟩

/-- The rounds `0, …, 15`, `w` the words `0, …` of the schedule. (Written out: the compiled code has no array, no
counter and no allocation but its result.) -/
def State.first (s : State) (w : Words) : State :=
  s |>.round 0x428a2f98 w.w0 |>.round 0x71374491 w.w1 |>.round 0xb5c0fbcf w.w2 |>.round 0xe9b5dba5 w.w3
    |>.round 0x3956c25b w.w4 |>.round 0x59f111f1 w.w5 |>.round 0x923f82a4 w.w6 |>.round 0xab1c5ed5 w.w7
    |>.round 0xd807aa98 w.w8 |>.round 0x12835b01 w.w9 |>.round 0x243185be w.w10 |>.round 0x550c7dc3 w.w11
    |>.round 0x72be5d74 w.w12 |>.round 0x80deb1fe w.w13 |>.round 0x9bdc06a7 w.w14 |>.round 0xc19bf174 w.w15

/-- The rounds `16, …, 31`, `w` the words `16, …` of the schedule. (Written out: the compiled code has no array, no
counter and no allocation but its result.) -/
def State.second (s : State) (w : Words) : State :=
  s |>.round 0xe49b69c1 w.w0 |>.round 0xefbe4786 w.w1 |>.round 0x0fc19dc6 w.w2 |>.round 0x240ca1cc w.w3
    |>.round 0x2de92c6f w.w4 |>.round 0x4a7484aa w.w5 |>.round 0x5cb0a9dc w.w6 |>.round 0x76f988da w.w7
    |>.round 0x983e5152 w.w8 |>.round 0xa831c66d w.w9 |>.round 0xb00327c8 w.w10 |>.round 0xbf597fc7 w.w11
    |>.round 0xc6e00bf3 w.w12 |>.round 0xd5a79147 w.w13 |>.round 0x06ca6351 w.w14 |>.round 0x14292967 w.w15

/-- The rounds `32, …, 47`, `w` the words `32, …` of the schedule. (Written out: the compiled code has no array, no
counter and no allocation but its result.) -/
def State.third (s : State) (w : Words) : State :=
  s |>.round 0x27b70a85 w.w0 |>.round 0x2e1b2138 w.w1 |>.round 0x4d2c6dfc w.w2 |>.round 0x53380d13 w.w3
    |>.round 0x650a7354 w.w4 |>.round 0x766a0abb w.w5 |>.round 0x81c2c92e w.w6 |>.round 0x92722c85 w.w7
    |>.round 0xa2bfe8a1 w.w8 |>.round 0xa81a664b w.w9 |>.round 0xc24b8b70 w.w10 |>.round 0xc76c51a3 w.w11
    |>.round 0xd192e819 w.w12 |>.round 0xd6990624 w.w13 |>.round 0xf40e3585 w.w14 |>.round 0x106aa070 w.w15

/-- The rounds `48, …, 63`, `w` the words `48, …` of the schedule. (Written out: the compiled code has no array, no
counter and no allocation but its result.) -/
def State.fourth (s : State) (w : Words) : State :=
  s |>.round 0x19a4c116 w.w0 |>.round 0x1e376c08 w.w1 |>.round 0x2748774c w.w2 |>.round 0x34b0bcb5 w.w3
    |>.round 0x391c0cb3 w.w4 |>.round 0x4ed8aa4a w.w5 |>.round 0x5b9cca4f w.w6 |>.round 0x682e6ff3 w.w7
    |>.round 0x748f82ee w.w8 |>.round 0x78a5636f w.w9 |>.round 0x84c87814 w.w10 |>.round 0x8cc70208 w.w11
    |>.round 0x90befffa w.w12 |>.round 0xa4506ceb w.w13 |>.round 0xbef9a3f7 w.w14 |>.round 0xc67178f2 w.w15

/-- The state after the `n` blocks from the position `p` on. -/
def blocks (m : ByteArray) : (n p : Nat) → State → State
  | 0, _, s => s
  | n + 1, p, s =>
    let w1 := Words.read m p
    let w2 := w1.next
    let w3 := w2.next
    let r := (((s.first w1).second w2).third w3).fourth w3.next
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
