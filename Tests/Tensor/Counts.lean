/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import NumLean.Tensor.Counts
public import Tests.Kernel.Util

/-!
# Tests of the offsets from counts and the compaction by a mask (`Tensor/Counts.lean`)

`Counts.run`: the table of `Offsets.ofCounts` against the running sums of the counts, for counts of several sizes
and widths (the storage of an `IndexArray` follows its largest entry: wide counts of `2 ^ 33` to `2 ^ 62`), and at
the totals where the table changes its entry type (`2 ^ 31`, `USize.size`); the rank table of a mask and the compaction of
a `Float` vector against `List.filter`.
-/

@[expose] public section

namespace NumLean.Tests.Counts

open NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- Counts below `w`, from a seed: below `10^6` at most (the `% 1000003`), so a small store whatever `w`. -/
def countsOf (n w seed : Nat) : Array Nat :=
  (Array.range n).map fun i => (i * 2654435761 + seed * 40503) % 1000003 % w

/-- Counts below `w`, from a seed, of the full range below `w`: up to `2 ^ 40` and more, a `UInt64` or `Nat` store. -/
def wideCountsOf (n w seed : Nat) : Array Nat :=
  (Array.range n).map fun i => (i * 2654435761 + seed * 40503) * 2654435761 % w

/-- The table of `Offsets.ofCounts` of the counts `a` against their running sums. -/
def arrayCase (name : String) (a : Array Nat) : IO Unit := do
  let c : IndexArray a.size := IndexArray.ofArray a
  let o := Offsets.ofCounts c
  let (pre, tot) := a.foldl (fun (p, t) x => (p.push t, t + x)) ((#[] : Array Nat), 0)
  check (countsTotal c == tot) s!"counts {name}: total {countsTotal c}, expected {tot}"
  for h : i in [0:a.size] do
    have hi : i < a.size := h.2.1
    check (o.start ⟨i, hi⟩ == pre[i]!) s!"counts {name}: start {i} is {o.start ⟨i, hi⟩}, expected {pre[i]!}"
    check (o.segmentLength ⟨i, hi⟩ == a[i]) s!"counts {name}: length {i}"
  check (o.table[a.size] == tot) s!"counts {name}: last entry"

def countsCase (n w : Nat) : IO Unit := arrayCase s!"{n} below {w}" (countsOf n w 7)

def maskCase (n k : Nat) : IO Unit := do
  let mask : Fin n → Bool := fun i => (i.val * 7 + 3) % k == 0
  let x : Float^[n] := Tensor.ofFn fun i => i.val.toFloat + 0.5
  let kept := (List.finRange n).filter (mask ·)
  let y := compact x mask
  check (countsTotal (maskCounts mask) == kept.length) s!"mask {n}/{k}: {countsTotal (maskCounts mask)} kept, expected {kept.length}"
  let ys := (List.finRange (countsTotal (maskCounts mask))).map fun r => y[r]
  check (ys == kept.map fun i => x[i]) s!"mask {n}/{k}: compaction"
  let o := Offsets.ofMask mask
  let mut rank := 0
  for h : i in [0:n] do
    have hi : i < n := h.2.1
    check (o.start ⟨i, hi⟩ == rank) s!"mask {n}/{k}: rank of {i}"
    if mask ⟨i, hi⟩ then rank := rank + 1

def run : IO Unit := do
  for (n, w) in [(0, 1), (1, 1), (1, 5), (17, 2), (1000, 3), (1000, 70000), (100000, 5), (5000, 2 ^ 33)] do
    countsCase n w
  -- wide counts: a `UInt64` store of the counts (and a `Nat` store past `2 ^ 63`), a `UInt64` table
  for (n, w) in [(5000, 2 ^ 33), (1000, 2 ^ 40), (3, 2 ^ 62)] do
    arrayCase s!"{n} wide below {w}" (wideCountsOf n w 7)
  -- the totals at the thresholds of the table: `UInt32` up to `2 ^ 31 - 1`, `UInt64` below `USize.size`, the formula
  -- from there
  for a in [#[2 ^ 31 - 2], #[2 ^ 31 - 1], #[2 ^ 31], #[2 ^ 32], #[1, 2 ^ 31 - 2], #[2 ^ 30, 2 ^ 30], #[2 ^ 33, 1, 2 ^ 40],
      #[2 ^ 63 - 1], #[2 ^ 63, 2 ^ 63], #[2 ^ 64 - 1], #[2 ^ 64 - 1, 1], #[2 ^ 64, 3, 2 ^ 70]] do
    arrayCase s!"{a}" a
  for (n, k) in [(0, 2), (1, 1), (1, 2), (100, 3), (100, 1), (100, 101), (65537, 5)] do maskCase n k
  IO.println "Counts: offsets and compaction ok"

end NumLean.Tests.Counts
