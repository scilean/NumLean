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
and widths (the storage of an `IndexArray` follows its largest entry); the rank table of a mask and the compaction of
a `Float` vector against `List.filter`.
-/

@[expose] public section

namespace NumLean.Tests.Counts

open NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- Counts below `w`, from a seed. -/
def countsOf (n w seed : Nat) : Array Nat :=
  (Array.range n).map fun i => (i * 2654435761 + seed * 40503) % 1000003 % w

def countsCase (n w : Nat) : IO Unit := do
  let a := countsOf n w 7
  let c : IndexArray a.size := IndexArray.ofArray a
  let o := Offsets.ofCounts c
  let (pre, tot) := a.foldl (fun (p, t) x => (p.push t, t + x)) ((#[] : Array Nat), 0)
  check (countsTotal c == tot) s!"counts {n} below {w}: total {countsTotal c}, expected {tot}"
  for h : i in [0:a.size] do
    have hi : i < a.size := h.2.1
    check (o.start ⟨i, hi⟩ == pre[i]!) s!"counts {n} below {w}: start {i} is {o.start ⟨i, hi⟩}, expected {pre[i]!}"
    check (o.segmentLength ⟨i, hi⟩ == a[i]) s!"counts {n} below {w}: length {i}"
  check (o.table[a.size] == tot) s!"counts {n} below {w}: last entry"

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
  for (n, k) in [(0, 2), (1, 1), (1, 2), (100, 3), (100, 1), (100, 101), (65537, 5)] do maskCase n k
  IO.println "Counts: offsets and compaction ok"

end NumLean.Tests.Counts
