module

public import NumLean.Kernel.Run.Layout
public import NumLean.Kernel.Host.Ops
public import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gemm.Packed

/-!
# The fast matrix product on the host: tiles, on NumLean's layouts

`Host.gemmNewTile L alpha A amap B bmap`: the arguments of `Ops.gemmNew` (NumLean's `tensorGemmNew` without the
conjugation flags) and the codes `L : Host.TileCodes R`; **the same tensor as `Ops.gemmNew`**
(`Host.Lemmas.gemmNewTile_eq`, `Host/GemmFastLemmas.lean`), computed

* without a batch and with room for a tile (`Host.TileCodes.pick`): by tiles, `Host.Ops.tiledC` (one launch of
  `gemmTileC`, whose tiles store into the product), or from the work `Host.TileCodes.packFrom` on (a tuning entry)
  `Host.Ops.tiledCP`: `B` packed into panels first (`gemmPackB`), then the tiles read the panels (`gemmTileCP`);
* without a batch and smaller than a tile: entry by entry, `Host.Ops.entries` (one launch of `gemmEntryA`);
* with a batch: `gemmBatch`, one launch.

`Host.gemmTile L alpha beta A amap B bmap C cmap hc` is the product into a destination layout, the arguments of
`Ops.gemm` (NumLean's `tensorGemm`), **the same tensor as `Ops.gemm`** (`Host.Lemmas.gemmTile_eq`): the fresh
product, which is the result when the destination is row-major from position 0 and `beta` is not given, and is
put into the destination by one launch otherwise.

**An operand whose layout is row-major from position 0 is not gathered** (`Layout.plain`: a walk over its strides,
no list and no launch); another operand is gathered first (`Host.Ops.rowMajorBuf`). A transposed or strided
operand therefore costs one launch of `gatherN` more.

`Host.Tile R` is one size of tile with its compiled kernel; `Host.TileCodes R` is the three sizes of a
scalar (two for a CPU with AVX-512, one for 256-bit vectors), the flag of the CPU, the code of `gemmEntryA` and
the codes of the library (`Host/Codes.lean`); `Host.tiles32` and `Host.tiles64` (`Host/Lib.lean`) are the two
values.

**The integers of the tiles.** A launch runs the C with 64-bit integers also when the integers of the launch fit
32 bits (`Host.Compiled.runAt`, `Verdict.to64`). The C compiler loads the 48 consecutive entries of a row of `B` as
three vectors from that text, and one by one (`vgatherdps`) from the text with 32-bit integers, whose wrapping
index arithmetic hides that they are consecutive; measured 5 times faster (`gemmTile8x48` at `1000 x 1000`,
`Float32`: 300 against 40 to 75 GFLOP/s).

`Layout.plain` and its specification are in `Run/Layout.lean`. Proof obligation kept here:
`Host.numel_of_batch_one` (without a batch the product has the entries of one matrix), for the type of
`Host.gemmNewTile`. The theorems are in `Host/GemmFastLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Host

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-! ### The codes of the tiles -/

/-! ### The launches -/

namespace Ops

variable {q : Rank} {shape : Shape q}

/-- `Gemm.tiledC` with the compiled launch: **`alpha` times the product of two
row-major matrices, by tiles stored into the product**, the entry `(i, j)` at `i * J + j`. -/
def tiledC (T : Tile R) (I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin (I * J)) :=
  T.code.run ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (B, ()))
    [(J + T.tn - 1) / T.tn, (I + T.tm - 1) / T.tm] Host.Compiled.zeroT
    (Gemm.Lemmas.tileC_independent T.tm T.tn I J K _ _ alpha A.view B.view (I * J))

/-- `Gemm.packB` with the compiled launch: **the panels of `B`** for the tiles `T`. -/
def packB (T : Tile R) (J K : Nat) (B : AnyBuf R .real) : Tensor R (Fin ((J + T.tn - 1) / T.tn * K * T.tn)) :=
  T.pack.run ((J : Int), ((K : Int), ())) (B, ()) [K, (J + T.tn - 1) / T.tn] Host.Compiled.zeroT
    (Gemm.Lemmas.packB_independent T.tn J K _ B.view _)

/-- `Gemm.tiledCP` with the compiled launches: **`tiledC` on the panels of `B`**, the rows of tiles in blocks of
about `mb` (`Gemm.rowBlocks`), the same tensor (`Gemm.Lemmas.getElem_tiledCP`); two launches. -/
def tiledCP (T : Tile R) (mb I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin (I * J)) :=
  T.pcode.run ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (AnyBuf.ofTensor (packB T J K B), ()))
    [(Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).1, (J + T.tn - 1) / T.tn,
      (Gemm.rowBlocks ((I + T.tm - 1) / T.tm) mb).2] Host.Compiled.zeroT
    (Gemm.Lemmas.tileCP_independent T.tm T.tn I J K _ _ _ alpha A.view (AnyBuf.ofTensor (packB T J K B)).view
      (I * J))

/-- **The tiles of a product of `I J K` multiply-adds**: on packed panels of `B` from the work `L.packFrom` on
(`tiledCP`, the rows of tiles in blocks of about `L.rowBlock`), else reading `B` itself (`tiledC`). The same tensor
either way. -/
def tiledAuto (L : TileCodes R) (T : Tile R) (I J K : Nat) (alpha : R) (A B : AnyBuf R .real) :
    Tensor R (Fin (I * J)) :=
  if L.packFrom ≤ I * J * K then tiledCP T L.rowBlock I J K alpha A B else tiledC T I J K alpha A B

/-- `Gemm.entries` with the compiled launch: **`alpha` times the product of two row-major matrices, entry by
entry**. -/
def entries (c : Code gemmEntryA.toKernel R) (I J K : Nat) (alpha : R) (A B : AnyBuf R .real) :
    Tensor R (Fin I × Fin J) :=
  gemmEntryA.runHost c ((K : Int), (alpha, ())) (A, (B, ())) (Fin I × Fin J)

/-- **An operand as a row-major buffer**: the tensor itself when its layout is row-major from position `0`
(`Layout.plain`), else its entries gathered through the layout (one launch). Read inside the shape, both are the
gathered tensor (`Host.Ops.Lemmas.read_rowMajorBuf`). -/
def rowMajorBuf (L : LibCodes R) {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) : AnyBuf R .real :=
  if Layout.plain xmap then AnyBuf.ofTensor xs else AnyBuf.ofTensor (gather L xs xmap)

end Ops

variable {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}

/-- Without a batch, the entries of the product are the entries of one matrix. -/
theorem numel_of_batch_one (hb : bs.numel = 1) : is.numel * js.numel = (bs.prod (is.prod js)).numel := by
  show _ = bs.numel * (is.numel * js.numel)
  rw [hb, Nat.one_mul]

/-- **The product through layouts of any rank on the host, by tiles**: what `Ops.gemmNew` computes
(`Host.Lemmas.gemmNewTile_eq`), into a fresh row-major tensor. Without a batch: by the tiles of
`Host.TileCodes.pick`, or entry by entry for a matrix without room for a tile; with a batch: `gemmBatch`. An
operand with a row-major layout from position `0` is not gathered. -/
def gemmNewTile (L : TileCodes R) {an bn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) :
    R^[(bs.prod (is.prod js)).numel] :=
  if hb : bs.numel = 1 then
    match L.pick is.numel js.numel with
    | some T =>
      (Ops.tiledAuto L T is.numel js.numel ks.numel alpha (Ops.rowMajorBuf L.lib A amap)
        (Ops.rowMajorBuf L.lib B bmap)).reindex (J := Fin (bs.prod (is.prod js)).numel) (numel_of_batch_one hb)
    | none =>
      (Ops.entries L.entry is.numel js.numel ks.numel alpha (Ops.rowMajorBuf L.lib A amap)
        (Ops.rowMajorBuf L.lib B bmap)).reindex (J := Fin (bs.prod (is.prod js)).numel) (numel_of_batch_one hb)
  else
    gemmBatch.runHost L.lib.gemmBatch ((is.numel : Int), ((js.numel : Int), ((ks.numel : Int), (alpha, ()))))
      (Ops.rowMajorBuf L.lib A amap, (Ops.rowMajorBuf L.lib B bmap, ())) (Fin (bs.prod (is.prod js)).numel)

/-- **The product through layouts into a destination layout on the host, by tiles**: what `Ops.gemm` computes
(`Host.Lemmas.gemmTile_eq`), the arguments of NumLean's `tensorGemm` (without the conjugation flags). The fresh
product is `Host.gemmNewTile`; it is the result itself when the destination is row-major from position `0`, has
the size of the product and there is no `beta` (nothing is copied), and is put into `C` through `cmap` by one
launch otherwise (`Host.Ops.scatterOpt`: overwriting, or `β * C + product`, fused, in place). -/
def gemmTile (L : TileCodes R) {an bn cn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : R^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hc : cmap.Injective) : R^[cn] :=
  match beta with
  | none =>
    if h : Layout.plain cmap = true ∧ (bs.prod (is.prod js)).numel = cn then
      (gemmNewTile L alpha A amap B bmap).reindex (J := Fin cn) h.2
    else Ops.scatterOpt L.lib none (gemmNewTile L alpha A amap B bmap) C cmap hc
  | some β => Ops.scatterOpt L.lib (some β) (gemmNewTile L alpha A amap B bmap) C cmap hc

end Host

end NumLean.KernelLang
