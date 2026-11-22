module

public import NumLean.Kernel.Host.Attr
public meta import NumLean.Kernel.Host.Attr
public import NumLean.Kernel.Lib.GemmTile
public meta import NumLean.Kernel.Lib.GemmTile

/-!
# The kernels of the matrix product by tiles, compiled on the host

`@[kernel_extern]` on the closed instances of `gemmTileC` (`Lib/GemmTile.lean`) and on `gemmEntryA`. Each gets
`X.host32` and `X.host64` (`Host/Attr.lean`).

| kernel | for | second build |
|---|---|---|
| `gemmTileC8x48`, `gemmTileC4x16` | `Float32` on a CPU with AVX-512 | `avx512f` |
| `gemmTileC8x24`, `gemmTileC4x8` | `Float64` on a CPU with AVX-512 | `avx512f` |
| `gemmTileC6x16` | `Float32` with 256-bit vectors | |
| `gemmTileC6x8` | `Float64` with 256-bit vectors | |
| `gemmEntryA` | a matrix smaller than a tile | |
| `gemmTileCP8x48`, `gemmTileCP4x16`, `gemmTileCP8x24`, `gemmTileCP4x8` | the same on packed panels of `B` | `avx512f` |
| `gemmTileCP6x16`, `gemmTileCP6x8` | the same on packed panels of `B` | |
| `gemmPackB48`, `gemmPackB24`, `gemmPackB16`, `gemmPackB8` | the panels (`gemmPackB`) | |

`gemmTileC8x48.cpu ()` (declared by the attribute for the second build) is whether the CPU that runs has AVX-512:
`Host/GemmFast.lean` chooses the tiles by it.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

attribute [kernel_extern (wide := "avx512f,avx512vl,avx512dq,avx512bw")] gemmTileC8x48 gemmTileC4x16 gemmTileC8x24
  gemmTileC4x8

attribute [kernel_extern] gemmTileC6x16 gemmTileC6x8

attribute [kernel_extern] gemmEntryA

attribute [kernel_extern (wide := "avx512f,avx512vl,avx512dq,avx512bw")] gemmTileCP8x48 gemmTileCP4x16 gemmTileCP8x24
  gemmTileCP4x8

attribute [kernel_extern] gemmTileCP6x16 gemmTileCP6x8

attribute [kernel_extern] gemmPackB48 gemmPackB24 gemmPackB16 gemmPackB8

end NumLean.KernelLang
