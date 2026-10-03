module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Lstm

/-- Reinterpret the flat LSTM main parameters as layer/weight-or-bias/gate/coordinate.
    This is a zero-copy packed reshape. -/
def reshapeMainParams {R : Type} {Rs : Nat → Type}
    [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (params : R^[l * 8 * b]) : R^[l, 2, 4, b] :=
  params.reshape h(l, 2, 4, b)

/-- Reinterpret rows as input weight, output weight, and output bias. -/
def reshapeExtraParams {R : Type} {Rs : Nat → Type}
    [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (params : R^[3 * b]) : R^[3, b] :=
  params.reshape h(3, b)

/-- Reinterpret each layer's state as hidden then cell coordinates. -/
def reshapeState {R : Type} {Rs : Nat → Type}
    [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (state : R^[l * 2 * b]) : R^[l, 2, b] :=
  state.reshape h(l, 2, b)

/-- Reinterpret a flat sequence as character-by-coordinate rows. -/
def reshapeSequence {R : Type} {Rs : Nat → Type}
    [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (sequence : R^[c * b]) : R^[c, b] :=
  sequence.reshape h(c, b)

def run : IO Unit := do
  let mainFlat : Float^[2 * 8 * 2] :=
    ⊞[0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
  let main := reshapeMainParams mainFlat
  -- The direct indexing checks each layer, group and gate at both coordinates;
  -- the flat values make every row's offset visible.
  let mut layer := 0
  while hLayer : layer < 2 do
    let mut group := 0
    while hGroup : group < 2 do
      let mut gate := 0
      while hGate : gate < 4 do
        let mut coord := 0
        while hCoord : coord < 2 do
          let offset := layer * 16 + group * 8 + gate * 2 + coord
          checkApprox s!"main[{layer},{group},{gate},{coord}]" 0
            main[(layer, group, gate, coord)] (Float.ofInt offset)
          coord := coord + 1
        gate := gate + 1
      group := group + 1
    layer := layer + 1
  -- Named slices follow the C++ wrapper fields (weight/bias and gate name).
  checkVectorApprox "second-layer bias outgate" 0
    ((main[1, [1, [2, :]]]&).toView.extract) (⊞[28.0, 29] : Float^[2])
  checkVectorApprox "first-layer weight forget" 0
    ((main[0, [0, [0, :]]]&).toView.extract) (⊞[0.0, 1] : Float^[2])

  let extraFlat : Float^[3 * 2] := ⊞[40.0, 41, 42, 43, 44, 45]
  let extra := reshapeExtraParams extraFlat
  let mut row := 0
  while hRow : row < 3 do
    let mut coord := 0
    while hCoord : coord < 2 do
      checkApprox s!"extra[{row},{coord}]" 0 extra[(row, coord)]
        (Float.ofInt (40 + row * 2 + coord))
      coord := coord + 1
    row := row + 1
  checkVectorApprox "input weight row" 0 ((extra[0, :]&).toView.extract)
    (⊞[40.0, 41] : Float^[2])
  checkVectorApprox "output weight row" 0 ((extra[1, :]&).toView.extract)
    (⊞[42.0, 43] : Float^[2])
  checkVectorApprox "output bias row" 0 ((extra[2, :]&).toView.extract)
    (⊞[44.0, 45] : Float^[2])

  let stateFlat : Float^[2 * 2 * 2] :=
    ⊞[50.0, 51, 52, 53, 54, 55, 56, 57]
  let state := reshapeState stateFlat
  let mut stateLayer := 0
  while hStateLayer : stateLayer < 2 do
    let mut stateRow := 0
    while hStateRow : stateRow < 2 do
      let mut stateCoord := 0
      while hStateCoord : stateCoord < 2 do
        checkApprox s!"state[{stateLayer},{stateRow},{stateCoord}]" 0
          state[(stateLayer, stateRow, stateCoord)]
          (Float.ofInt (50 + stateLayer * 4 + stateRow * 2 + stateCoord))
        stateCoord := stateCoord + 1
      stateRow := stateRow + 1
    stateLayer := stateLayer + 1
  checkVectorApprox "second-layer hidden" 0 ((state[1, [0, :]]&).toView.extract)
    (⊞[54.0, 55] : Float^[2])
  checkVectorApprox "second-layer cell" 0 ((state[1, [1, :]]&).toView.extract)
    (⊞[56.0, 57] : Float^[2])

  let sequenceFlat : Float^[3 * 2] := ⊞[60.0, 61, 62, 63, 64, 65]
  let sequence := reshapeSequence sequenceFlat
  let mut time := 0
  while hTime : time < 3 do
    let mut coord := 0
    while hCoord : coord < 2 do
      checkApprox s!"sequence[{time},{coord}]" 0 sequence[(time, coord)]
        (Float.ofInt (60 + time * 2 + coord))
      coord := coord + 1
    time := time + 1

end NumLean.Tests.GradBench.Lstm
