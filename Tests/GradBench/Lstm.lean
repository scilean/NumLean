module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Lstm

-- GAP(G8): ROps has exp but no generic tanh operation.
/-- Logistic sigmoid over any scalar with ROps. -/
def sigmoid {R : Type} [ROps R] (x : R) : R :=
  1 / (1 + ROps.exp (-x))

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

/-- Apply one LSTM layer and return its output plus the updated state bank. -/
def lstmModel {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (tanh : R → R) (mainParams : R^[l, 2, 4, b]) (layer : Fin l)
    (state : R^[l, 2, b]) (input : R^[b]) : R^[b] × R^[l, 2, b] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let mut newHidden : R^[b] := 0
  let mut updatedState := state
  for_all_fast hi : i in 0...b do
    have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
    let coord : Fin b := ⟨i, hiLt⟩
    let hiddenRow : Fin 2 := ⟨0, by omega⟩
    let cellRow : Fin 2 := ⟨1, by omega⟩
    let forgetGate : Fin 4 := ⟨0, by omega⟩
    let ingateGate : Fin 4 := ⟨1, by omega⟩
    let outgateGate : Fin 4 := ⟨2, by omega⟩
    let changeGate : Fin 4 := ⟨3, by omega⟩
    -- Read both old values before updating this coordinate in the state bank.
    -- GAP(G4): explicit accessors avoid the generic compound-index elaboration timeout.
    let oldHidden := Tensor.get updatedState (layer, (hiddenRow, coord))
    let oldCell := Tensor.get updatedState (layer, (cellRow, coord))
    let forgetWeight := Tensor.get mainParams (layer, ((0 : Fin 2), (forgetGate, coord)))
    let ingateWeight := Tensor.get mainParams (layer, ((0 : Fin 2), (ingateGate, coord)))
    let outgateWeight := Tensor.get mainParams (layer, ((0 : Fin 2), (outgateGate, coord)))
    let changeWeight := Tensor.get mainParams (layer, ((0 : Fin 2), (changeGate, coord)))
    let forgetBias := Tensor.get mainParams (layer, ((1 : Fin 2), (forgetGate, coord)))
    let ingateBias := Tensor.get mainParams (layer, ((1 : Fin 2), (ingateGate, coord)))
    let outgateBias := Tensor.get mainParams (layer, ((1 : Fin 2), (outgateGate, coord)))
    let changeBias := Tensor.get mainParams (layer, ((1 : Fin 2), (changeGate, coord)))
    let forget := sigmoid (Tensor.get input coord * forgetWeight + forgetBias)
    let ingate := sigmoid (oldHidden * ingateWeight + ingateBias)
    let outgate := sigmoid (Tensor.get input coord * outgateWeight + outgateBias)
    let change := tanh (oldHidden * changeWeight + changeBias)
    let newCell := oldCell * forget + ingate * change
    let hidden := outgate * tanh newCell
    updatedState := Tensor.set updatedState (layer, (cellRow, coord)) newCell
    updatedState := Tensor.set updatedState (layer, (hiddenRow, coord)) hidden
    newHidden := Tensor.set newHidden coord hidden
  return (newHidden, updatedState)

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

  -- Independent coordinatewise evaluation of the C++ gate equations. All four
  -- gates use distinct parameters; the two coordinates are asymmetric.
  let updateParams := reshapeMainParams
    (⊞[0.3, -0.8, 1.1, -0.5, -0.7, 0.9, 0.6, 0.2,
       0.1, 0.2, -0.2, 0.4, 0.3, -0.1, 0.15, -0.25,
       2.0, 3, 4, 5, 6, 7, 8, 9,
       10.0, 11, 12, 13, 14, 15, 16, 17] : Float^[2 * 8 * 2])
  let updateState := reshapeState
    (⊞[0.2, -0.6, 0.5, -0.3, 1.2, -1.4, 0.7, -0.8] : Float^[2 * 2 * 2])
  let updateInput : Float^[2] := ⊞[0.7, -0.4]
  let (hidden, nextState) : Float^[2] × Float^[2, 2, 2] :=
    lstmModel Float.tanh updateParams ⟨0, by omega⟩
    updateState updateInput
  -- Independent scalar calculation from the stated sigmoid/tanh gate equations.
  checkVectorApprox "one-layer hidden output" 1e-12 hidden
    (⊞[0.1802670375198485, -0.15512847036811328] : Float^[2])
  checkApprox "one-layer hidden state[0]" 1e-12
    (Tensor.get nextState ((0 : Fin 2), ((0 : Fin 2), (0 : Fin 2))))
    0.1802670375198485
  checkApprox "one-layer hidden state[1]" 1e-12
    (Tensor.get nextState ((0 : Fin 2), ((0 : Fin 2), (1 : Fin 2))))
    (-0.15512847036811328)
  checkApprox "one-layer cell state[0]" 1e-12
    (Tensor.get nextState ((0 : Fin 2), ((1 : Fin 2), (0 : Fin 2))))
    0.42157312854377066
  checkApprox "one-layer cell state[1]" 1e-12
    (Tensor.get nextState ((0 : Fin 2), ((1 : Fin 2), (1 : Fin 2))))
    (-0.42467726361999003)
  checkApprox "other layer hidden[0] unchanged" 0
    (Tensor.get nextState ((1 : Fin 2), ((0 : Fin 2), (0 : Fin 2)))) 1.2
  checkApprox "other layer hidden[1] unchanged" 0
    (Tensor.get nextState ((1 : Fin 2), ((0 : Fin 2), (1 : Fin 2)))) (-1.4)
  checkApprox "other layer cell[0] unchanged" 0
    (Tensor.get nextState ((1 : Fin 2), ((1 : Fin 2), (0 : Fin 2)))) 0.7
  checkApprox "other layer cell[1] unchanged" 0
    (Tensor.get nextState ((1 : Fin 2), ((1 : Fin 2), (1 : Fin 2)))) (-0.8)

end NumLean.Tests.GradBench.Lstm
