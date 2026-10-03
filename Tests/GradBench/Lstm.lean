module

public import Tests.GradBench.Common
public import Tests.GradBench.Lse

@[expose] public section

namespace NumLean.Tests.GradBench.Lstm

-- GAP(G8): ROps has exp but no generic tanh operation.
/-- Logistic sigmoid over any scalar with ROps. -/
def sigmoid {R : Type} [ROps R] (x : R) : R :=
  1 / (1 + ROps.exp (-x))

/-- Stable `log (2 + ∑ exp logits)`, preserving the reference's additive two. -/
def logSumExpPlusTwo {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (logits : R^[b]) (hb : 0 < b) : R :=
  -- GAP(G2): reuse LSE's local packed max scan, including zero for the constant term.
  -- GAP(G3): reuse LSE's fused packed exp-subtract accumulation.
  let largestLogit := Lse.maxValue logits hb
  let a := if (0 : R) < largestLogit then largestLogit else 0
  a + ROps.log (2 * ROps.exp (-a) + Lse.sumExpSub logits a)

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
@[specialize tanh]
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

/-- Scale the input, run each layer in order, and apply the output affine map. -/
@[specialize tanh]
def lstmPredict {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs]
    (tanh : R → R) (mainParams : R^[l, 2, 4, b]) (extraParams : R^[3, b])
    (state : R^[l, 2, b]) (input : R^[b]) : R^[b] × R^[l, 2, b] := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let inputWeightRow : Fin 3 := ⟨0, by omega⟩
  let outputWeightRow : Fin 3 := ⟨1, by omega⟩
  let outputBiasRow : Fin 3 := ⟨2, by omega⟩
  let mut working : R^[b] := 0
  for_all_fast hi : i in 0...b do
    have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
    let coord : Fin b := ⟨i, hiLt⟩
    let inputWeight := Tensor.get extraParams (inputWeightRow, coord)
    working := Tensor.set working coord (Tensor.get input coord * inputWeight)
  let mut stateBank := state
  for_all_fast hLayer : layer in 0...l do
    have hLayerLt : layer < l := (Std.Rco.mem_iff.mp hLayer).2
    let layerIndex : Fin l := ⟨layer, hLayerLt⟩
    let (layerOutput, nextState) :=
      lstmModel tanh mainParams layerIndex stateBank working
    working := layerOutput
    stateBank := nextState
  let mut logits : R^[b] := 0
  for_all_fast hi : i in 0...b do
    have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
    let coord : Fin b := ⟨i, hiLt⟩
    let outputWeight := Tensor.get extraParams (outputWeightRow, coord)
    let outputBias := Tensor.get extraParams (outputBiasRow, coord)
    logits := Tensor.set logits coord
      (Tensor.get working coord * outputWeight + outputBias)
  return (logits, stateBank)

/-- Average next-entry cross-entropy for the reference's augmented log-softmax. -/
@[specialize tanh]
def objective {R : Type} {Rs : Nat → Type}
    [ROps R] [VectorType Rs R] [HasDefaultFlatRepr R Rs] [TensorType Rs]
    (tanh : R → R) (mainParams : R^[l * 8 * b]) (extraParams : R^[3 * b])
    (initialState : R^[l * 2 * b]) (sequence : R^[c * b])
    (hb : 0 < b) (hc : 1 < c) : R := Id.run do
  let _ : Inhabited R := ⟨0⟩
  let main := reshapeMainParams mainParams
  let extra := reshapeExtraParams extraParams
  let mut stateBank := reshapeState initialState
  let sequenceRows := reshapeSequence sequence
  let mut total : R := 0
  for_all_fast ht : t in 0...(c - 1) do
    have htLt : t < c - 1 := (Std.Rco.mem_iff.mp ht).2
    have htNextLt : t + 1 < c := by omega
    let input : R^[b] := (sequenceRows[t, :]&).toView.extract
    let (logits, nextState) := lstmPredict tanh main extra stateBank input
    stateBank := nextState
    let targets : R^[b] := (sequenceRows[t + 1, :]&).toView.extract
    let normalizer := logSumExpPlusTwo logits hb
    for_all_fast hi : i in 0...b do
      have hiLt : i < b := (Std.Rco.mem_iff.mp hi).2
      let coord : Fin b := ⟨i, hiLt⟩
      total := total + Tensor.get targets coord *
        (Tensor.get logits coord - normalizer)
  return -total / ((b * (c - 1) : Nat) : R)

/-- Check one hidden/cell row in the fixed width-two prediction fixture. -/
def checkStateRow (name : String) (state : Float^[2, 2, 2])
    (layer row : Fin 2) (expected0 expected1 : Float) : IO Unit := do
  checkApprox s!"{name}[0]" 1e-12
    (Tensor.get state (layer, (row, (0 : Fin 2)))) expected0
  checkApprox s!"{name}[1]" 1e-12
    (Tensor.get state (layer, (row, (1 : Fin 2)))) expected1

def run : IO Unit := do
  -- Independent references from the defining sum: log(4) at zero,
  -- 1000 + log(1 + exp(-1)) at a large positive shift, and log(2) at -1000.
  let zeroLogits : Float^[2] := 0
  checkApprox "logSumExpPlusTwo zero logits" 1e-12
    (logSumExpPlusTwo zeroLogits (by omega)) 1.3862943611198906
  let largePositive : Float^[2] := ⊞[1000.0, 999.0]
  checkApprox "logSumExpPlusTwo large positive" 1e-10
    (logSumExpPlusTwo largePositive (by omega)) 1000.3132616875182
  let largeNegative : Float^[2] := ⊞[-1000.0, -1001.0]
  checkApprox "logSumExpPlusTwo large negative" 1e-12
    (logSumExpPlusTwo largeNegative (by omega)) 0.6931471805599453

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

  let predictParams := reshapeMainParams
    (⊞[0.3, -0.5, 0.7, -0.2, -0.4, 0.8, 0.6, -0.9,
       0.1, -0.15, -0.25, 0.35, 0.2, -0.3, -0.1, 0.25,
       -0.6, 0.45, -0.35, 0.9, 0.75, -0.55, -0.8, 0.4,
       0.05, -0.2, 0.3, -0.1, 0.15, 0.25, 0.2, -0.05] : Float^[2 * 8 * 2])
  let predictExtra : Float^[3, 2] :=
    ⊞[[1.5, -0.75], [-0.8, 1.25], [0.2, -0.3]]
  let predictInitialState := reshapeState
    (⊞[0.2, -0.3, 0.4, -0.1, -0.25, 0.5, 0.15, -0.35] : Float^[2 * 2 * 2])
  let predictInput : Float^[2] := ⊞[0.4, -0.6]
  let (logits1, predictState1) : Float^[2] × Float^[2, 2, 2] :=
    lstmPredict Float.tanh predictParams predictExtra predictInitialState predictInput
  -- Independent coordinatewise evaluation of both layers and the output affine map.
  checkVectorApprox "two-layer prediction 1 logits" 1e-12 logits1
    (⊞[0.06955186041601796, -0.35107854235335834] : Float^[2])
  checkStateRow "prediction 1 layer 0 hidden" predictState1 0 0
    0.1141278774652599 0.1243907846672364
  checkStateRow "prediction 1 layer 0 cell" predictState1 0 1
    0.23726778361652384 0.24640634703560985
  checkStateRow "prediction 1 layer 1 hidden" predictState1 1 0
    0.16306017447997756 (-0.04086283388268667)
  checkStateRow "prediction 1 layer 1 cell" predictState1 1 1
    0.3006354178979912 (-0.07508104784870832)

  let (logits2, predictState2) : Float^[2] × Float^[2, 2, 2] :=
    lstmPredict Float.tanh predictParams predictExtra predictState1 predictInput
  checkVectorApprox "two-layer prediction 2 logits" 1e-12 logits2
    (⊞[0.11749127868856257, -0.34489624743956254] : Float^[2])
  checkStateRow "prediction 2 layer 0 hidden" predictState2 0 0
    0.058865099309674894 0.09171644494571653
  checkStateRow "prediction 2 layer 0 cell" predictState2 0 1
    0.12071549577287742 0.18001122791500646
  checkStateRow "prediction 2 layer 1 hidden" predictState2 1 0
    0.1031359016392968 (-0.03591699795165005)
  checkStateRow "prediction 2 layer 1 cell" predictState2 1 1
    0.19033767822643355 (-0.06542961858654295)

  let zeroMain : Float^[1 * 8 * 2] := 0
  let zeroExtra : Float^[3 * 2] := 0
  let zeroState : Float^[1 * 2 * 2] := 0
  let bitSequence : Float^[3 * 2] := ⊞[0.0, 0, 1, 0, 1, 1]
  -- Three one-bits each contribute log(4); averaging over 2 coordinates x 2 steps.
  checkApprox "objective hand next-entry bits" 1e-12
    (objective Float.tanh zeroMain zeroExtra zeroState bitSequence (by omega) (by omega))
    (3 * Float.log 4 / 4)

  let objectiveMain : Float^[2 * 8 * 2] :=
    ⊞[0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8, -0.9,
       0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8,
       -0.15, 0.25, 0.35, -0.45, 0.55, -0.65, -0.75, 0.85,
       -0.05, 0.15, -0.25, 0.35, -0.45, 0.55, -0.65, 0.75]
  let objectiveExtra : Float^[3 * 2] := ⊞[1.1, -0.9, 0.7, -1.2, 0.2, -0.3]
  let objectiveState : Float^[2 * 2 * 2] :=
    ⊞[0.2, -0.1, 0.3, -0.4, -0.3, 0.4, -0.2, 0.1]
  let objectiveSequence : Float^[3 * 2] := ⊞[1.0, 0, 0, 1, 1, 1]
  -- Independent Python math evaluation of the C++ equations gives 1.289278072939781.
  let objectiveResult := objective Float.tanh objectiveMain objectiveExtra objectiveState
    objectiveSequence (by omega) (by omega)
  checkApprox "objective full independent Python reference" 1e-12 objectiveResult
    1.289278072939781
  -- objective is pure: evaluating again starts from the same supplied initial state.
  checkApprox "objective repeated from initial state" 1e-12
    (objective Float.tanh objectiveMain objectiveExtra objectiveState objectiveSequence
      (by omega) (by omega))
    objectiveResult

end NumLean.Tests.GradBench.Lstm
