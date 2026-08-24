# Probe Discovery Middleware

Automatic probe-point discovery for unknown PyTorch models.

A probe is a forward hook attached where the residual stream tensor `(B, S, D)`
can be read - one per transformer layer, in layer order. Discovery succeeds when
we can name those points and attach hooks without changing model output.

Four discovery methods run as a fallback chain, each with a hard confidence
ceiling so the chain is monotone and a single threshold is meaningful:

| method | ceiling | status |
|---|---|---|
| `module_tree` | 0.95 | done (Phase 1) |
| `activation_shape` | 0.80 | done (Phase 2) |
| `fx` | 0.70 | done (Phase 3) |
| `graph_probe` | 0.60 | done (Phase 4) |
| `autograd` | 0.40 | superseded by `graph_probe` |

Pass mark is `CONFIDENCE_THRESHOLD = 0.5`. Autograd's ceiling sits below it by
design: it can report an observation, never authorise attaching a probe.

## Run

```
python demo.py            # discovery on the four test models
python -m pytest tests/ -q
```

Both must be run from the repo root.

## Layout

```
probe_discovery/  contract.py  equivalence.py  module_tree.py  activation.py
                  graph_fx.py  graph_probe.py  test_models.py
tests/            test_phase0.py .. test_phase4.py  test_equivalence.py
notes/            LIMITATIONS.md  PHASE1_NOTES.md .. PHASE4_NOTES.md
                  EQUIVALENCE_NOTES.md
```

## Current result

| model | module_tree | activation_shape | fx |
|---|---|---|---|
| ToyTransformer | 0.95 | 0.80 | 0.70 |
| OpaqueNames | 0.95 | 0.80 | 0.70 |
| AttrStack | **False** | **0.80** | 0.70 |
| AmbiguousShapes | False | **False** | **0.70** |
| ShapeBranch | 0.95 | 0.80 | 0.70 |
| HiddenInForward | False | False | False |
| DataDependentBranch | 0.95 | 0.80 | False |
| CustomPyOp | 0.95 | 0.80 | False |

Each row where a method fails and a later one succeeds is the fallback chain
earning its keep. `AttrStack`: Phase 1 refuses it (children named
`block_a...block_d`, not `0...3`), Phase 2 recovers it by ignoring names.
`AmbiguousShapes`: two streams with identical shape, count and spacing - Phase 2
correctly refuses, and Phase 3 resolves it because only the real stream has a
residual add. `HiddenInForward` defeats all three: Phase 3 captures its graph
cleanly but the adds belong to no module, so there is nothing to hook.

`ToyTransformer` and `OpaqueNames` are structurally identical and differ only in
identifier strings; scoring the same on both is the evidence that discovery
reads structure, not names.

`notes/LIMITATIONS.md` tracks known weak spots across all phases.
