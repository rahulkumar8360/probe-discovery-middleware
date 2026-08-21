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
| `fx` | 0.70 | Phase 3 |
| `autograd` | 0.40 | Phase 4 |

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
probe_discovery/  contract.py  module_tree.py  activation.py  test_models.py
tests/            test_phase0.py  test_phase1.py  test_phase2.py
notes/            LIMITATIONS.md  PHASE1_NOTES.md  PHASE2_NOTES.md
```

## Current result

| model | module_tree | activation_shape |
|---|---|---|
| ToyTransformer | 0.95 | 0.80 |
| OpaqueNames | 0.95 | 0.80 |
| AttrStack | **False** | **0.80** |
| AmbiguousShapes | False | False |
| HiddenInForward | False | False |

`AttrStack` is the fallback chain working: Phase 1 refuses it (children named
`block_a...block_d`, not `0...3`), Phase 2 recovers it by ignoring names
entirely. `AmbiguousShapes` has two streams with identical shape, count and
spacing - both methods correctly refuse rather than guess.

`ToyTransformer` and `OpaqueNames` are structurally identical and differ only in
identifier strings; scoring the same on both is the evidence that discovery
reads structure, not names.

`notes/LIMITATIONS.md` tracks known weak spots across all phases.
