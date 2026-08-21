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
| `activation_shape` | 0.80 | Phase 2 |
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
probe_discovery/  contract.py  module_tree.py  test_models.py
tests/            test_phase0.py  test_phase1.py
notes/            LIMITATIONS.md  PHASE1_NOTES.md
```

## Current result

```
ToyTransformer   ok=True   0.95   4x Block under 'layers'
OpaqueNames      ok=True   0.95   4x Thing under 'z'
AttrStack        ok=False  0.00   child names are not contiguous integers
HiddenInForward  ok=False  0.00   no submodule fired; all inline in forward()
```

The two failures are correct results. `ToyTransformer` and `OpaqueNames` are
structurally identical and differ only in identifier strings; scoring 0.95 on
both is the evidence that `module_tree` reads structure, not names.

`notes/LIMITATIONS.md` tracks known weak spots across all phases.
