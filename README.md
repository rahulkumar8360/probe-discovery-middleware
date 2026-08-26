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

## Use

```python
from probe_discovery.orchestrator import discover, attach_probes, detach_probes

config = discover(model, example_inputs)
probes = attach_probes(model, config, example_inputs)

probes.runner(*example_inputs)     # NOT model(...) - see below
probes.reads[2]                    # the (B, S, D) tensor at layer 2

detach_probes(probes)
```

**Always call `probes.runner`.** For module-hook probes it *is* the model. For
graph probes it is a verified rewrite, and calling the model directly produces
zero reads and no error.

## Run

```
python demo.py            # the middleware on all 13 test models
python report.py          # regenerate notes/FINAL_REPORT.md
python -m pytest tests/ -q
```

`106 passed, 5 skipped` on CPU. The 5 skips are the GPU section, which gates
cleanly behind `torch.cuda.is_available()`.

Discovery is cached so it runs once per model:

```python
from probe_discovery.cache import discover_cached

config, source = discover_cached(model, example_inputs, "probe.json")
```

The fingerprint is weight-independent, so fine-tuning does not invalidate it;
it does include input shape and dtype, because a traced graph is
shape-specialised.

Both must be run from the repo root.

## Layout

```
probe_discovery/  contract.py  equivalence.py  module_tree.py  activation.py
                  graph_fx.py  graph_probe.py  orchestrator.py  cache.py
                  test_models.py
tests/            test_phase0.py .. test_phase7.py  test_equivalence.py
notes/            LIMITATIONS.md  FINAL_REPORT.md  EQUIVALENCE_NOTES.md
                  PHASE1_NOTES.md .. PHASE7_NOTES.md
report.py         regenerates notes/FINAL_REPORT.md
```

## Current result

| model | module_tree | activation_shape | fx |
|---|---|---|---|
| ToyTransformer | 0.95 | 0.80 | 0.70 |
| OpaqueNames | 0.95 | 0.80 | 0.70 |
| AttrStack | **False** | **0.80** | 0.70 |
| AmbiguousShapes | 0.90 | **False** | **0.70** |
| ShapeBranch | 0.95 | 0.80 | 0.70 |
| HiddenInForward | False | False | False |
| DataDependentBranch | 0.95 | 0.80 | False |
| CustomPyOp | 0.95 | 0.80 | False |

Each row where a method fails and a later one succeeds is the fallback chain
earning its keep. `AttrStack`: Phase 1 refuses it (children named
`block_a...block_d`, not `0...3`), Phase 2 recovers it by ignoring names.
`AmbiguousShapes`: two streams with identical shape, count and spacing - Phase 2
correctly refuses, and Phase 3 resolves it because only the real stream has a
residual add. Phase 1 also answers here at 0.90, but only because an
unbroken size tie is settled by parameter count rather than evidence -
see L22 in notes/LIMITATIONS.md. `HiddenInForward` defeats all three: Phase 3 captures its graph
cleanly but the adds belong to no module, so there is nothing to hook.

`ToyTransformer` and `OpaqueNames` are structurally identical and differ only in
identifier strings; scoring the same on both is the evidence that discovery
reads structure, not names.

`notes/LIMITATIONS.md` tracks known weak spots across all phases.
