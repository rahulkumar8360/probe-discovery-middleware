# Phase 5 — The middleware

## Public API

```python
config = discover(model, example_inputs, force_method=None, run_all=False)
probes = attach_probes(model, config, example_inputs)
probes.runner(*example_inputs)          # NOT model(*example_inputs)
probes.reads[i]                         # the (B, S, D) tensor at layer i
detach_probes(probes)
```

## `runner` is the API's sharp edge

`attach_probes` returns a `Probes` handle, not a list of hook handles, because
one of the three attach mechanisms does not hook the model at all.

| mechanism | `runner` is | `attaches_to_model` |
|---|---|---|
| `module_hook` | the model itself | `True` |
| `fx_graph` | a re-captured, verified `GraphModule` | `False` |
| `torch_dispatch` | a closure that runs the model inside a recording mode | `False` |

Calling `model(*args)` while `fx_graph` probes are attached produces **zero
reads and no error**. That is asserted rather than documented away:

```
model(*args)          -> 0 reads
probes.runner(*args)  -> 4 reads
```

Always call `probes.runner`. It is the model when the model is hookable.

## The chain

```
module_tree 0.95 -> activation_shape 0.80 -> fx 0.70 -> graph_probe 0.60
```

Stops at the first result that is `ok`, clears `CONFIDENCE_THRESHOLD`, **and**
passes validation. The stop is recorded in warnings so a reader can see what did
not run:

```
chain stopped at module_tree; 3 method(s) not run
```

### Where each zoo model lands

| model | winner | confidence | mechanism |
|---|---|---|---|
| ToyTransformer | module_tree | 0.95 | module_hook |
| OpaqueNames | module_tree | 0.95 | module_hook |
| **AttrStack** | **activation_shape** | 0.80 | module_hook |
| AmbiguousShapes | module_tree | 0.90 | module_hook |
| ShapeBranch | module_tree | 0.95 | module_hook |
| DataDependentBranch | module_tree | 0.95 | module_hook |
| CustomPyOp | module_tree | 0.95 | module_hook |
| **HiddenInForward** | **graph_probe** | 0.55 | **fx_graph** |
| **OpaqueDynamic** | **graph_probe** | 0.50 | **torch_dispatch** |

Only three models ever leave `module_tree`. That is the chain working as
designed — the expensive methods exist for the cases the cheap one cannot see,
and they are not paid for otherwise.

Note `AmbiguousShapes` stops at `module_tree` on a **parameter-count tiebreak**,
not on evidence. See L22. If that tiebreak is ever tightened, this row moves to
`fx` and its confidence drops to 0.70.

## Validation — defined here, once, and nowhere else

`validate(model, config, example_inputs)` runs four checks:

- **(a)** every probe point fires during one forward pass
- **(b)** captured shapes share a rank and a trailing dim
- **(c)** probed output matches the baseline (`equivalence.diff`, not a bare
  `allclose`, so bundled outputs do not crash)
- **(d)** attach → detach → attach → detach leaves zero hook residue

A validation failure **downgrades the result to `ok=False`** and the chain
continues to the next method. It is not an exception. An attach that raises is
also a validation failure, not a crash:

```
attach failed: KeyError: probe point 'layers.99' no longer resolves
```

Both failure paths are tested with hand-built configs, because no zoo model
produces them naturally.

## Error containment

A discovery method that raises is caught, recorded in `warnings`, and treated as
`ok=False`. Tested by monkeypatching `module_tree` to raise: the chain continues
and `activation_shape` wins. One broken method cannot take down the middleware.

## When everything fails

A model with one `nn.Linear` and no repetition returns:

```
No reliable probe points found. module_tree: ... | activation_shape: ... |
fx: ... | graph_probe: ...
```

Every method's own reason is preserved, so the failure is diagnosable rather
than opaque.

## Limitations

- **L-P5.1 — `example_inputs` is required at attach time** for graph mechanisms,
  because the `GraphModule` must be re-captured. It is not required for
  `module_hook`. The signature accepts it as optional and raises a clear error
  when it is needed and missing.
- **L-P5.2 — `fx_graph` attach re-captures and re-verifies node identity.** If
  the re-capture produces different node names than the stored config, attach
  raises rather than probing the wrong nodes. This makes attach as expensive as
  discovery for that mechanism.
- **L-P5.3 — `reads` holds detached tensors, by design.** Discovery is
  metadata-only; attached probes are not, because reading the activation is the
  point. `detach_probes` clears the dict. Nothing yet caps how much is retained
  across many forward passes — a live probe on a real model holds one
  `(B, S, D)` tensor per layer until detached.
- **L-P5.4 — validation runs a full attach/detach cycle three times** (once for
  checks a–c, twice for check d). On a large model this makes `discover()`
  materially more expensive than the discovery itself. There is no way to skip
  it other than `validate_result=False`.
- **L-P5.5 — the chain never reconsiders.** Once a method validates, the more
  expensive methods are not run, so a higher-quality answer that `fx` would have
  produced is never seen. `run_all=True` exists for comparison but is not used
  in normal operation.
