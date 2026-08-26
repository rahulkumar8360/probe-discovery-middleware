# Phase 6 — Configuration caching

Caching only. Validation lives in Phase 5 and is not reimplemented here. This
module answers one question: **is this saved config still describing this model?**

```python
config, source = discover_cached(model, example_inputs, "probe.json")
# source: "cache hit" | "rediscovered and cached (...)" | "rediscovered, not cacheable (...)"
```

## The fingerprint is weight-independent, on purpose

```
model class name
+ sorted [(module_name, type_name, [param shapes])]   <- SHAPES, never values
+ [(input shape, input dtype)]
-> sha256[:32]
```

Hashing parameter *values* would invalidate the cache on every optimiser step —
precisely when you most want probes to stay attached. Measured:

| change | fingerprint |
|---|---|
| every weight perturbed by `randn * 0.5` | **unchanged** |
| 4 layers → 5 layers | changed |
| `D` 32 → 64 | changed |
| input `(2,7,32)` → `(4,16,32)` | changed |
| input float32 → float64 | changed |

### Why input shape is in the fingerprint

The spec asked for it and **L21 is the reason it matters**: a `make_fx` graph is
shape-specialised, so probes verified at `(2,7,32)` are not valid at `(4,16,32)`.
Without shape in the fingerprint, a cache hit would hand back probe points that
were never verified for the shape now being run.

## Not everything may be cached

`cacheable(config)` refuses before `save_config` ever writes:

```
OpaqueDynamic: dispatch probes with unstable op positions have no durable
               identity - the same probe lands elsewhere on the next input
```

That is **L-P4.3 enforced**. `OpaqueDynamic` branches on `x.sum() > 0`, so its
op indices shift with the input; a cached "operation #18" would silently point at
a different tensor next run. Eight of the nine zoo models are cacheable; that one
is not, and `save_config` writes nothing rather than writing something wrong.

Crucially, **refusing to cache is not refusing to work**: `discover_cached`
still returns a valid config for it, just re-derived each time.

## Four invalidation paths, all tested

| trigger | detected by |
|---|---|
| model structure changed | fingerprint mismatch |
| input shape or dtype changed | fingerprint mismatch |
| `MIDDLEWARE_VERSION` bumped | version check |
| a probe point no longer resolves | `model.get_submodule(name)` |

The last one is a belt-and-braces check: the fingerprint should already catch a
renamed module, so it is tested by **forging a stale path directly into the JSON**
(`layers.2` → `layers.99`) — otherwise that code path would never execute.

`load_config` runs every check *before* returning, and returns `None` on any
mismatch. There is no way to obtain a cached config without the checks having
passed, because there is no other entry point.

## What lands on disk

1,460 bytes of JSON. Seven keys, no tensors:

```
confidence, fingerprint, method, middleware_version, probe_points, reason, warnings
```

A test asserts the file is under 4 KB — a cheap tripwire that fails loudly if
anyone ever serialises an activation into the config.

`output_shape` round-trips as a **tuple**, not a list. JSON has no tuples, so
`_meta_in` restores it; otherwise every downstream shape comparison would
silently fail against a list.

## Measured effect

`discover_cached` called three times on the same model runs discovery **once**.
Asserted by counting calls through an injected `discover_fn`, not by timing —
a timing assertion would be flaky.

## Limitations

- **L-P6.1 — the fingerprint sees structure, not behaviour.** Two models with
  identical module trees and different `forward()` bodies fingerprint the same.
  Editing `forward()` without touching any module would serve a stale config.
  Catching that needs the graph hash, which only exists for capturable models.
- **L-P6.2 — `fx_graph` probe points are not re-resolved on load.** Only
  `module_hook` names are checked with `get_submodule`. A graph node name like
  `add_2` cannot be verified without re-capturing. Phase 5's `attach_probes`
  does re-capture and asserts the node names match, so the check happens — later,
  and as an exception rather than a cache miss.
- **L-P6.3 — no cache eviction, locking, or concurrency.** One path, one file,
  last writer wins. Two processes discovering the same model will both write.
- **L-P6.4 — `cacheable` inspects only the first probe point's mechanism** for
  the dispatch rule but loops all of them; a config mixing mechanisms is not
  something any current method produces, and is untested.
- **L-P6.5 — the version constant is manual.** Nothing derives it from the code,
  so a behaviour change that should invalidate every cache will not unless
  someone remembers to bump `MIDDLEWARE_VERSION`.
