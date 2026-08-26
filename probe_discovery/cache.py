"""Phase 6: configuration caching.

Discovery costs a forward pass, a graph capture, and three validation cycles.
None of that should be repeated for a model we have already seen.

Validation lives in Phase 5 and is not reimplemented here. This module answers
one question only: is this saved config still describing THIS model?

The fingerprint is deliberately WEIGHT-INDEPENDENT. Hashing parameter values
would invalidate the cache on every optimiser step, which is exactly when you
most want probes to stay attached.
"""

import hashlib
import json
from pathlib import Path

import torch

from .contract import DiscoveryResult, ProbePoint

MIDDLEWARE_VERSION = "0.6.0"


# --------------------------------------------------------------------------
# fingerprint
# --------------------------------------------------------------------------

def fingerprint(model, example_inputs):
    """Structure + input signature. Never parameter values."""
    parts = [type(model).__name__]

    rows = []
    for name, mod in model.named_modules():
        shapes = [tuple(p.shape) for _, p in mod.named_parameters(recurse=False)]
        rows.append((name, type(mod).__name__, shapes))
    parts.append(repr(sorted(rows)))

    # Input shape belongs in the fingerprint: a traced graph is
    # shape-specialised, so probes valid at (2, 7, 32) are not valid at
    # (4, 16, 32). See L21.
    sig = [(tuple(t.shape), str(t.dtype)) if torch.is_tensor(t) else repr(t)
           for t in example_inputs]
    parts.append(repr(sig))

    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:32]


# --------------------------------------------------------------------------
# what may be cached at all
# --------------------------------------------------------------------------

def cacheable(config):
    """Some probe points have no durable identity. Returns (ok, reason)."""
    if not config.ok:
        return False, "config is not ok"
    if not config.probe_points:
        return False, "config has no probe points"

    for p in config.probe_points:
        mech = p.meta.get("mechanism", "module_hook")
        if mech == "torch_dispatch" and not p.meta.get("position_stable", False):
            return False, ("dispatch probes with unstable op positions have no "
                           "durable identity - the same probe lands elsewhere on "
                           "the next input")
        if mech == "module_hook" and not p.name:
            return False, "module probe with an empty name"
    return True, "cacheable"


# --------------------------------------------------------------------------
# serialise
# --------------------------------------------------------------------------

def _meta_out(meta):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in meta.items()}


def _meta_in(meta):
    out = dict(meta)
    if isinstance(out.get("output_shape"), list):
        out["output_shape"] = tuple(out["output_shape"])
    return out


def to_dict(config, fp):
    return {
        "middleware_version": MIDDLEWARE_VERSION,
        "fingerprint": fp,
        "method": config.method,
        "confidence": config.confidence,
        "reason": config.reason,
        "warnings": list(config.warnings),
        "probe_points": [
            {"name": p.name, "kind": p.kind, "type_name": p.type_name,
             "index": p.index, "meta": _meta_out(p.meta)}
            for p in config.probe_points
        ],
    }


def from_dict(d):
    return DiscoveryResult(
        ok=True, method=d["method"], confidence=d["confidence"],
        reason=d["reason"], warnings=list(d["warnings"]),
        probe_points=[
            ProbePoint(name=p["name"], kind=p["kind"], type_name=p["type_name"],
                       index=p["index"], meta=_meta_in(p["meta"]))
            for p in d["probe_points"]
        ])


def save_config(config, model, example_inputs, path):
    """Write config to `path`. Refuses configs that cannot be cached."""
    ok, why = cacheable(config)
    if not ok:
        raise ValueError(f"refusing to cache: {why}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = to_dict(config, fingerprint(model, example_inputs))
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# load - every check runs before the config is handed back
# --------------------------------------------------------------------------

def load_config(model, example_inputs, path):
    """Returns (config, reason). config is None whenever anything mismatches."""
    path = Path(path)
    if not path.exists():
        return None, "no cached config at that path"

    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return None, f"cache unreadable: {type(e).__name__}"

    if d.get("middleware_version") != MIDDLEWARE_VERSION:
        return None, (f"version mismatch: cache {d.get('middleware_version')!r} "
                      f"vs current {MIDDLEWARE_VERSION!r}")

    want = fingerprint(model, example_inputs)
    if d.get("fingerprint") != want:
        return None, "fingerprint mismatch: the model or the input signature changed"

    config = from_dict(d)

    # every module-backed probe point must still resolve on THIS model
    for p in config.probe_points:
        if p.meta.get("mechanism", "module_hook") != "module_hook":
            continue
        try:
            model.get_submodule(p.name)
        except AttributeError:
            return None, f"probe point {p.name!r} no longer resolves on this model"

    return config, "cache hit"


def discover_cached(model, example_inputs, path, discover_fn=None, **kw):
    """Load if valid, otherwise discover and save. Returns (config, source)."""
    config, why = load_config(model, example_inputs, path)
    if config is not None:
        return config, why

    if discover_fn is None:
        from .orchestrator import discover as discover_fn
    fresh = discover_fn(model, example_inputs, **kw)

    can, _ = cacheable(fresh)
    if can:
        save_config(fresh, model, example_inputs, path)
        return fresh, f"rediscovered and cached ({why})"
    return fresh, f"rediscovered, not cacheable ({why})"
