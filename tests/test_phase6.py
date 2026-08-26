"""Phase 6: configuration caching."""

import json
import warnings as _w

import torch
import torch.nn as nn

from probe_discovery import cache
from probe_discovery.cache import (cacheable, discover_cached, fingerprint,
                                   load_config, save_config)
from probe_discovery.orchestrator import attach_probes, detach_probes, discover
from probe_discovery.test_models import D, ZOO

_w.filterwarnings("ignore")


def toy():
    m = ZOO["ToyTransformer"]().eval()
    return m, m.example_inputs()


# --------------------------------------------------------------------------
# fingerprint
# --------------------------------------------------------------------------

def test_fingerprint_ignores_weight_values():
    """Otherwise every optimiser step throws the cache away."""
    m, a = toy()
    before = fingerprint(m, a)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    assert fingerprint(m, a) == before
    print("  weights perturbed -> fingerprint unchanged")


def test_fingerprint_tracks_structure():
    m, a = toy()
    deeper = ZOO["ToyTransformer"](n_layers=5).eval()
    wider = ZOO["ToyTransformer"](d=64).eval()
    assert fingerprint(deeper, a) != fingerprint(m, a)
    assert fingerprint(wider, wider.example_inputs()) != fingerprint(m, a)
    print("  extra layer and wider D both change the fingerprint")


def test_fingerprint_tracks_input_shape():
    """L21: a traced graph is shape-specialised, so shape is part of identity."""
    m, a = toy()
    assert fingerprint(m, m.example_inputs(batch=4, seq=16)) != fingerprint(m, a)
    print("  (2,7,32) and (4,16,32) fingerprint differently")


def test_fingerprint_tracks_dtype():
    m, a = toy()
    assert fingerprint(m, (a[0].to(torch.float64),)) != fingerprint(m, a)
    print("  float32 and float64 fingerprint differently")


# --------------------------------------------------------------------------
# what may be cached
# --------------------------------------------------------------------------

def test_unstable_dispatch_probes_are_refused():
    """L-P4.3: an op index that moves is not an identity."""
    m = ZOO["OpaqueDynamic"]().eval()
    a = m.example_inputs()
    cfg = discover(m, a)
    assert cfg.ok and cfg.method == "graph_probe"
    ok, why = cacheable(cfg)
    assert ok is False and "unstable op positions" in why
    print(f"  OpaqueDynamic: {why[:80]}")


def test_save_refuses_an_uncacheable_config(tmp_path):
    m = ZOO["OpaqueDynamic"]().eval()
    a = m.example_inputs()
    try:
        save_config(discover(m, a), m, a, tmp_path / "c.json")
        raise AssertionError("expected save_config to refuse")
    except ValueError as e:
        assert "refusing to cache" in str(e)
    assert not (tmp_path / "c.json").exists()
    print("  save_config refused, wrote nothing")


def test_every_other_zoo_model_is_cacheable():
    for name in ZOO:
        if name in ("OpaqueDynamic", "NothingToFind"):
            continue
        m = ZOO[name]().eval()
        ok, why = cacheable(discover(m, m.example_inputs()))
        assert ok, (name, why)
    print(f"  {len(ZOO) - 1} of {len(ZOO)} zoo models cacheable")


# --------------------------------------------------------------------------
# round trip
# --------------------------------------------------------------------------

def test_save_load_and_reuse_the_probes(tmp_path):
    """The full product loop: discover once, then attach from disk."""
    m, a = toy()
    path = tmp_path / "probe.json"
    original = discover(m, a)
    save_config(original, m, a, path)

    loaded, why = load_config(m, a, path)
    assert loaded is not None and why == "cache hit"
    assert loaded.method == original.method
    assert loaded.confidence == original.confidence
    assert [p.name for p in loaded.probe_points] == \
           [p.name for p in original.probe_points]
    assert loaded.probe_points[0].meta["output_shape"] == (2, 7, 32)  # tuple, not list

    probes = attach_probes(m, loaded, a)          # attach from the CACHED config
    try:
        with torch.no_grad():
            probes.runner(*a)
        assert len(probes.reads) == 4
        assert all(tuple(probes.reads[i].shape) == (2, 7, 32) for i in range(4))
    finally:
        detach_probes(probes)
    print(f"  saved {path.name}, loaded, attached 4 probes, all fired")


def test_cached_json_contains_no_weights(tmp_path):
    m, a = toy()
    path = tmp_path / "probe.json"
    save_config(discover(m, a), m, a, path)
    raw = path.read_text(encoding="utf-8")
    d = json.loads(raw)
    assert set(d) == {"middleware_version", "fingerprint", "method", "confidence",
                      "reason", "warnings", "probe_points"}
    assert len(raw) < 4000, f"cache is {len(raw)} bytes - is it holding tensors?"
    print(f"  {len(raw)} bytes, keys: {sorted(d)}")


# --------------------------------------------------------------------------
# invalidation - the whole point
# --------------------------------------------------------------------------

def test_adding_a_layer_invalidates(tmp_path):
    m, a = toy()
    path = tmp_path / "probe.json"
    save_config(discover(m, a), m, a, path)

    mutated = ZOO["ToyTransformer"](n_layers=5).eval()
    loaded, why = load_config(mutated, a, path)
    assert loaded is None and "fingerprint mismatch" in why

    fresh, source = discover_cached(mutated, a, path)
    assert fresh.ok and len(fresh.probe_points) == 5
    assert "rediscovered" in source
    again, why2 = load_config(mutated, a, path)
    assert again is not None and len(again.probe_points) == 5
    print(f"  4 -> 5 layers: invalidated, rediscovered 5 points, re-cached")


def test_version_bump_invalidates(tmp_path):
    m, a = toy()
    path = tmp_path / "probe.json"
    save_config(discover(m, a), m, a, path)
    assert load_config(m, a, path)[0] is not None

    original = cache.MIDDLEWARE_VERSION
    cache.MIDDLEWARE_VERSION = "9.9.9"
    try:
        loaded, why = load_config(m, a, path)
        assert loaded is None and "version mismatch" in why
    finally:
        cache.MIDDLEWARE_VERSION = original
    print(f"  version bumped -> {why}")


def test_renamed_module_invalidates(tmp_path):
    """Fingerprint aside, a probe point that no longer resolves must be rejected."""
    m, a = toy()
    path = tmp_path / "probe.json"
    save_config(discover(m, a), m, a, path)

    d = json.loads(path.read_text(encoding="utf-8"))
    d["probe_points"][2]["name"] = "layers.99"          # forge a stale path
    path.write_text(json.dumps(d), encoding="utf-8")

    loaded, why = load_config(m, a, path)
    assert loaded is None and "no longer resolves" in why
    print(f"  {why}")


def test_shape_change_invalidates(tmp_path):
    m, a = toy()
    path = tmp_path / "probe.json"
    save_config(discover(m, a), m, a, path)
    loaded, why = load_config(m, m.example_inputs(batch=4, seq=16), path)
    assert loaded is None and "fingerprint mismatch" in why
    print(f"  different input shape -> {why}")


def test_missing_and_corrupt_files(tmp_path):
    m, a = toy()
    assert load_config(m, a, tmp_path / "nope.json")[0] is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    loaded, why = load_config(m, a, bad)
    assert loaded is None and "unreadable" in why
    print(f"  missing file and corrupt file both handled: {why}")


# --------------------------------------------------------------------------
# the convenience path
# --------------------------------------------------------------------------

def test_discover_cached_skips_discovery_on_a_hit(tmp_path):
    m, a = toy()
    path = tmp_path / "probe.json"
    calls = []

    def counted(model, example_inputs, **kw):
        calls.append(1)
        return discover(model, example_inputs, **kw)

    c1, s1 = discover_cached(m, a, path, discover_fn=counted)
    c2, s2 = discover_cached(m, a, path, discover_fn=counted)
    c3, s3 = discover_cached(m, a, path, discover_fn=counted)

    assert len(calls) == 1, f"discovery ran {len(calls)} times, expected 1"
    assert "rediscovered" in s1 and s2 == "cache hit" and s3 == "cache hit"
    assert [p.name for p in c2.probe_points] == [p.name for p in c1.probe_points]
    print(f"  3 calls, 1 discovery: {s1[:40]!r} then {s2!r}")


def test_uncacheable_config_still_works_uncached(tmp_path):
    """A refusal to cache must not be a refusal to discover."""
    m = ZOO["OpaqueDynamic"]().eval()
    a = m.example_inputs()
    cfg, source = discover_cached(m, a, tmp_path / "c.json")
    assert cfg.ok and len(cfg.probe_points) == 4
    assert "not cacheable" in source
    assert not (tmp_path / "c.json").exists()
    print(f"  OpaqueDynamic: {source[:70]}")


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    test_fingerprint_ignores_weight_values()
    test_fingerprint_tracks_structure()
    test_fingerprint_tracks_input_shape()
    test_fingerprint_tracks_dtype()
    test_unstable_dispatch_probes_are_refused()
    test_save_refuses_an_uncacheable_config(tmp)
    test_every_other_zoo_model_is_cacheable()
    test_save_load_and_reuse_the_probes(tmp)
    test_cached_json_contains_no_weights(tmp)
    test_adding_a_layer_invalidates(tmp)
    test_version_bump_invalidates(tmp)
    test_renamed_module_invalidates(tmp)
    test_shape_change_invalidates(tmp)
    test_missing_and_corrupt_files(tmp)
    test_discover_cached_skips_discovery_on_a_hit(tmp)
    test_uncacheable_config_still_works_uncached(tmp)
    print("PHASE 6 OK")
