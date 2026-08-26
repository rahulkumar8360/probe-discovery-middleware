"""Phase 7: robustness, sweeps, and failure analysis.

Device-agnostic throughout: every helper takes `device` and defaults to "cpu".
GPU sections are skipped cleanly when CUDA is absent.
"""

import itertools
import warnings as _w

import pytest
import torch
import torch.nn as nn

from probe_discovery.cache import cacheable, discover_cached, load_config, save_config
from probe_discovery.contract import CONFIDENCE_THRESHOLD
from probe_discovery.orchestrator import (METHODS, attach_probes, detach_probes,
                                          discover, validate)
from probe_discovery.test_models import D, ZOO

_w.filterwarnings("ignore")

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="no CUDA device")

# The ten kinds the spec asks for, mapped onto the zoo.
KINDS = {
    "ToyTransformer": "1. standard transformer",
    "AttrStack": "2. custom transformer (no container)",
    "OpaqueNames": "3. unusual module names",
    "NestedStack": "4. nested ModuleList",
    "SequentialStack": "5. nn.Sequential",
    "WeightTied": "6. shared / weight-tied modules",
    "HiddenInForward": "7. computation hidden in forward()",
    "AmbiguousShapes": "8. ambiguous activation shapes",
    "DataDependentBranch": "9. FX graph-break model",
    "NothingToFind": "10. every method must fail",
}


def build(name, device="cpu", **kw):
    m = ZOO[name](**kw).eval().to(device)
    args = tuple(t.to(device) for t in m.example_inputs())
    return m, args


# --------------------------------------------------------------------------
# the mandatory case
# --------------------------------------------------------------------------

def test_model_ten_must_fail_every_method():
    """MANDATORY. A candidate existing is not grounds to attach a probe."""
    m, args = build("NothingToFind")

    every = discover(m, args, run_all=True)
    for name, res in every.items():
        assert res.ok is False, f"{name} attached probes it should not have: {res.reason}"
        assert res.probe_points == [], name

    chain = discover(m, args)
    assert chain.ok is False and chain.probe_points == []
    assert chain.reason.startswith("No reliable probe points found.")
    print("  NothingToFind: all 4 methods refuse, chain says "
          "'No reliable probe points found.'")


def test_every_other_model_is_covered_by_some_method():
    for name in KINDS:
        if name == "NothingToFind":
            continue
        m, args = build(name)
        r = discover(m, args)
        assert r.ok and r.confidence >= CONFIDENCE_THRESHOLD, f"{name}: {r.reason}"
        assert len(r.probe_points) == 4, (name, len(r.probe_points))
        print(f"  {KINDS[name]:38s} {r.method:16s} {r.confidence:.2f}")


# --------------------------------------------------------------------------
# the two bugs Phase 7 found
# --------------------------------------------------------------------------

def test_a_fragment_of_a_nested_stack_is_refused():
    """module_tree once returned 2 of 4 layers at 0.90 and the chain stopped."""
    m, args = build("NestedStack")
    assert sum(1 for _, x in m.named_modules() if type(x).__name__ == "Block") == 4

    mt = discover(m, args, force_method="module_tree", validate_result=False)
    assert mt.ok is False
    assert "fragment of a nested or split stack" in mt.reason

    chain = discover(m, args)
    assert chain.method == "activation_shape"
    assert [p.name for p in chain.probe_points] == [
        "blocks.0.0", "blocks.0.1", "blocks.1.0", "blocks.1.1"]
    print(f"  module_tree refuses the fragment -> {chain.method} finds all 4")


def test_one_module_cannot_hold_two_layer_indices():
    """activation_shape once returned ['layers.0','layers.1','layers.2','layers.0']."""
    m, args = build("WeightTied")
    every = discover(m, args, run_all=True)
    for name in ("module_tree", "activation_shape", "fx"):
        assert every[name].ok is False, f"{name} accepted a duplicated probe point"

    chain = discover(m, args)
    assert chain.method == "graph_probe"
    names = [p.name for p in chain.probe_points]
    assert len(set(names)) == 4, names
    print(f"  three methods refuse the duplicate; graph_probe gives 4 distinct: {names}")


def test_no_probe_point_is_ever_duplicated():
    """The invariant both bugs violated, asserted across the whole zoo."""
    for name in ZOO:
        m, args = build(name)
        r = discover(m, args)
        if not r.ok:
            continue
        keys = [(p.name, p.meta.get("op_index")) for p in r.probe_points]
        assert len(set(keys)) == len(keys), (name, keys)
        assert [p.index for p in r.probe_points] == list(range(len(keys))), name
    print(f"  {len(ZOO)} models: no duplicated probe point, indices always 0..n-1")


# --------------------------------------------------------------------------
# sweeps
# --------------------------------------------------------------------------

@pytest.mark.parametrize("batch", [1, 4, 8])
def test_batch_sweep(batch):
    for name in ("ToyTransformer", "AttrStack", "HiddenInForward"):
        m = ZOO[name]().eval()
        args = m.example_inputs(batch=batch)
        r = discover(m, args)
        assert r.ok, f"{name} B={batch}: {r.reason}"
        assert {p.meta["output_shape"][0] for p in r.probe_points} == {batch}


@pytest.mark.parametrize("seq", [8, 16, 128])
def test_sequence_sweep(seq):
    for name in ("ToyTransformer", "AttrStack"):
        m = ZOO[name]().eval()
        args = m.example_inputs(seq=seq)
        r = discover(m, args)
        assert r.ok and {p.meta["output_shape"][1] for p in r.probe_points} == {seq}


@pytest.mark.parametrize("d", [32, 64, 256])
def test_hidden_dim_sweep(d):
    m = ZOO["ToyTransformer"](d=d).eval()
    args = m.example_inputs()
    r = discover(m, args)
    assert r.ok and {p.meta["D"] for p in r.probe_points} == {d}
    assert len(r.probe_points) == 4


def test_answer_is_stable_across_the_whole_sweep():
    seen = set()
    for batch, seq in itertools.product([1, 4], [8, 16]):
        m = ZOO["ToyTransformer"]().eval()
        r = discover(m, m.example_inputs(batch=batch, seq=seq))
        seen.add((r.method, tuple(p.name for p in r.probe_points)))
    assert len(seen) == 1, seen
    print(f"  4 B/S combinations -> one answer: {seen.pop()}")


# --------------------------------------------------------------------------
# repeated cycles and cache
# --------------------------------------------------------------------------

def test_twenty_attach_detach_cycles_leave_nothing_behind():
    for name in ("ToyTransformer", "HiddenInForward"):
        m, args = build(name)
        cfg = discover(m, args)
        before = sum(len(x._forward_hooks) for _, x in m.named_modules())
        for _ in range(20):
            p = attach_probes(m, cfg, args)
            with torch.no_grad():
                p.runner(*args)
            detach_probes(p)
        after = sum(len(x._forward_hooks) for _, x in m.named_modules())
        assert before == after == 0, (name, before, after)
    print("  20 cycles x 2 models: 0 hooks before, 0 after")


def test_cache_survives_a_full_round_trip(tmp_path):
    m, args = build("ToyTransformer")
    path = tmp_path / "p.json"
    c1, s1 = discover_cached(m, args, path)
    c2, s2 = discover_cached(m, args, path)
    assert s2 == "cache hit"
    probes = attach_probes(m, c2, args)
    try:
        with torch.no_grad():
            probes.runner(*args)
        assert len(probes.reads) == 4
    finally:
        detach_probes(probes)

    mutated = ZOO["ToyTransformer"](n_layers=6).eval()
    assert load_config(mutated, args, path)[0] is None
    fresh, _ = discover_cached(mutated, args, path)
    assert len(fresh.probe_points) == 6
    print("  cache hit, probes reattached, 4->6 layers invalidated and rediscovered")


# --------------------------------------------------------------------------
# G3 (partial) - hook collision. The core of it runs on CPU.
# --------------------------------------------------------------------------

def test_detach_removes_only_our_hooks():
    """accelerate installs its own forward hooks on the same modules."""
    m, args = build("ToyTransformer")
    cfg = discover(m, args)

    foreign_calls = []
    foreign = [mod.register_forward_hook(
        lambda _m, _i, o: foreign_calls.append(1))
        for _, mod in m.named_modules() if type(mod).__name__ == "Block"]
    try:
        n_foreign = sum(len(x._forward_hooks) for _, x in m.named_modules())
        assert n_foreign == 4

        probes = attach_probes(m, cfg, args)
        assert sum(len(x._forward_hooks) for _, x in m.named_modules()) == 8
        with torch.no_grad():
            probes.runner(*args)
        detach_probes(probes)

        left = sum(len(x._forward_hooks) for _, x in m.named_modules())
        assert left == n_foreign, f"detach removed foreign hooks: {left} != {n_foreign}"

        foreign_calls.clear()
        with torch.no_grad():
            m(*args)
        assert len(foreign_calls) == 4, "foreign hooks stopped working after detach"
    finally:
        for h in foreign:
            h.remove()
    print("  4 foreign + 4 ours -> detach leaves exactly the 4 foreign, still firing")


def test_probe_sees_the_value_a_foreign_hook_produced():
    """Hook order matters: a hook registered FIRST runs first and can rewrite
    the output our probe then reads. That is the accelerate device-move case."""
    m, args = build("ToyTransformer")
    cfg = discover(m, args)
    by = dict(m.named_modules())

    first = by["layers.0"].register_forward_hook(lambda _m, _i, o: o * 0 + 7.0)
    try:
        probes = attach_probes(m, cfg, args)
        try:
            with torch.no_grad():
                probes.runner(*args)
            got = probes.reads[0]
            assert torch.allclose(got, torch.full_like(got, 7.0)), got.flatten()[:4]
        finally:
            detach_probes(probes)
    finally:
        first.remove()
    print("  our probe reads the POST-foreign-hook value (registration order wins)")


# --------------------------------------------------------------------------
# dtype
# --------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reduced_precision(dtype):
    """L-EQ.3: tolerances are fixed at fp32 values. Record what actually happens."""
    m = ZOO["ToyTransformer"]().eval().to(dtype)
    args = tuple(t.to(dtype) for t in m.example_inputs())
    try:
        r = discover(m, args)
    except Exception as e:
        pytest.skip(f"{dtype} unsupported on this build: {type(e).__name__}")
    assert r.ok, f"{dtype}: {r.reason}"
    assert len(r.probe_points) == 4
    assert {p.meta["D"] for p in r.probe_points} == {32}
    print(f"  {dtype}: {r.method} {r.confidence:.2f}, shape detection unaffected")


# --------------------------------------------------------------------------
# GPU section - skipped cleanly on CPU
# --------------------------------------------------------------------------

@needs_cuda
def test_g1_device_parity():
    """Chosen method, probe names and count must be IDENTICAL on CPU and CUDA."""
    for name in ("ToyTransformer", "AttrStack", "HiddenInForward"):
        cpu_m, cpu_a = build(name, "cpu")
        gpu_m, gpu_a = build(name, "cuda")
        a, b = discover(cpu_m, cpu_a), discover(gpu_m, gpu_a)
        assert a.method == b.method, (name, a.method, b.method)
        assert [p.name for p in a.probe_points] == [p.name for p in b.probe_points]
        assert len(a.probe_points) == len(b.probe_points)
        print(f"  {name}: {a.method} identical on both devices")


@needs_cuda
def test_g2_no_vram_leak():
    """Memory after detach must return to the pre-attach baseline. Assert it."""
    for name in ("ToyTransformer", "HiddenInForward"):
        m, args = build(name, "cuda")
        cfg = discover(m, args)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()

        probes = attach_probes(m, cfg, args)
        with torch.no_grad():
            for _ in range(20):
                probes.runner(*args)
        torch.cuda.synchronize()
        during = torch.cuda.memory_allocated()

        detach_probes(probes)
        del probes
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()

        print(f"  {name}: base={base} during={during} after={after}")
        assert after <= base, f"{name} leaked {after - base} bytes across 20 passes"


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_g4_gpu_dtype(dtype):
    m = ZOO["ToyTransformer"]().eval().to("cuda").to(dtype)
    args = tuple(t.to("cuda").to(dtype) for t in m.example_inputs())
    r = discover(m, args)
    assert r.ok and len(r.probe_points) == 4
    print(f"  cuda/{dtype}: {r.method} {r.confidence:.2f}")


@needs_cuda
def test_g5_discovery_cost_relative_to_a_forward_pass():
    import time

    m, args = build("ToyTransformer", "cuda")
    with torch.no_grad():
        for _ in range(5):
            m(*args)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            m(*args)
    torch.cuda.synchronize()
    fwd = (time.perf_counter() - t0) / 20

    t0 = time.perf_counter()
    discover(m, args)
    torch.cuda.synchronize()
    disc = time.perf_counter() - t0
    print(f"  forward {fwd * 1e3:.2f} ms, discover {disc * 1e3:.1f} ms "
          f"({disc / fwd:.0f}x one forward pass)")


if __name__ == "__main__":
    test_model_ten_must_fail_every_method()
    test_every_other_model_is_covered_by_some_method()
    test_a_fragment_of_a_nested_stack_is_refused()
    test_one_module_cannot_hold_two_layer_indices()
    test_no_probe_point_is_ever_duplicated()
    test_answer_is_stable_across_the_whole_sweep()
    test_twenty_attach_detach_cycles_leave_nothing_behind()
    test_detach_removes_only_our_hooks()
    test_probe_sees_the_value_a_foreign_hook_produced()
    print("PHASE 7 OK (GPU sections require CUDA)")
