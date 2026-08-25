"""Phase 5: orchestrator, probe manager, and the single validation definition."""

import warnings as _w

import torch
import torch.nn as nn

from probe_discovery.contract import CONFIDENCE_THRESHOLD, DiscoveryResult, ProbePoint
from probe_discovery.orchestrator import (METHODS, attach_probes, detach_probes,
                                          discover, validate)
from probe_discovery.test_models import D, ZOO

_w.filterwarnings("ignore")

CHAIN = {                       # name -> (method that wins, mechanism)
    "ToyTransformer": ("module_tree", "module_hook"),
    "OpaqueNames": ("module_tree", "module_hook"),
    "AttrStack": ("activation_shape", "module_hook"),
    "AmbiguousShapes": ("module_tree", "module_hook"),
    "ShapeBranch": ("module_tree", "module_hook"),
    "DataDependentBranch": ("module_tree", "module_hook"),
    "CustomPyOp": ("module_tree", "module_hook"),
    "HiddenInForward": ("graph_probe", "fx_graph"),
    "OpaqueDynamic": ("graph_probe", "torch_dispatch"),
}


def run(name):
    m = ZOO[name]().eval()
    return m, m.example_inputs()


def test_chain_picks_the_cheapest_method_that_works():
    for name, (method, mech) in CHAIN.items():
        m, args = run(name)
        r = discover(m, args)
        assert r.ok, f"{name}: {r.reason}"
        assert r.method == method, (name, r.method, method)
        assert r.probe_points[0].meta.get("mechanism", "module_hook") == mech
        assert r.confidence >= CONFIDENCE_THRESHOLD
        print(f"  {name:22s} {r.method:16s} {r.confidence:.2f}  via {mech}")


def test_chain_stops_and_says_so():
    """Never run an expensive method after a cheaper one succeeded."""
    m, args = run("ToyTransformer")
    r = discover(m, args)
    assert r.method == "module_tree"
    assert any("chain stopped at module_tree" in w for w in r.warnings), r.warnings
    assert any("3 method(s) not run" in w for w in r.warnings), r.warnings
    print(f"  {[w for w in r.warnings if 'chain stopped' in w][0]}")


def test_run_all_returns_every_method():
    m, args = run("AttrStack")
    results = discover(m, args, run_all=True)
    assert set(results) == {n for n, _ in METHODS}
    assert results["module_tree"].ok is False        # this is why the chain moved on
    assert results["activation_shape"].ok is True
    assert results["fx"].ok is True
    assert results["graph_probe"].ok is True
    print("  run_all: " + ", ".join(
        f"{k}={v.confidence:.2f}" for k, v in results.items()))


def test_force_method():
    m, args = run("ToyTransformer")
    r = discover(m, args, force_method="fx")
    assert r.method == "fx" and r.ok
    try:
        discover(m, args, force_method="nope")
        raise AssertionError("expected ValueError for an unknown method")
    except ValueError:
        pass
    print(f"  force_method='fx' -> {r.confidence:.2f} (module_tree skipped)")


def test_a_raising_method_does_not_kill_the_chain():
    import probe_discovery.orchestrator as orch

    def boom(model, example_inputs, **kw):
        raise RuntimeError("simulated failure")

    original = orch.METHODS
    orch.METHODS = [("module_tree", boom)] + original[1:]
    try:
        m, args = run("ToyTransformer")
        r = discover(m, args)
        assert r.ok and r.method == "activation_shape", r.method
    finally:
        orch.METHODS = original
    print("  module_tree raised -> caught, chain continued to activation_shape")


def test_all_methods_failing_gives_the_required_message():
    class NoStructure(nn.Module):
        """One linear layer: no repetition, no residual add, nothing to find."""

        def __init__(self):
            super().__init__()
            self.d = D
            self.only = nn.Linear(D, D)

        def forward(self, x):
            return self.only(x)

        def example_inputs(self, batch=2, seq=7):
            return (torch.randn(batch, seq, self.d),)

    m = NoStructure().eval()
    r = discover(m, m.example_inputs())
    assert r.ok is False and r.probe_points == []
    assert r.reason.startswith("No reliable probe points found.")
    for name, _ in METHODS:
        assert f"{name}:" in r.reason, name
    print(f"  {r.reason[:150]}")


def test_validation_downgrades_a_config_that_cannot_attach():
    m, args = run("ToyTransformer")
    bogus = DiscoveryResult(
        ok=True, method="module_tree", confidence=0.95, reason="hand-made",
        probe_points=[ProbePoint("layers.99", "module", "Block", 0, {"D": D})])
    good, why = validate(m, bogus, args)
    assert good is False and "attach failed" in why
    print(f"  {why}")


def test_validation_catches_inconsistent_probe_shapes():
    """Check (b): probe outputs must share rank and trailing dim."""
    m, args = run("ToyTransformer")
    mixed = DiscoveryResult(
        ok=True, method="module_tree", confidence=0.95, reason="hand-made",
        probe_points=[
            ProbePoint("layers.0", "module", "Block", 0, {"D": D}),
            ProbePoint("layers.0.fc1", "module", "Linear", 1, {"D": 4 * D}),
        ])
    good, why = validate(m, mixed, args)
    assert good is False and "(b)" in why and "differ in D" in why
    print(f"  {why}")


def test_attach_read_detach_for_every_mechanism():
    for name, (_, mech) in CHAIN.items():
        m, args = run(name)
        cfg = discover(m, args)
        probes = attach_probes(m, cfg, args)
        try:
            with torch.no_grad():
                probes.runner(*args)
            assert len(probes.reads) == 4, (name, len(probes.reads))
            shapes = {tuple(probes.reads[i].shape) for i in range(4)}
            assert shapes == {(2, 7, 32)}, (name, shapes)
            assert all(torch.is_tensor(probes.reads[i]) for i in range(4))
        finally:
            detach_probes(probes)
        assert probes.reads == {} and probes.detached
        print(f"  {name:22s} {mech:15s} read 4 x (2, 7, 32), detached clean")


def test_detach_is_idempotent_and_leaves_no_residue():
    m, args = run("ToyTransformer")
    cfg = discover(m, args)
    before = sum(len(mod._forward_hooks) for _, mod in m.named_modules())
    for _ in range(3):
        p = attach_probes(m, cfg, args)
        detach_probes(p)
        detach_probes(p)
        detach_probes(p)
    after = sum(len(mod._forward_hooks) for _, mod in m.named_modules())
    assert before == after == 0
    print(f"  3 attach/detach cycles, detach called 3x each: {before} -> {after} hooks")


def test_graph_probes_need_the_runner_not_the_model():
    """Running the model directly produces no reads - the API says runner."""
    m, args = run("HiddenInForward")
    cfg = discover(m, args)
    assert cfg.method == "graph_probe"
    probes = attach_probes(m, cfg, args)
    try:
        with torch.no_grad():
            m(*args)                            # WRONG object
        assert probes.reads == {}, probes.reads
        assert probes.attaches_to_model is False
        with torch.no_grad():
            probes.runner(*args)                # right object
        assert len(probes.reads) == 4
    finally:
        detach_probes(probes)
    print("  model(*args) -> 0 reads;  probes.runner(*args) -> 4 reads")


def test_module_probes_do_attach_to_the_model():
    m, args = run("ToyTransformer")
    cfg = discover(m, args)
    probes = attach_probes(m, cfg, args)
    try:
        assert probes.attaches_to_model is True
        assert probes.runner is m
        with torch.no_grad():
            m(*args)                            # the model IS the runner here
        assert len(probes.reads) == 4
    finally:
        detach_probes(probes)
    print("  module probes: runner is the model itself, 4 reads")


def test_probes_do_not_change_the_output():
    from probe_discovery.equivalence import diff

    for name in CHAIN:
        m, args = run(name)
        cfg = discover(m, args)
        with torch.no_grad():
            base = m(*args)
        probes = attach_probes(m, cfg, args)
        try:
            with torch.no_grad():
                out = probes.runner(*args)
            assert diff(base, out) <= 1e-4, name
        finally:
            detach_probes(probes)
    print("  all 9 models: probed output matches baseline")


if __name__ == "__main__":
    test_chain_picks_the_cheapest_method_that_works()
    test_chain_stops_and_says_so()
    test_run_all_returns_every_method()
    test_force_method()
    test_a_raising_method_does_not_kill_the_chain()
    test_all_methods_failing_gives_the_required_message()
    test_validation_downgrades_a_config_that_cannot_attach()
    test_validation_catches_inconsistent_probe_shapes()
    test_attach_read_detach_for_every_mechanism()
    test_detach_is_idempotent_and_leaves_no_residue()
    test_graph_probes_need_the_runner_not_the_model()
    test_module_probes_do_attach_to_the_model()
    test_probes_do_not_change_the_output()
    print("PHASE 5 OK")
