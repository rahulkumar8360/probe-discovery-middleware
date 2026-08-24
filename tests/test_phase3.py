"""Phase 3: FX / export graph discovery."""

import warnings as _w

import torch

from probe_discovery.contract import MAX_CONFIDENCE
from probe_discovery.graph_fx import _capture, discover
from probe_discovery.module_tree import assert_no_hooks
from probe_discovery.test_models import ZOO

_w.filterwarnings("ignore")
CEILING = MAX_CONFIDENCE["fx"]

EXPECTED = {                          # name -> (ok, n_points)
    "ToyTransformer": (True, 4),
    "OpaqueNames": (True, 4),
    "AttrStack": (True, 4),
    "AmbiguousShapes": (True, 4),     # Phase 2 refused this one
    "ShapeBranch": (True, 4),         # symbolic_trace fails, export saves it
    "CustomPyOp": (True, 4),          # only strict=True captures this one
    "HiddenInForward": (False, 0),    # captures fine, cannot be attributed
    "DataDependentBranch": (False, 0),
}


def run(name):
    m = ZOO[name]().eval()
    return m, discover(m, m.example_inputs())


def test_expected_outcomes():
    for name, (ok, n) in EXPECTED.items():
        m, r = run(name)
        assert r.ok is ok, f"{name}: ok={r.ok} expected {ok} - {r.reason}"
        assert len(r.probe_points) == n, f"{name}: {len(r.probe_points)} points"
        assert r.method == "fx" and r.confidence <= CEILING
        print(f"  {name:22s} ok={r.ok!s:5s} conf={r.confidence:.2f} "
              f"n={len(r.probe_points)}\n      {r.reason[:120]}")


def test_capture_and_identification_reported_separately():
    """The spec's core requirement: capture succeeding != layers identified."""
    m, r = run("HiddenInForward")
    assert r.ok is False
    assert any("captured via" in w for w in r.warnings), r.warnings   # capture OK
    assert "captured 26 nodes" in r.reason                            # stated as fact
    assert "no nn_module_stack entry" in r.reason                     # why it failed
    print(f"  capture succeeded, identification failed:\n      {r.reason[:150]}")


def test_no_invented_mapping():
    """Adds with no owning module must not be mapped to something plausible."""
    m, r = run("HiddenInForward")
    assert r.probe_points == []
    assert "cannot be hooked" in r.reason
    print("  unowned adds -> refused, no mapping invented")


def test_resolves_what_activation_shape_refused():
    """AmbiguousShapes: only the real stream has a residual add."""
    from probe_discovery.activation import discover as act

    m = ZOO["AmbiguousShapes"]().eval()
    assert act(m, m.example_inputs()).ok is False
    r = discover(m, m.example_inputs())
    assert r.ok is True
    names = [p.name for p in r.probe_points]
    assert names == ["layers.%d" % i for i in range(4)], names
    assert not any("side" in n for n in names), names
    print(f"  activation_shape=False -> fx=True, picked {names} not side.*")


def test_all_tiers_failing_is_reported():
    m, r = run("DataDependentBranch")
    assert r.ok is False and r.probe_points == []
    assert "no capture tier produced a verified graph" in r.reason
    for tier in ("strict=True", "strict=False", "symbolic_trace"):
        assert tier in r.reason, tier
    assert len(r.warnings) == 3               # one rejection per tier
    print(f"  DataDependentBranch: {r.reason[:130]}")


def test_strict_true_is_tried_and_matters():
    """torch.export defaults to strict=False, the WEAKER mode for these models."""
    import inspect

    assert inspect.signature(torch.export.export).parameters["strict"].default is False

    m = ZOO["CustomPyOp"]().eval()
    args = m.example_inputs()
    try:                                       # the default fails outright
        torch.export.export(m, args)
        raise AssertionError("expected default (strict=False) to fail on CustomPyOp")
    except RuntimeError:
        pass
    how, graph, errors = _capture(m, args)     # strict=True captures it
    assert how == "torch.export.export(strict=True)", how
    assert errors == []
    r = discover(m, args)
    assert r.ok and len(r.probe_points) == 4
    print("  CustomPyOp: default strict=False fails, strict=True captures -> 4 points")


def test_export_is_tried_before_symbolic_trace():
    """ShapeBranch traces under export but not symbolic_trace - order matters."""
    m = ZOO["ShapeBranch"]().eval()
    how, graph, errors = _capture(m, m.example_inputs())
    assert how == "torch.export.export(strict=True)" and errors == []
    try:
        torch.fx.symbolic_trace(m)
        raise AssertionError("expected symbolic_trace to fail on ShapeBranch")
    except torch.fx.proxy.TraceError:
        pass
    print("  ShapeBranch: export OK, symbolic_trace TraceError -> tier 1 wins")


def test_agrees_with_module_tree_where_both_succeed():
    from probe_discovery.module_tree import discover as mt

    for name in ("ToyTransformer", "OpaqueNames"):
        m = ZOO[name]().eval()
        a = [p.name for p in mt(m, m.example_inputs()).probe_points]
        b = [p.name for p in discover(m, m.example_inputs()).probe_points]
        assert a == b, (name, a, b)
    print("  fx and module_tree agree on probe point names where both succeed")


def test_records_which_tier_captured():
    m, r = run("ToyTransformer")
    assert r.warnings[0] == ("captured via torch.export.export(strict=True) "
                             "(equivalence level 2 verified)")
    assert all(p.meta["captured_by"] == "torch.export.export(strict=True)"
               for p in r.probe_points)
    assert all("add" in p.meta["node_target"] for p in r.probe_points)
    print(f"  provenance recorded: {r.probe_points[0].meta['node_target']}")


def test_no_leaked_hooks():
    for name in EXPECTED:
        m, _ = run(name)
        assert_no_hooks(m)
    print("  no hooks left attached after discovery")


def test_output_unchanged_when_probes_attached():
    for name in ("ToyTransformer", "AttrStack", "AmbiguousShapes"):
        m, r = run(name)
        args = m.example_inputs()
        with torch.no_grad():
            base = m(*args)
        by_path = dict(m.named_modules())
        got, handles = [], []
        try:
            for p in r.probe_points:
                handles.append(by_path[p.name].register_forward_hook(
                    lambda _m, _i, o, p=p: got.append(p.index)))
            with torch.no_grad():
                out = m(*args)
        finally:
            for h in handles:
                h.remove()
        assert torch.equal(base, out), f"{name}: hooks changed output"
        assert sorted(got) == [0, 1, 2, 3]
    print("  re-attach from names: output bit-identical, all 4 fire")


if __name__ == "__main__":
    test_expected_outcomes()
    test_capture_and_identification_reported_separately()
    test_no_invented_mapping()
    test_resolves_what_activation_shape_refused()
    test_all_tiers_failing_is_reported()
    test_strict_true_is_tried_and_matters()
    test_export_is_tried_before_symbolic_trace()
    test_agrees_with_module_tree_where_both_succeed()
    test_records_which_tier_captured()
    test_no_leaked_hooks()
    test_output_unchanged_when_probes_attached()
    print("PHASE 3 OK")
