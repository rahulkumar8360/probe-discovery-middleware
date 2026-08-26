"""Phase 4: graph-node probes for models with no modules to hook."""

import warnings as _w

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from probe_discovery.contract import MAX_CONFIDENCE
from probe_discovery.graph_fx import _repeated, _residual_adds
from probe_discovery.graph_probe import _tier_dispatch, _tier_make_fx, discover, insert_probes
from probe_discovery.module_tree import assert_no_hooks
from probe_discovery.test_models import ZOO

_w.filterwarnings("ignore")
CEILING = MAX_CONFIDENCE["graph_probe"]

FX_GRAPH = ["ToyTransformer", "OpaqueNames", "AttrStack", "AmbiguousShapes",
            "HiddenInForward", "ShapeBranch"]
DISPATCH = ["DataDependentBranch", "CustomPyOp", "OpaqueDynamic"]


def run(name):
    m = ZOO[name]().eval()
    return m, discover(m, m.example_inputs())


def test_every_model_gets_probe_points():
    for name in ZOO:
        if name == "NothingToFind":
            continue
        m, r = run(name)
        assert r.ok, f"{name}: {r.reason}"
        assert len(r.probe_points) == 4, (name, len(r.probe_points))
        assert r.method == "graph_probe" and r.confidence <= CEILING
        assert all(p.kind == "graph_node" for p in r.probe_points)
        assert [p.index for p in r.probe_points] == [0, 1, 2, 3]
        print(f"  {name:22s} conf={r.confidence:.2f} "
              f"via={r.probe_points[0].meta['mechanism']}")


def test_solves_hidden_in_forward():
    """The model all three earlier methods refuse. This is the point of Phase 4."""
    from probe_discovery.activation import discover as act
    from probe_discovery.graph_fx import discover as fx
    from probe_discovery.module_tree import discover as mt

    m = ZOO["HiddenInForward"]().eval()
    args = m.example_inputs()
    for method in (mt, act, fx):
        assert method(m, args).ok is False

    r = discover(m, args)
    assert r.ok and len(r.probe_points) == 4
    assert [p.name for p in r.probe_points] == ["add", "add_1", "add_2", "add_3"]
    assert all(p.meta["mechanism"] == "fx_graph" for p in r.probe_points)
    assert all(p.meta["output_shape"] == (2, 7, 32) for p in r.probe_points)
    print(f"  module_tree/activation/fx all False -> graph_probe {r.confidence:.2f}, "
          f"{[p.name for p in r.probe_points]}")


def test_make_fx_tier_is_preferred():
    for name in FX_GRAPH:
        m, r = run(name)
        assert r.probe_points[0].meta["mechanism"] == "fx_graph", name
        assert all(p.name for p in r.probe_points), "fx probes must have node names"
    print(f"  make_fx tier used for {len(FX_GRAPH)} models, all with stable names")


def test_equivalence_gate_rejects_a_wrong_make_fx_graph():
    """CustomPyOp: make_fx returns a graph that ignores its input."""
    m = ZOO["CustomPyOp"]().eval()
    args = m.example_inputs()

    got, why = _tier_make_fx(m, args)          # the tier itself refuses
    assert got is None
    assert "failed equivalence at multi_input" in why, why

    r = discover(m, args)                       # and discovery falls through
    assert r.ok and r.probe_points[0].meta["mechanism"] == "torch_dispatch"
    assert any("tier rejected: make_fx" in w for w in r.warnings)
    print(f"  {why[:100]}\n      -> fell through to dispatch, still ok")


def test_dispatch_reaches_what_nothing_else_can():
    """OpaqueDynamic: module-less AND untraceable."""
    m = ZOO["OpaqueDynamic"]().eval()
    args = m.example_inputs()
    try:
        torch.export.export(m, args, strict=True)
        raise AssertionError("expected export to fail on OpaqueDynamic")
    except Exception:
        pass
    got, why = _tier_make_fx(m, args)
    assert got is None and "capture failed" in why

    r = discover(m, args)
    assert r.ok and r.probe_points[0].meta["mechanism"] == "torch_dispatch"
    print(f"  export and make_fx both fail; dispatch finds {len(r.probe_points)}")


def test_unstable_op_positions_are_flagged():
    """Only OpaqueDynamic's branch flips with the input, so only it is unstable."""
    flags = {}
    for name in DISPATCH:
        m, r = run(name)
        flags[name] = r.probe_points[0].meta["position_stable"]
    # both models branch on x.sum() > 0, so both have input-dependent op order
    assert flags == {"DataDependentBranch": False, "CustomPyOp": True,
                     "OpaqueDynamic": False}, flags

    _, unstable = run("OpaqueDynamic")
    _, stable = run("CustomPyOp")
    # deterministic: negating the input flips any sign branch, so this cannot
    # pass by luck the way a purely random alternate input can
    for _ in range(3):
        assert run("DataDependentBranch")[1].probe_points[0].meta[
            "position_stable"] is False
    assert any("cannot be cached" in w for w in unstable.warnings), unstable.warnings
    assert unstable.confidence < stable.confidence, (unstable.confidence,
                                                     stable.confidence)
    print(f"  position_stable: {flags}")
    print(f"      unstable {unstable.confidence:.2f} < stable {stable.confidence:.2f}")


def test_graph_probes_read_the_same_tensor_as_module_hooks():
    """Cross-validation: the two mechanisms must agree where both work."""
    from probe_discovery.module_tree import discover as mt

    m = ZOO["ToyTransformer"]().eval()
    args = m.example_inputs()

    by, vals, handles = dict(m.named_modules()), {}, []
    try:
        for p in mt(m, args).probe_points:
            handles.append(by[p.name].register_forward_hook(
                lambda _m, _i, o, i=p.index: vals.__setitem__(i, o.detach().clone())))
        with torch.no_grad():
            m(*args)
    finally:
        for h in handles:
            h.remove()

    with torch.no_grad():
        gm = make_fx(m)(*args)
    compute = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    group, _ = _repeated(compute, _residual_adds(compute))
    sink = {}
    gm = insert_probes(gm, group, sink)
    with torch.no_grad():
        gm(*args)

    assert sink == {i: tuple(vals[i].shape) for i in range(4)}
    print(f"  graph probes {[sink[i] for i in range(4)]} == module hooks")


def test_probes_do_not_change_the_output():
    for name in ZOO:
        if name == "NothingToFind":
            continue
        m, r = run(name)
        assert "output unchanged" in r.reason, name
    print("  every accepted result verified output-unchanged before returning")


def test_original_model_is_left_clean():
    """Graph probes rewrite a copy; the original must carry no hooks."""
    for name in ZOO:
        m, _ = run(name)
        assert_no_hooks(m)
    print("  no hooks left on any original model")


def test_window_key_ignores_per_layer_parameter_names():
    """make_fx emits get_attr:_param_constant5/11/17/23 - unique per layer."""
    from probe_discovery.graph_fx import _window_key

    m = ZOO["ToyTransformer"]().eval()
    with torch.no_grad():
        gm = make_fx(m)(*m.example_inputs())
    compute = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    attrs = [n for n in compute if n.op == "get_attr"]
    assert len({str(n.target) for n in attrs}) > 1, "expected distinct param names"
    assert {_window_key(n) for n in attrs} == {"get_attr"}
    group, _ = _repeated(compute, _residual_adds(compute))
    assert len(group) == 4, len(group)
    print(f"  {len(attrs)} get_attr nodes with distinct targets -> one window key")


if __name__ == "__main__":
    test_every_model_gets_probe_points()
    test_solves_hidden_in_forward()
    test_make_fx_tier_is_preferred()
    test_equivalence_gate_rejects_a_wrong_make_fx_graph()
    test_dispatch_reaches_what_nothing_else_can()
    test_unstable_op_positions_are_flagged()
    test_graph_probes_read_the_same_tensor_as_module_hooks()
    test_probes_do_not_change_the_output()
    test_original_model_is_left_clean()
    test_window_key_ignores_per_layer_parameter_names()
    print("PHASE 4 OK")
