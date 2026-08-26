"""Phase 0 smoke test: contract invariants, tuple inputs, zoo isomorphism."""

import torch

from probe_discovery.contract import (
    CONFIDENCE_THRESHOLD,
    MAX_CONFIDENCE,
    DiscoveryResult,
    ProbePoint,
    finalize,
)
from probe_discovery.test_models import ZOO, AttrStack, OpaqueNames, ToyTransformer

PTS = [ProbePoint("layers.0", "module", "Block", 0, {"D": 32})]


def test_contract():
    assert set(MAX_CONFIDENCE) == {"module_tree", "activation_shape", "fx",
                                   "graph_probe", "autograd"}
    order = ["module_tree", "activation_shape", "fx", "graph_probe", "autograd"]
    vals = [MAX_CONFIDENCE[m] for m in order]
    assert vals == sorted(vals, reverse=True), vals
    assert MAX_CONFIDENCE["autograd"] < CONFIDENCE_THRESHOLD
    print("  contract: ok")


def test_finalize_clamps():
    # PATCH 0.2: an over-confident autograd result cannot survive finalize().
    r = finalize("autograd", PTS, 0.9, "x")
    assert r.confidence == 0.40, r.confidence
    assert r.ok is False
    assert any("clamped" in w for w in r.warnings), r.warnings

    # clamping is silent-proof: no clamp -> no warning
    r2 = finalize("module_tree", PTS, 0.9, "x")
    assert r2.confidence == 0.9 and r2.ok is True and r2.warnings == []

    # threshold boundary is inclusive
    assert finalize("fx", PTS, 0.5, "x").ok is True
    assert finalize("fx", PTS, 0.49, "x").ok is False

    # hand-built results that break the invariant raise instead of leaking
    for bad in [
        dict(ok=True, method="autograd", confidence=0.9),   # over ceiling
        dict(ok=True, method="fx", confidence=0.2),         # ok contradicts conf
        dict(ok=False, method="fx", confidence=0.6),        # ok contradicts conf
        dict(ok=True, method="made_up", confidence=0.6),    # unknown method
    ]:
        try:
            DiscoveryResult(probe_points=PTS, reason="x", **bad)
            raise AssertionError(f"invariant not enforced: {bad}")
        except ValueError:
            pass
    print("  finalize: ok")


def test_zoo():
    counts = {}
    for name, cls in ZOO.items():
        m = cls().eval()
        args = m.example_inputs()
        assert isinstance(args, tuple), f"{name}.example_inputs() must be a tuple"
        with torch.no_grad():
            y = m(*args)                      # PATCH 0.3
        assert y.shape == args[0].shape, (name, y.shape)
        assert torch.isfinite(y).all(), name
        counts[name] = len([n for n, _ in m.named_modules() if n])
        print(f"  {name:16s} out={tuple(y.shape)}  named_submodules={counts[name]}")


def _tree(m):
    return [(n, type(mod).__name__) for n, mod in m.named_modules() if n]


def _leaves(tree):
    return [t for _, t in tree if t in ("LayerNorm", "Linear")]


def _params(m):
    return sum(p.numel() for p in m.parameters())


def test_naming_variable_isolated():
    """ToyTransformer vs OpaqueNames: ONLY identifier strings may differ."""
    a, b = _tree(ToyTransformer()), _tree(OpaqueNames())
    assert len(a) == len(b), f"node count differs: {len(a)} vs {len(b)}"
    assert [n.count(".") for n, _ in a] == [n.count(".") for n, _ in b], "depth differs"
    assert _leaves(a) == _leaves(b), "leaf types differ"
    assert _params(ToyTransformer()) == _params(OpaqueNames()), "param count differs"
    assert [n for n, _ in a] != [n for n, _ in b], "names must differ - that is the variable"
    # container type held CONSTANT so naming is the only variable
    assert a[0][1] == b[0][1] == "ModuleList", "container must match"
    print(f"  naming isolated:   {len(a)} nodes each, ModuleList both, names differ")


def test_container_variable_isolated():
    """ToyTransformer vs AttrStack: ONLY the container may differ."""
    a, c = _tree(ToyTransformer()), _tree(AttrStack())
    assert _leaves(a) == _leaves(c), "leaf types differ"
    assert _params(ToyTransformer()) == _params(AttrStack()), "param count differs"
    assert "ModuleList" in [t for _, t in a], "baseline should have a ModuleList"
    assert "ModuleList" not in [t for _, t in c], "AttrStack must have no container"
    assert len(c) == len(a) - 1, "AttrStack differs by exactly the container node"
    # names stay readable: the naming variable is held CONSTANT
    assert [t for _, t in c].count("Block") == 4
    print(f"  container isolated: {len(c)} nodes vs {len(a)}, no ModuleList, names readable")


FOUR_LAYER = ["ToyTransformer", "OpaqueNames", "AttrStack", "AmbiguousShapes",
              "ShapeBranch", "DataDependentBranch", "CustomPyOp", "NestedStack",
              "SequentialStack"]


def test_all_stacks_are_4_layers():
    for name in FOUR_LAYER:
        blocks = [t for _, t in _tree(ZOO[name]()) if t in ("Block", "Thing")]
        assert len(blocks) == 4, (name, len(blocks))
    for name in ("HiddenInForward", "OpaqueDynamic"):   # module-less
        assert len(ZOO[name]().w_in) == 4, name
    assert len(ZOO["WeightTied"]().layers) == 3         # 3 modules, 4 applications
    assert len(list(ZOO["NothingToFind"]().children())) == 1
    print(f"  {len(FOUR_LAYER)} four-layer stacks, 2 module-less, "
          "WeightTied 3 modules, NothingToFind 1")


def test_determinism():
    for name, cls in ZOO.items():
        torch.manual_seed(0)
        m = cls().eval()
        args = m.example_inputs()
        with torch.no_grad():
            assert torch.equal(m(*args), m(*args)), name
    print("  determinism: ok")


if __name__ == "__main__":
    test_contract()
    test_finalize_clamps()
    test_zoo()
    test_naming_variable_isolated()
    test_container_variable_isolated()
    test_all_stacks_are_4_layers()
    test_determinism()
    print("PHASE 0 OK")
