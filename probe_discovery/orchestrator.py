"""Phase 5: the middleware.

    config  = discover(model, example_inputs)
    probes  = attach_probes(model, config)
    ...  probes.runner(*example_inputs)  ->  probes.reads[i]
    detach_probes(probes)

Methods run cheapest-first and stop at the first verified success. Validation is
defined here, once, and nowhere else.

IMPORTANT: always run `probes.runner`, not the model. For module probes the
runner IS the model. For graph probes it is a verified rewrite, and calling the
model directly would produce no reads at all.
"""

import torch

from . import activation, graph_fx, graph_probe, module_tree
from .contract import CONFIDENCE_THRESHOLD, DiscoveryResult
from .equivalence import diff as equiv_diff

METHODS = [
    ("module_tree", module_tree.discover),
    ("activation_shape", activation.discover),
    ("fx", graph_fx.discover),
    ("graph_probe", graph_probe.discover),
]


class Probes:
    """Live probes. Hold it, run `.runner`, read `.reads`, then detach."""

    def __init__(self, config, runner, handles, reads, attaches_to_model):
        self.config = config
        self.runner = runner
        self.reads = reads
        self.attaches_to_model = attaches_to_model
        self._handles = handles
        self.detached = False

    def __len__(self):
        return len(self.config.probe_points)


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------

def _run_one(name, fn, model, example_inputs, **kw):
    """A method that raises must not kill the chain."""
    try:
        return fn(model, example_inputs, **kw)
    except Exception as e:
        return DiscoveryResult(ok=False, method=name, probe_points=[], confidence=0.0,
                               reason=f"method raised {type(e).__name__}: {e}",
                               warnings=[f"{name} raised - treated as ok=False"])


def discover(model, example_inputs, force_method=None, run_all=False,
             expected_layers=None, validate_result=True):
    """Run the chain. Returns a DiscoveryResult, or {name: result} if run_all."""
    kw = {"expected_layers": expected_layers} if expected_layers else {}
    todo = METHODS
    if force_method:
        todo = [(n, f) for n, f in METHODS if n == force_method]
        if not todo:
            raise ValueError(f"unknown method {force_method!r}")

    results, tried = {}, []
    for name, fn in todo:
        res = _run_one(name, fn, model, example_inputs, **kw)
        results[name] = res
        tried.append(f"{name}: {res.reason}")

        if res.ok and res.confidence >= CONFIDENCE_THRESHOLD and validate_result:
            good, why = validate(model, res, example_inputs)
            if not good:
                res = DiscoveryResult(
                    ok=False, method=name, probe_points=[], confidence=0.0,
                    reason=f"discovery succeeded but validation failed: {why}",
                    warnings=res.warnings + ["downgraded by validation"])
                results[name] = res
                tried[-1] = f"{name}: {res.reason}"

        if res.ok and not run_all:
            res.warnings.append(
                f"chain stopped at {name}; "
                f"{len(METHODS) - METHODS.index((name, fn)) - 1} method(s) not run")
            return res

    if run_all:
        return results

    return DiscoveryResult(
        ok=False, method=todo[-1][0], probe_points=[], confidence=0.0,
        reason="No reliable probe points found. " + " | ".join(tried),
        warnings=[f"tried {len(todo)} method(s), none produced a validated result"])


# --------------------------------------------------------------------------
# attach / detach
# --------------------------------------------------------------------------

def _mechanism(config):
    if not config.probe_points:
        return None
    return config.probe_points[0].meta.get("mechanism", "module_hook")


def attach_probes(model, config, example_inputs=None):
    """Attach probes described by `config`. Returns a Probes handle."""
    if not config.ok:
        raise ValueError(f"cannot attach a failed config: {config.reason}")

    reads, handles = {}, []
    mech = _mechanism(config)

    if mech == "module_hook":
        by_path = dict(model.named_modules())
        for p in config.probe_points:
            mod = by_path.get(p.name)
            if mod is None:
                raise KeyError(f"probe point {p.name!r} no longer resolves")

            def hook(_m, _i, out, i=p.index):
                t = out[0] if isinstance(out, tuple) and out else out
                reads[i] = t.detach() if torch.is_tensor(t) else None
            handles.append(mod.register_forward_hook(hook))
        return Probes(config, model, handles, reads, attaches_to_model=True)

    if example_inputs is None:
        raise ValueError(f"{mech} probes need example_inputs to rebuild the runner")

    if mech == "fx_graph":
        from torch.fx.experimental.proxy_tensor import make_fx
        with torch.no_grad():
            gm = make_fx(model)(*example_inputs)
        compute = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
        group, _ = graph_fx._repeated(compute, graph_fx._residual_adds(compute))
        names = [p.name for p in config.probe_points]
        if [n.name for n in group] != names:
            raise RuntimeError(f"re-capture produced different nodes: "
                               f"{[n.name for n in group]} != {names}")
        gm = graph_probe.insert_probes(gm, group, reads, store="tensor")
        return Probes(config, gm, handles, reads, attaches_to_model=False)

    if mech == "torch_dispatch":
        want = [p.meta["op_index"] for p in config.probe_points]

        class _Read(graph_probe._Trace):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                i = len(self.ops)
                out = func(*args, **(kwargs or {}))
                self.ops.append((str(func), None))
                if i in want and torch.is_tensor(out):
                    reads[want.index(i)] = out.detach()
                return out

        def runner(*args):
            with _Read():
                return model(*args)
        return Probes(config, runner, handles, reads, attaches_to_model=False)

    raise ValueError(f"unknown probe mechanism {mech!r}")


def detach_probes(probes):
    """Remove every handle and release captured tensors. Idempotent."""
    for h in probes._handles:
        h.remove()
    probes._handles.clear()
    probes.reads.clear()
    probes.runner = None
    probes.detached = True


# --------------------------------------------------------------------------
# validation - defined here, once, and nowhere else
# --------------------------------------------------------------------------

def validate(model, config, example_inputs):
    """(a) all fire (b) shapes consistent (c) output unchanged (d) no residue."""
    if not config.probe_points:
        return False, "no probe points to validate"

    with torch.no_grad():
        baseline = model(*example_inputs)

    try:                        # an attach failure is a validation failure
        probes = attach_probes(model, config, example_inputs)
    except Exception as e:
        return False, f"attach failed: {type(e).__name__}: {e}"

    try:
        with torch.no_grad():
            probed = probes.runner(*example_inputs)

        missing = [p.index for p in config.probe_points if p.index not in probes.reads]
        if missing:
            return False, f"(a) probe points {missing} never fired"

        shapes = [tuple(probes.reads[p.index].shape) for p in config.probe_points]
        if len({len(s) for s in shapes}) != 1:
            return False, f"(b) probe outputs differ in rank: {shapes}"
        if len({s[-1] for s in shapes}) != 1:
            return False, f"(b) probe outputs differ in D: {sorted({s[-1] for s in shapes})}"

        d = equiv_diff(baseline, probed)
        if d > 1e-4:
            return False, f"(c) attaching probes changed the output (max {d:.3g})"
    finally:
        detach_probes(probes)

    # (d) attach -> detach -> attach -> detach leaves no residue
    before = _hook_count(model)
    try:
        for _ in range(2):
            p = attach_probes(model, config, example_inputs)
            detach_probes(p)
            detach_probes(p)                   # idempotent
    except Exception as e:
        return False, f"(d) re-attach cycle failed: {type(e).__name__}: {e}"
    after = _hook_count(model)
    if after != before:
        return False, f"(d) hook residue: {before} -> {after} after two cycles"

    return True, "all four validation checks passed"


def _hook_count(model):
    return sum(len(m._forward_hooks) for _, m in model.named_modules())
