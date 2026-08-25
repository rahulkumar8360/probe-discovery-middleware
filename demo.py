"""Run the middleware on every model in the zoo.

    python demo.py
"""

import warnings

import torch

from probe_discovery.orchestrator import attach_probes, detach_probes, discover
from probe_discovery.test_models import ZOO

warnings.filterwarnings("ignore")

for name, cls in ZOO.items():
    model = cls().eval()
    args = model.example_inputs()

    config = discover(model, args)
    print(f"\n{'=' * 72}\n{name}")
    print(f"  method     : {config.method}")
    print(f"  ok         : {config.ok}")
    print(f"  confidence : {config.confidence}")
    print(f"  reason     : {config.reason[:90]}")

    if not config.ok:
        continue

    probes = attach_probes(model, config, args)
    try:
        with torch.no_grad():
            probes.runner(*args)              # NOT model(*args)
        for p in config.probe_points:
            t = probes.reads[p.index]
            label = p.name or f"op#{p.meta.get('op_index')}"
            print(f"    [{p.index}] {label:12s} {tuple(t.shape)}  "
                  f"mean={t.mean():+.4f}")
    finally:
        detach_probes(probes)
