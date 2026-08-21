"""Run Phase 1 discovery on every model in the zoo and print the result.

    python demo.py
"""

from probe_discovery.module_tree import discover
from probe_discovery.test_models import ZOO

for name, cls in ZOO.items():
    model = cls().eval()
    result = discover(model, model.example_inputs())

    print(f"\n{name}")
    print(f"  ok         : {result.ok}")
    print(f"  method     : {result.method}")
    print(f"  confidence : {result.confidence}")
    print(f"  reason     : {result.reason}")
    for p in result.probe_points:
        print(f"    [{p.index}] {p.name:12s} {p.type_name:6s} shape={p.meta['output_shape']}")
    for w in result.warnings:
        print(f"  warning    : {w}")
