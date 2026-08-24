"""Run every discovery method on every model in the zoo and print the result.

    python demo.py
"""

import warnings

from probe_discovery.activation import discover as activation_shape
from probe_discovery.graph_fx import discover as fx
from probe_discovery.module_tree import discover as module_tree
from probe_discovery.test_models import ZOO

warnings.filterwarnings("ignore")
METHODS = (module_tree, activation_shape, fx)

for name, cls in ZOO.items():
    print(f"\n{'=' * 70}\n{name}")
    for method in METHODS:
        model = cls().eval()
        result = method(model, model.example_inputs())

        print(f"\n  {result.method}")
        print(f"    ok         : {result.ok}")
        print(f"    confidence : {result.confidence}")
        print(f"    reason     : {result.reason}")
        for pt in result.probe_points:
            print(f"      [{pt.index}] {pt.name:12s} {pt.type_name:10s} "
                  f"shape={pt.meta['output_shape']}")
        for w in result.warnings:
            print(f"    warning    : {w}")
