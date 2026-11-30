"""Step 1 check: the modular code must reproduce the paper's original simulator exactly.

Run:  .venv/bin/python -m pytest tests -q     (or)     .venv/bin/python tests/test_equivalence.py
"""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predictive_agent_negotiation_for_dynamic_allocation import ClusterModel  # noqa: E402

spec = importlib.util.spec_from_file_location("masim_original", ROOT / "reference" / "masim_original.py")
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

TIMING = {"decision_us"}  # wall-clock, never identical between runs

CASES = [
    dict(policy=p, load=ld, seed=s, horizon=900, warmup=100)
    for p in ("rr", "swarm", "k8s", "agent") for ld in (1.0, 1.2) for s in (1, 2)
] + [
    dict(policy="agent", n_nodes=50, load=1.0, seed=3, horizon=600, warmup=100, cfp_k=8),
    dict(policy="agent", load=1.0, seed=4, horizon=900, warmup=100, thresh=0.85, aging=30),
    dict(policy="k8s", load=1.0, noise=0.6, seed=5, horizon=900, warmup=100),
]


def check(case):
    a = orig.ClusterModel(**case).run()
    b = ClusterModel(**case).run()
    for k, v in a.items():
        if k not in TIMING:
            assert b[k] == v, f"{case} {k}: original={v} new={b[k]}"


def test_matches_original():
    for case in CASES:
        check(case)


if __name__ == "__main__":
    for c in CASES:
        check(c)
        print("ok", c)
    print("ALL MATCH")
