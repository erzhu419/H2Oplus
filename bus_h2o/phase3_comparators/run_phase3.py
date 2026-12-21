"""Reproduce the Phase 3 screen using local, contract-bound Round 3E artifacts."""

import argparse
import json
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import torch

from bus_h2o.network_b_pilot1c.checks import verify_training
from . import d0_static, d1_mpc, d2_classical, fit_students, latency, native, report, screen
from .d5_diagnostics import PILOT
from .protocol_p3 import ARTIFACTS, validate_partitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Require all locked Phase 3 fits and skip training.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    validate_partitions()
    verify_training(PILOT / "training.json")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if not args.evaluate_only:
        for key, module in (("d0", d0_static), ("d1", d1_mpc), ("d2", d2_classical)):
            selected = module.tune(args.workers)
            (ARTIFACTS / (key + ".json")).write_text(json.dumps(selected, allow_nan=False, indent=2) + "\n")
        fit_students.fit(args.workers, "trees")
        fit_students.collect(args.workers)
        fit_students.fit(args.workers, "support")
    screen.run(tuple(screen.GROUPS), args.workers)
    sentinels = native.verify(args.workers)
    (ARTIFACTS / "native.json").write_text(json.dumps(sentinels, allow_nan=False, indent=2) + "\n")
    latency.benchmark()
    report.main()
    if not sentinels["summary"]["passed"]:
        raise SystemExit("native parity failed")


if __name__ == "__main__":
    main()
