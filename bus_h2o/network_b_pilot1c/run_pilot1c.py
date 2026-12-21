"""Train and freeze all three paradigms before opening either evaluation panel."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import torch

from . import protocol
from .checks import bind_training, verify_training
from .offline_data import archives
from .opponents import tune_penalties
from .trainer import ARTIFACTS, load_policies, train_replicates


def write_json(path, content):
    path.write_text(json.dumps(content, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def fingerprint():
    directory = Path(__file__).parent
    sources = sorted(directory.glob("*.py")) + sorted((directory.parent / "network_b").glob("*.py"))
    sources += [directory.parent / "route_a_control_screen" / name for name in
                ("run_network_b_screen.py", "network_b_live.py", "run_changsha_screen.py")]
    sources.append(directory.parent / "route_a" / "shocks.py")
    return {str(p.relative_to(directory.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources if not p.name.startswith("test_")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Re-evaluate saved frozen checkpoints without training or re-selection.")
    args = parser.parse_args()
    if args.seeds not in ([42], [42, 43, 44]) or args.workers < 1:
        parser.error("choose 42 or 42 43 44 and at least one worker")
    start = perf_counter()
    protocol.validate_partitions()
    torch.set_num_threads(1)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    saved = ARTIFACTS / "training.json"
    if args.evaluate_only:
        fit = verify_training(saved)
        if [t["seed"] for t in fit["training"]] != args.seeds:
            parser.error("training seeds do not match saved run")
    else:
        prices = tune_penalties(args.workers)
        print("Training penalties", prices, flush=True)
        stats = archives(prices, workers=args.workers)[2]
        print("Archives", stats, flush=True)
        fit = dict(prices=prices, archives=stats, training=[])
        for training in train_replicates(args.seeds, args.workers):
            fit["training"].append(training)
            write_json(ARTIFACTS / "trajectory_training.json", fit)
        from .arch_b import train_branches
        train_branches(fit["training"], args.workers)
        write_json(saved, bind_training(fit))
        fit = verify_training(saved)
    from .evaluate import evaluate
    from .report import render
    report = dict(fit, trials=[], source_sha256=fingerprint(), torch=torch.__version__,
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    for training in fit["training"]:
        print("Evaluating frozen policies", training["seed"], flush=True)
        fixed = report["trials"][0]["fast"] if report["trials"] else ()
        result = evaluate(load_policies(training), fit["prices"], training, args.workers,
                          fixed_trials=fixed)
        report["trials"].append(result)
        write_json(ARTIFACTS / f"evaluation_{training['seed']}.json", result)
    audit = ARTIFACTS.parent / "merge_audit.json"
    if audit.exists():
        report["merge_audit"] = json.loads(audit.read_text())
    report["wall_s"] = perf_counter()-start
    markdown = render(report)
    destination = ARTIFACTS.parent / "pilot1c_report"
    write_json(destination.with_suffix(".json"), report)
    destination.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown, flush=True)


if __name__ == "__main__":
    main()
