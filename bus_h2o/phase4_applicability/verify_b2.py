"""Compare B2 training, checkpoint selection and recipient/donor results with Round 4."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import monotonic

import numpy as np

from . import controllers_p4 as ctrl, panel4a as a, panel4b as b
from .protocol_p4 import ARTIFACTS, FRESH_DEV_P4, LAYOUTS, VAL_ALLOCATION

REFERENCE = "fa5c86658e9c77fa45eb38e8ee2ac65a8c6bd7d5856518c27c4c7df7c558139f"
# All teacher input tensors and labels, in OFFLINE × LAYOUTS order at 9a8f36fe.
TEACHER_SHA256 = "952bf657db7888d65af1af61465ca0f06fe65841b86292609107b975595bfa75"
VALIDATION_SHA256 = "1db4e7a8215c655455f7ce152e823301aea9384e45711f7f0a414a4a4c22c624"
# Original B2 integer columns and occupancy events, independent of the cache directory.
ROWS_SHA256 = "f2ec44afe72cbfc55facc4b5d3c0b4b2cacb447798be0dec1ea2e26909d5ea73"


def check_panel_reference(index):
    rows = [[day, cell, info["manifest_sha256"], info["donor_sha256"], records]
            for (day, cell), (info, records) in index.items() if cell.b == 2]
    if a.digest(rows) != ROWS_SHA256:
        raise ValueError("B2 reference rows differ from 9a8f36fe")


def b2_jobs(pairs):
    return [(i, job) for i, job in enumerate(product(pairs, LAYOUTS)) if job[1][1] == 2]


def teacher_job(job):
    arrays = ctrl._teach(job)
    return len(arrays[-1]), [sha256(x.tobytes()).hexdigest() for x in arrays]


def training_check(workers):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 fast workers")
    a.worker_init()
    reference = json.loads((ARTIFACTS / "training.json").read_bytes())
    evidence = json.loads((a.DIAGNOSTICS / "stage41_physics_native_report.json").read_bytes())
    training = evidence["scientific_evidence"]["training"]
    if (training["per_episode"] != reference["per_episode"] or len(reference["fits"]) != 3 or
            any(x["curve"] != y["curve"] for x, y in zip(training["fits"], reference["fits"]))):
        raise ValueError("different teacher or candidate provenance")
    teacher, val = b2_jobs(ctrl.OFFLINE), b2_jobs(VAL_ALLOCATION)
    with ProcessPoolExecutor(max_workers=workers, initializer=a.worker_init) as pool:
        results = list(pool.map(teacher_job, [job for _, job in teacher]))
    if (len(results) != 144 or [n for n, _ in results] != [training["per_episode"][i] for i, _ in teacher]
            or a.digest(results) != TEACHER_SHA256):
        raise ValueError("teacher count, feature or label drift")
    print("Matched", len(results), "teacher tensors and labels", flush=True)
    expected = np.load(ARTIFACTS / "validation.npy")[[i for i, _ in val]]
    with ProcessPoolExecutor(max_workers=workers, initializer=ctrl._prepare,
                             initargs=(training["fits"],)) as pool:
        scores = np.asarray(list(pool.map(ctrl._validate, [job for _, job in val])))
    if (scores.size != 1152 or not np.array_equal(scores, expected)
            or sha256(scores.tobytes()).hexdigest() != VALIDATION_SHA256):
        raise ValueError("validation drift")
    result = dict(teacher=len(results), teacher_sha256=a.digest(results), validation=scores.size,
                  validation_sha256=sha256(scores.tobytes()).hexdigest(), changed=0,
                  fast_sha256=a.file_sha(Path(__file__).with_name("fast.py")))
    (ARTIFACTS / "b2_training_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def panel_job(job):
    day, cell = job
    info, tape, donor = b.header(day, cell, _generation)
    path = b.CACHE / _generation / (a.digest([day, cell]) + ".jsonl")
    rows = a.read_cache(path, info, b.PLAN[cell])
    differences = []
    donors = 0
    for key, old in rows.items():
        new = b.episode(_models, key, tape, donor)
        donors += int("donor_guard" in new)
        if new != old:
            differences.append([day, list(cell), key, new])
    gc.collect()
    return len(rows), donors, differences


def run_panel(workers):
    from . import report_panel4a as ra, report_panel4b_4c as r
    global _models, _generation
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 fast workers")
    a.worker_init()
    _models, frozen = a.frozen_inputs(load=True)
    reference = ra.cache_inputs(b.CACHE, b.inputs(frozen))
    _generation = a.digest(reference)
    index, _ = r.index_panel(b, r.read_cache(b, reference), _generation)
    check_panel_reference(index)
    del index
    jobs = [(day, cell) for cell in b.PLAN if cell.b == 2 for day in FRESH_DEV_P4]
    start = monotonic()
    scored = donors = 0
    changes = []
    with ProcessPoolExecutor(max_workers=workers, initializer=a.worker_init) as pool:
        for i, (n, d, changed) in enumerate(pool.map(panel_job, jobs), 1):
            scored += n
            donors += d
            changes.extend(changed)
            if i == 1 or i % 16 == 0:
                print(i, "/", len(jobs), "tapes", scored + donors, "runs", len(changes),
                      "changed rows", round(monotonic()-start), "s", flush=True)
    result = dict(reference=REFERENCE, generation=a.digest(b.inputs(frozen)), recipients=scored,
                  donors=donors, changes=changes)
    (ARTIFACTS / "b2_panel_check.json").write_text(json.dumps(result, indent=2) + "\n")
    if changes or scored + donors != 13824:
        raise ValueError("B2 cache reconciliation failed")
    print(result, flush=True)


def receipts(frozen):
    panel = json.loads((ARTIFACTS / "b2_panel_check.json").read_bytes())
    training = json.loads((ARTIFACTS / "b2_training_check.json").read_bytes())
    scores = np.load(ARTIFACTS / "validation.npy")[[i for i, _ in b2_jobs(VAL_ALLOCATION)]]
    if panel != dict(reference=REFERENCE, generation=a.digest(b.inputs(frozen)),
                     recipients=13056, donors=768, changes=[]):
        raise ValueError("incomplete B2 panel verification")
    if training != dict(teacher=144, teacher_sha256=TEACHER_SHA256, validation=1152, changed=0,
                        validation_sha256=sha256(scores.tobytes()).hexdigest(),
                        fast_sha256=frozen["source_sha256"]["phase4_applicability/fast.py"]):
        raise ValueError("incomplete B2 training verification")
    if training["validation_sha256"] != VALIDATION_SHA256:
        raise ValueError("B2 validation reference drift")
    return dict(panel=panel, training=training, rows_sha256=ROWS_SHA256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--scope", choices=("panel", "training", "all"), default="all")
    args = parser.parse_args()
    if args.scope != "panel":
        training_check(args.workers)
    if args.scope != "training":
        run_panel(args.workers)
