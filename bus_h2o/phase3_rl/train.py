"""Run each independent experiment in a bounded CPU pool."""

import argparse
import gc
import json
from hashlib import sha256
from itertools import product

from . import d3_transit_marl as d3, d4_offline_hybrid as d4
from .common import ARTIFACTS, MAX_WORKERS, load_model, run_pool, setup
from .protocol_rl import SEEDS
from .standard import RLPD, STANDARD_NAMES

D4 = d4.INTERCEPT_NAMES + STANDARD_NAMES
D3 = tuple(f"{name}_{cap}" for name in d3.D3_NAMES for cap in (72, 240))
JOBS = tuple(product((*d4.INTERCEPT_NAMES, RLPD, *reversed(d3.D3_NAMES),
                      *(name for name in STANDARD_NAMES if name != RLPD)), SEEDS))


def read_record(arm, seed):
    path = ARTIFACTS / f"{seed}_{arm}.json"
    record = json.loads(path.read_text())
    if (record["arm"] != arm or record["seed"] != seed
            or record["checkpoint"] != path.with_suffix(".pt").name
            or record["sha256"] != sha256(path.with_suffix(".pt").read_bytes()).hexdigest()):
        raise ValueError(f"Invalid checkpoint for {seed} {arm}")
    if (arm in D3 and "_faithful_" in arm
            and record["details"].get("credit_assignment") != d3.FAITHFUL_CREDIT):
        raise ValueError(f"Missing causal credit assignment for {seed} {arm}")
    return record


def run_job(task):
    arm, seed, prefix, stop_at_prefix = task
    setup(seed)
    print(f"Starting {seed} {arm}", flush=True)
    if arm in d3.D3_NAMES:
        d3.train(arm, seed, prefix=prefix, stop_at_prefix=stop_at_prefix)
    else:
        d4.train(arm, seed)
    gc.collect()
    return arm, seed


def _saved(arm, seed):
    """Fail closed on a digest or architecture mismatch. Missing files can be rebuilt."""
    try:
        record = read_record(arm, seed)
        load_model(arm, seed)
    except FileNotFoundError:
        return None
    return record


def pending_jobs(resume):
    for arm, seed in JOBS:
        if not resume:
            yield arm, seed, None, False
        elif arm in d3.D3_NAMES:
            prefix = _saved(arm + "_72", seed)
            extended = _saved(arm + "_240", seed)
            if prefix is None or extended is None:
                yield arm, seed, prefix, extended is not None
        elif _saved(arm, seed) is None:
            yield arm, seed, None, False


def pending(job):
    arm, seed = job
    names = (arm + "_72", arm + "_240") if arm in d3.D3_NAMES else (arm,)
    return any(_saved(name, seed) is None for name in names)


def train(workers=MAX_WORKERS, resume=False):
    jobs = list(pending_jobs(resume))
    print("Pending fits", len(jobs), "of", len(JOBS), flush=True)
    for i, job in enumerate(run_pool(run_job, jobs, workers, wave_size=workers*3), 1):
        print(f"Finished {i}/{len(jobs)}", job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS+1), default=MAX_WORKERS)
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))
