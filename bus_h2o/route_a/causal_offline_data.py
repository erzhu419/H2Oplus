"""Build the Route A warm-start sidecar with python -m bus_h2o.route_a.causal_offline_data.

row_indices maps clean rows to the frozen HDF5. Episode i occupies the half-open
slice episode_offsets[i]:episode_offsets[i+1]. Its episode_id is the original
HDF5 ID. Use causal_observations to encode raw states with the sidecar rates.
The original canonical observations still contain realized demand.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from bus_h2o import mdp_contract_v7 as mdp
from bus_h2o.sumo_provenance import FORMAL_V7_SUMO_VERSION, sha256
from .causal_prior import HOURS, PACKAGE, PRIOR_PATH, load_prior

DATASETS = PACKAGE.parent / "datasets_v7"
SOURCE = DATASETS / "formal_v2_full"
H5_PATH = SOURCE / "transit_smdp_v7_formal_v2.h5"
MATRIX_PATH = SOURCE / "combined_matrix_manifest.json"
OUTPUT_DIR = DATASETS / "route_a_clean_210"
SIDECAR = "clean_210_sidecar.npz"
LINE_XML = PACKAGE.parent / "sumo_env/initialize_obj/save_obj_line.add.xml"
HORIZON = 24_000
SOURCE_SUMO = "1.27.1"
# Keep the actual collection labels, including its spelling of gains 0.10 and 0.50.
CLEAN_POLICIES = (
    "zero", "headway-gain-0.05", "headway-gain-0.1", "headway-gain-0.25",
    "headway-gain-0.5", "random-hurdle-p0.5-beta1-3", "random-hurdle-p0.5-uniform",
)
QUARANTINE = "myopic-welfare-v2"
SLOT = {name: i for i, name in enumerate(mdp.RAW_SLOT_NAMES)}
N_SLOTS = mdp.MAX_SIMULTANEOUS_DECISIONS


def _episode_metadata(summary):
    """Use the complete ledger, including the cost before the first decision."""
    p, welfare = summary["passengers"], summary["passenger_welfare"]
    n, completed = p["departed_passengers"], p["completed_passengers"]
    unfinished = p["unfinished_passengers"]
    wait = p["accrued_wait_seconds_total"]
    ride = p["accrued_in_vehicle_seconds_total"]
    cost = welfare["accrued_generalized_passenger_seconds"]
    if not (
        0 < n == summary["scenario"]["scaled_total_persons"]
        and n - completed == unfinished == sum(p["state_counts_at_horizon"].values())
        and p["completion_rate"] == completed / n
        and cost == 2 * wait + ride
        and welfare["accrued_generalized_seconds_per_departed_passenger"] == cost / n
        and p["accrued_wait_seconds_per_departed_passenger"] == wait / n
        and p["accrued_in_vehicle_seconds_per_departed_passenger"] == ride / n
    ):
        raise ValueError(f"Passenger ledger mismatch for {summary['job_signature']}")
    return dict(
        job_signature=summary["job_signature"], behavior_policy=summary["policy_name"],
        demand_scale=summary["scenario"]["demand_scale"], sumo_seed=summary["sumo_seed"],
        demand_realization_seed=summary["scenario"]["selection_seed"],
        N_dep=n, completed=completed, U_T=unfinished, R_cmp=completed / n,
        Y_T=cost / n, W_T=wait / n, V_T=ride / n,
        generalized_passenger_seconds=cost, wait_passenger_seconds=wait,
        in_vehicle_passenger_seconds=ride,
    )


def _join_episodes(h5, matrix):
    """Match all 240 summaries by signature. Matrix order differs from shard order."""
    jobs = {j["signature"]: j for j in matrix["jobs"]}
    shards = json.loads(h5.attrs["source_shards"])
    policies = json.loads(h5.attrs["policy_names"])
    if not (len(jobs) == len(matrix["jobs"]) == len(shards) == 240
            and set(policies) == set(CLEAN_POLICIES) | {QUARANTINE}):
        raise ValueError("Unexpected formal v2 collection matrix")
    lines = shards[0]["event_line_index_to_id"]
    ends = np.flatnonzero(h5["terminals"][:]) + 1
    if len(ends) != len(shards) or ends[-1] != len(h5["episode_id"]):
        raise ValueError("Incomplete trajectories")
    bounds = np.r_[0, ends]
    fields = ("episode_id", "trajectory_id", "source_shard_id", "policy_id",
              "policy_seed", "sumo_seed", "demand_realization_seed", "demand_scale")
    columns = {k: h5[k][:] for k in fields}
    episodes, excluded = [], []
    digest = hashlib.sha256()
    for i, shard in enumerate(shards):
        job = jobs.pop(shard["job_signature"])
        # Rebase absolute paths from the collection checkout.
        relative = Path(job["output"]).relative_to(Path(matrix["collector"]).parents[1])
        path = PACKAGE.parents[1] / relative
        data = path.with_suffix(".npz.json").read_bytes()
        digest.update(hashlib.sha256(data).digest())
        summary = json.loads(data)
        meta = _episode_metadata(summary)
        policy = meta["behavior_policy"]
        start, end = bounds[i:i+2]
        expected = (i, i, i, policies[policy], summary["policy_seed"], meta["sumo_seed"],
                    meta["demand_realization_seed"], meta["demand_scale"])
        if not (
            summary["job_signature"] == job["signature"]
            and summary["shard"] == shard["path"] == job["output"]
            and summary["shard_sha256"] == shard["sha256"]
            and summary["event_identity"]["line_index_to_id"] == shard["event_line_index_to_id"] == lines
            and summary["scenario"]["manifest_sha256"] == job["scenario"]["sha256"]
            and meta["demand_scale"] == job["scenario"]["demand_scale"]
            and meta["demand_realization_seed"] == job["scenario"]["selection_seed"]
            and meta["sumo_seed"] == job["sumo_seed"]
            and summary["policy_seed"] == job["policy_seed"]
            and policy == job["policy"]["policy_name"]
            and summary["runtime"]["sumo_version"] == job["sumo_version"]
            == matrix["sumo_version"] == f"Eclipse SUMO sumo {SOURCE_SUMO}"
            and summary["training_eligible"] and not summary["diagnostic"]
            and summary["episode"]["observed_end_time_seconds"] == HORIZON
            and summary["episode"]["transitions"] == end - start
            and all(np.all(columns[k][start:end] == v) for k, v in zip(fields, expected))
        ):
            raise ValueError(f"Collection join failed for shard {i} at {relative}")
        if policy == QUARANTINE:
            excluded.append(i)
        else:
            episodes.append(dict(episode_id=i, **meta))

    cells = Counter((e["behavior_policy"], e["demand_scale"]) for e in episodes)
    if len(excluded) != 30 or cells != {(p, d): 10 for p in CLEAN_POLICIES for d in (0.75, 1., 1.25)}:
        raise ValueError("Expected 30 quarantined and 210 balanced clean episodes")
    metadata = {key: np.asarray([e[key] for e in episodes]) for key in episodes[0]}
    return metadata, bounds, lines, excluded, digest.hexdigest()


def _rate_table(lines, prior):
    """Map HDF5 line/station indices to physical stops in published route order."""
    expected = json.loads(PRIOR_PATH.read_bytes())["provenance"]["source_sha256"]
    if sha256(LINE_XML) != expected[LINE_XML.name]:
        raise ValueError("Published stop order differs from the causal prior")
    stops = {x.attrib["line_id_s"]: x.attrib["stop_id_l"].split()
             for x in ET.parse(LINE_XML).iter("line_obj")}
    # The last column is the prior's zero tail, including terminal t=24000.
    table = np.full((len(lines), max(map(len, stops.values())), HOURS + 1), np.nan)
    for i, line in enumerate(lines):
        for j, stop in enumerate(stops[line]):
            table[i, j] = [prior.rate(stop, line, h * 3600) for h in range(HOURS + 1)]
    return table


def _features(raw, table):
    """Compute one block of current or successor features in physical units."""
    time = raw[:, mdp.RAW_STATE_INDEX["decision_time_seconds"]].astype(np.float64)
    current = raw[:, mdp.RAW_STATE_INDEX["current_decision_index"]].astype(np.intp)
    slots = raw[:, len(mdp.RAW_PREFIX_NAMES):].reshape(len(raw), N_SLOTS, mdp.RAW_SLOT_WIDTH)
    event = slots[np.arange(len(raw)), current].astype(np.float64)
    if not (np.all(event[:, SLOT["active"]] == 1) and np.all((0 <= time) & (time <= HORIZON))):
        raise ValueError("Invalid decision slot or operating clock")

    # Vectorized compute_uncompressed_h_H. Promote before subtracting, use
    # presence masks and clip only the final hold, never either headway ratio.
    def deviation(direction):
        return np.where(event[:, SLOT[direction + "_bus_present"]],
                        event[:, SLOT[direction + "_headway_seconds"]]
                        - event[:, SLOT["target_" + direction + "_headway_seconds"]], 0.)

    baseline = np.clip((deviation("backward") - deviation("forward")) / 2, 0., 60.)
    rows, active = np.nonzero(slots[:, :, SLOT["active"]])
    line = slots[rows, active, SLOT["line_id"]].astype(np.intp)
    station = slots[rows, active, SLOT["station_index"]].astype(np.intp)
    hour = np.minimum((time // 3600).astype(np.intp), HOURS)
    rates = np.zeros((len(raw), N_SLOTS), dtype=np.float64)
    rates[rows, active] = table[line, station, hour[rows]]
    if (np.any(line < 0) or np.any(station < 0) or not np.isfinite(rates).all()
            or not np.isfinite(baseline).all()):
        raise ValueError("Unmapped active stop or invalid baseline")
    return baseline, rates, time / HORIZON


def _support(actions, baseline, station):
    def counts(a, b):
        n = len(b)
        near = int(np.count_nonzero(np.abs(a - b) <= 5))
        zero = int(np.count_nonzero(a == 0))
        high = int(np.count_nonzero(a >= 55))
        return dict(rows=n, within_5s=near, fraction_within_5s=near / n,
                    exact_zero=zero, fraction_exact_zero=zero / n,
                    at_least_55s=high, fraction_at_least_55s=high / n)

    def stratum(a, b):
        bins = {"0": b == 0, "(0,5]": (0 < b) & (b <= 5), "(5,30]": (5 < b) & (b <= 30),
                "(30,55)": (30 < b) & (b < 55), "[55,60)": (55 <= b) & (b < 60), "60": b == 60}
        q = [0, 25, 50, 75, 90, 95, 99, 100]
        return dict(**counts(a, b), b_x_mean_seconds=float(b.mean()),
                    b_x_percentiles_seconds=dict(zip(map(str, q), np.percentile(b, q))),
                    by_b_x_seconds={k: counts(a[m], b[m]) for k, m in bins.items() if m.any()})

    early = station <= 4
    return dict(strata="Early = stop_index 0–4, late = stop_index >= 5, all trips.",
                overall=stratum(actions, baseline),
                early=stratum(actions[early], baseline[early]),
                late=stratum(actions[~early], baseline[~early]))


def _build_arrays(h5, metadata, bounds, table):
    ids = metadata["episode_id"]
    offsets = np.r_[0, np.cumsum(np.diff(bounds)[ids])]
    rows = np.concatenate([np.arange(bounds[i], bounds[i+1], dtype=np.int32) for i in ids])
    arrays = dict(row_indices=rows, episode_offsets=offsets, **metadata)
    for prefix, name in (("", "raw_observations"), ("next_", "raw_next_observations")):
        source = h5[name]
        baseline = np.empty(len(rows))
        rates = np.empty((len(rows), N_SLOTS))
        progress = np.empty(len(rows))
        for k, i in enumerate(ids):
            dest = slice(offsets[k], offsets[k+1])
            raw = source[bounds[i]:bounds[i+1]]
            baseline[dest], rates[dest], progress[dest] = _features(raw, table)
        arrays[prefix + "b_x"] = baseline
        arrays[prefix + "arrival_rate"] = rates
        arrays[prefix + "progress"] = progress
    return arrays


def causal_observations(h5, arrays, indices, *, successor=False):
    """Encode a batch of clean row positions, preserving order and duplicates.

    Pass the arrays loaded once with dict(np.load(...)) for repeated batches.
    The returned baseline stays float64, separate from the v7 float32 encoder.
    """
    prefix = "next_" if successor else ""
    rows, inverse = np.unique(arrays["row_indices"][indices], return_inverse=True)
    raw = h5["raw_" + prefix + "observations"][rows][inverse]
    first = mdp.RAW_STATE_INDEX["slot_00_eligible_arrival_rate_per_second"]
    raw[:, first::mdp.RAW_SLOT_WIDTH] = arrays[prefix + "arrival_rate"][indices]
    station_max = json.loads(h5.attrs["station_max_by_line"])
    states = mdp.raw_state_to_canonical_v7(raw, station_max, route_a_strict=True)
    return states, arrays[prefix + "b_x"][indices]


def build_clean_210_sidecar(output_dir=OUTPUT_DIR):
    """Verify the frozen inputs, write the compressed sidecar and return its manifest."""
    output_dir = Path(output_dir)
    h5_sha = sha256(H5_PATH)
    matrix_sha = sha256(MATRIX_PATH)
    source_summary = json.loads(H5_PATH.with_suffix(".h5.summary.json").read_bytes())
    if h5_sha != source_summary["dataset_sha256"]:
        raise ValueError("Frozen HDF5 checksum mismatch")
    prior = load_prior()
    with h5py.File(H5_PATH, "r", rdcc_nbytes=16 * 1024**2) as h5:
        if (json.loads(h5.attrs["collection_matrix"])["sha256"] != matrix_sha
                or tuple(json.loads(h5.attrs["raw_state_names"])) != mdp.RAW_STATE_NAMES):
            raise ValueError("Collection manifest or raw v7 schema mismatch")
        matrix = json.loads(MATRIX_PATH.read_bytes())
        meta, bounds, lines, excluded, summaries_sha = _join_episodes(h5, matrix)
        arrays = _build_arrays(h5, meta, bounds, _rate_table(lines, prior))
        rows = arrays["row_indices"]
        actions = mdp.policy_action_to_hold_seconds_v7(h5["actions"][:, 0][rows])
        support = _support(actions, arrays["b_x"], h5["event_station_index"][:][rows])

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / SIDECAR
    np.savez_compressed(path, **arrays)
    manifest = dict(
        schema="route-a-clean-210-v1", sidecar=SIDECAR, sidecar_sha256=sha256(path),
        source_h5=H5_PATH.name, source_h5_sha256=h5_sha, collection_matrix_sha256=matrix_sha,
        summaries_sha256_in_shard_order=summaries_sha, causal_prior_sha256=prior.sha256,
        source_sumo_version=SOURCE_SUMO, target_eval_sumo_version=FORMAL_V7_SUMO_VERSION,
        runtime_disclosure="Mixed-runtime warm-start sensitivity only.",
        horizon_seconds=HORIZON, source_episodes=len(bounds)-1, source_rows=int(bounds[-1]),
        clean_episodes=len(meta["episode_id"]), clean_rows=len(rows),
        behavior_policy_counts=dict(Counter(meta["behavior_policy"].tolist())),
        quarantined_policy=QUARANTINE, quarantined_episode_ids=excluded,
        quarantined_episodes=len(excluded), quarantined_rows=int(bounds[-1])-len(rows),
        row_mapping="row_indices are zero-based HDF5 rows. episode_offsets are clean slice boundaries.",
        rate_units="Passengers/s per slot, zero for inactive slots and times >= 18000 s.",
        episode_units="Y_T, W_T, V_T are seconds per departed passenger. U_T is a count. R_cmp is a fraction.",
        action_support=support,
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return manifest


if __name__ == "__main__":
    result = build_clean_210_sidecar()
    print(f"{result['clean_episodes']} clean episodes, {result['clean_rows']:,} rows, "
          f"{result['quarantined_episodes']} quarantined")
    print(OUTPUT_DIR / SIDECAR, result["sidecar_sha256"])
