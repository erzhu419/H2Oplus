"""End-to-end checks against the frozen formal v2 HDF5 and collection ledgers."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pytest

# The pytest console script does not add the namespace package root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bus_h2o import mdp_contract_v7 as mdp
from bus_h2o.route_a import causal_offline_data as offline
from bus_h2o.route_a.baseline_contract import compute_uncompressed_h_H
from bus_h2o.route_a.causal_prior import load_prior
from bus_h2o.sumo_provenance import sha256


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("route_a_clean_210")
    offline.build_clean_210_sidecar(output_dir=out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_bytes())
    path = out_dir / offline.SIDECAR
    assert sha256(path) == manifest["sidecar_sha256"]
    assert sha256(offline.H5_PATH) == manifest["source_h5_sha256"]
    assert load_prior().sha256 == manifest["causal_prior_sha256"]
    with h5py.File(offline.H5_PATH, "r") as source, np.load(path, allow_pickle=False) as data:
        yield source, dict(data), manifest


def test_whole_episodes_and_quarantine(clean):
    source, data, manifest = clean
    policies = json.loads(source.attrs["policy_names"])
    expected = {"zero", "headway-gain-0.05", "headway-gain-0.1", "headway-gain-0.25",
                "headway-gain-0.5", "random-hurdle-p0.5-beta1-3", "random-hurdle-p0.5-uniform"}
    keep = source["policy_id"][:] != policies["myopic-welfare-v2"]
    rows = data["row_indices"]
    np.testing.assert_array_equal(rows, np.flatnonzero(keep))
    assert len(rows) == manifest["clean_rows"] == 2_874_121
    assert len(data["episode_id"]) == len(set(data["job_signature"])) == 210
    assert Counter(data["behavior_policy"]) == {p: 30 for p in expected}
    excluded = np.unique(source["episode_id"][:][~keep])
    assert len(excluded) == 30 and excluded.tolist() == manifest["quarantined_episode_ids"]
    assert not set(excluded).intersection(data["episode_id"])
    assert (manifest["source_sumo_version"], manifest["target_eval_sumo_version"]) == ("1.27.1", "1.25.0")
    offsets = data["episode_offsets"]
    np.testing.assert_array_equal(offsets, np.r_[0, np.flatnonzero(source["terminals"][:][keep]) + 1])
    np.testing.assert_array_equal(source["episode_id"][:][keep], np.repeat(data["episode_id"], np.diff(offsets)))
    np.testing.assert_array_equal(source["policy_id"][:][keep],
                                  np.repeat([policies[p] for p in data["behavior_policy"]], np.diff(offsets)))


def test_full_summary_ledger(clean):
    source, data, _ = clean
    shards = json.loads(source.attrs["source_shards"])
    for k, i in enumerate(data["episode_id"]):
        shard = shards[i]
        path = offline.DATASETS.joinpath(*Path(shard["path"]).parts[-4:]).with_suffix(".npz.json")
        summary = json.loads(path.read_bytes())
        p = summary["passengers"]
        assert summary["job_signature"] == data["job_signature"][k] == shard["job_signature"]
        assert data["demand_scale"][k] == summary["scenario"]["demand_scale"]
        assert data["behavior_policy"][k] == summary["policy_name"]
        assert data["N_dep"][k] == p["departed_passengers"]
        assert data["U_T"][k] == p["unfinished_passengers"] == p["departed_passengers"] - p["completed_passengers"]
        assert data["R_cmp"][k] == p["completed_passengers"] / p["departed_passengers"]
        assert data["W_T"][k] == p["accrued_wait_seconds_per_departed_passenger"]
        assert data["V_T"][k] == p["accrued_in_vehicle_seconds_per_departed_passenger"]
        assert data["Y_T"][k] == summary["passenger_welfare"]["accrued_generalized_seconds_per_departed_passenger"]
    # Exact before division. Independent divisions can round per-person values by one ULP.
    np.testing.assert_array_equal(data["generalized_passenger_seconds"],
                                  2 * data["wait_passenger_seconds"] + data["in_vehicle_passenger_seconds"])
    np.testing.assert_array_equal(data["Y_T"], data["generalized_passenger_seconds"] / data["N_dep"])
    np.testing.assert_array_max_ulp(data["Y_T"], 2 * data["W_T"] + data["V_T"], maxulp=1)


def test_baseline_and_clock(clean):
    source, data, _ = clean
    rows = data["row_indices"]
    times = source["event_decision_time_seconds"][:][rows]
    np.testing.assert_array_equal(data["progress"], times / 24_000)
    np.testing.assert_array_equal(data["next_progress"], (times + source["delta_t_seconds"][:][rows]) / 24_000)
    ends = data["episode_offsets"][1:] - 1
    assert np.all(data["next_progress"][ends] == 1)
    assert np.count_nonzero(data["next_b_x"][ends]) == 167
    np.testing.assert_array_equal(data["next_b_x"][ends], data["b_x"][ends])
    # Sample complete batches around true >5 ratios, including non-first AEC tokens.
    idx = mdp.RAW_EVENT_STATE_INDEX
    for prefix in ("", "next_"):
        raw = source["raw_" + prefix + "observations"][:8192]
        clipped = nonfirst = 0
        for i, state in enumerate(raw):
            event = mdp.current_event_v7(state)
            args = [event[idx[k]] for k in (
                "forward_headway_seconds", "target_forward_headway_seconds", "forward_bus_present",
                "backward_headway_seconds", "target_backward_headway_seconds", "backward_bus_present",
            )]
            clipped += int(args[0] > 5 * args[1] or args[3] > 5 * args[4])
            nonfirst += int(state[mdp.RAW_STATE_INDEX["current_decision_index"]] > 0)
            assert data[prefix + "b_x"][i] == compute_uncompressed_h_H(*args)
        assert clipped and nonfirst


def test_identical_clipped_ratios_can_require_different_holds():
    events = np.zeros((2, mdp.RAW_EVENT_STATE_DIM), dtype=np.float32)
    for name, value in {
        "forward_headway_seconds": 900, "backward_headway_seconds": [1260, 900],
        "forward_bus_present": 1, "backward_bus_present": 1, "bus_capacity": 50,
        "target_forward_headway_seconds": 180, "target_backward_headway_seconds": 180,
    }.items():
        events[:, mdp.RAW_EVENT_STATE_INDEX[name]] = value
    canonical = mdp.raw_event_to_local_canonical_v7(events, [25])
    np.testing.assert_array_equal(canonical[0], canonical[1])
    packed = np.stack([mdp.pack_event_batch_v7(events, i) for i in (0, 1)])
    baseline, _, _ = offline._features(packed, np.zeros((1, 1, 6)))
    np.testing.assert_array_equal(baseline, [60., 0.])


@pytest.mark.parametrize("prefix", ["", "next_"])
def test_prior_every_active_slot_across_demands(clean, prefix):
    source, data, _ = clean
    prior = load_prior()
    stops = {line.get("line_id_s"): line.get("stop_id_l").split()
             for line in ET.parse(offline.LINE_XML).iter("line_obj")}
    shards = json.loads(source.attrs["source_shards"])
    seen = defaultdict(set)
    original = defaultdict(set)
    rates = data[prefix + "arrival_rate"]
    assert rates.shape == (len(data["row_indices"]), 16)
    zeros = 0
    # Two independent realizations at each demand, including every prior and future slot.
    for demand in (0.75, 1., 1.25):
        for k in np.flatnonzero(data["demand_scale"] == demand)[:2]:
            start, end = data["episode_offsets"][k:k+2]
            lines = shards[data["episode_id"][k]]["event_line_index_to_id"]
            first = data["row_indices"][start]
            raw = source["raw_" + prefix + "observations"][first:first + end - start]
            slots = raw[:, 5:].reshape(len(raw), 16, 15)
            active = slots[:, :, 0] == 1
            assert np.all(rates[start:end][~active] == 0)
            for i, j in zip(*np.nonzero(active)):
                line = lines[int(slots[i, j, 1])]
                stop = stops[line][int(slots[i, j, 2])]
                time = raw[i, 0]
                value = rates[start + i, j]
                assert value == prior.rate(stop, line, time)
                if time < 18000:
                    key = (stop, line, int(time // 3600))
                    seen[key].add((demand, value))
                    original[key].add(slots[i, j, 9])
                    zeros += int(value == 0)
    shared = [key for key, values in seen.items() if len({d for d, _ in values}) == 3]
    assert zeros and shared and any(len(original[key]) > 1 for key in shared)
    assert all(len({v for _, v in seen[key]}) == 1 for key in shared)
    assert np.all(rates[data[prefix + "progress"] >= 0.75] == 0)


def test_causal_batch_encoding(clean):
    source, data, _ = clean
    batch = [60, 0, 59, 60, 634, data["episode_offsets"][1] - 1]
    for successor, prefix in [(False, ""), (True, "next_")]:
        encoded, baseline = offline.causal_observations(source, data, batch, successor=successor)
        np.testing.assert_array_equal(baseline, data[prefix + "b_x"][batch])
        np.testing.assert_array_equal(encoded[:, 0], data[prefix + "progress"][batch].astype(np.float32))
        raw = source["raw_" + prefix + "observations"][:batch[-1]+1][batch]
        raw[:, 14::15] = data[prefix + "arrival_rate"][batch]
        expected = mdp.raw_state_to_canonical_v7(raw, json.loads(source.attrs["station_max_by_line"]))
        np.testing.assert_array_equal(encoded, expected)
        assert np.any(encoded != source[prefix + "observations"][:batch[-1]+1][batch])


def test_conditional_support(clean):
    _, data, manifest = clean
    audit = manifest["action_support"]
    for label, n, near, zero, high in [
        ("overall", 2_874_121, 2_287_094, 2_228_848, 19_192),
        ("early", 395_850, 272_711, 238_194, 2_478),
        ("late", 2_478_271, 2_014_383, 1_990_654, 16_714),
    ]:
        row = audit[label]
        assert row["rows"] == n == sum(b["rows"] for b in row["by_b_x_seconds"].values())
        for key, count in [("within_5s", near), ("exact_zero", zero), ("at_least_55s", high)]:
            assert row[key] == count and row["fraction_" + key] == count / n
    for endpoint in (0, 60):
        count = np.count_nonzero(data["b_x"] == endpoint)
        assert audit["overall"]["by_b_x_seconds"][str(endpoint)]["rows"] == count
