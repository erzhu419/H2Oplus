"""Rebuild Panel 1 with read-only Git plumbing, byte hashes and frozen rows.

Run from the track root with `python -B -m bus_h2o.phase3_changsha_bridge.lineage`.
This never imports code from the sibling repositories or loads pickled weights.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[1]
DIAGNOSTICS = HERE / "diagnostics"
PRE = Path("workflow/03_diagnosis/batch_004_phase3-comparators-and-changsha/"
           "pre_phase3_repo_fingerprints.json")
CATEGORICAL = "Catetorical-Feature-SAC-in-bus-simulation"
SIBLINGS = ("offline-sumo", CATEGORICAL, "SUMO_ruiguang_parent")
ARCHIVES = ("v19_completion_safety", "v20_full_control", "v20_formal_confirmation")
PAPER_059 = ("https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/"
             "tdag059/71188784/tdag059.pdf#page=5")
PAPER_005 = "https://academic.oup.com/tse/article/8/2/tdag005/8530551"
# Paper Tables 3 and 4. The frozen CSV is independently regrouped below.
PUBLISHED_RETURNS = {
    "BC": [-1209223, -1449793], "CQL": [-1017335, -1137603],
    "RE-SAC": [-727432, -735626], "OnlineSAC": [-789432, -796868],
    "WSRL": [-710544, -730584], "RLPD-0.50": [-729183, -740084],
    "WSRL-E10": [-772436, -778954], "RLPD-E10": [-722980, -732784],
}


def _check(ok, message):
    if not ok:
        raise AssertionError(message)


def _git(repo, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), *args])


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            sha.update(part)
    return sha.hexdigest()


def reference_path():
    for root in (TRACK, *TRACK.parents):
        if (root / PRE).is_file():
            return root / PRE
    raise FileNotFoundError(PRE)


# Unscoped parent Git diff measured at track preflight. The separate file
# inventory was first measured during the lineage audit, after track startup.
INITIAL_PARENT = "c08697a33e8ff3c6b2df8757d893ca6d5e962db3d699cf4736143d6e73924969"
INITIAL_SUMO_FILES = "2a0f05f9f61124186905c7f582082b9ff9cfa20cb4fe059b537381592fd28685"
FROZEN_MASTER = "e5f1f4fb2e1a8875e8fa5066ec004fe8740b2ddc"


def gitlink_target(diff):
    """Return the new commit only for a single H2Oplus gitlink patch from frozen master."""
    match = re.fullmatch(
        r"diff --git a/H2Oplus b/H2Oplus\n"
        r"index ([0-9a-f]{4,40})\.\.([0-9a-f]{4,40}) 160000\n"
        r"--- a/H2Oplus\n\+\+\+ b/H2Oplus\n@@ -1 \+1 @@\n"
        rf"-Subproject commit {FROZEN_MASTER}\n"
        # Git appends this marker for local edits inside the submodule.
        r"\+Subproject commit ([0-9a-f]{40})(?:-dirty)?\n", diff)
    if match:
        old, new, target = match.groups()
        if FROZEN_MASTER.startswith(old) and target.startswith(new) and target != FROZEN_MASTER:
            return target
    return None


def _sumo_files(root):
    files = {p.relative_to(root).as_posix(): _digest(p)
             for p in sorted(root.rglob("*")) if p.is_file()}
    content = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    tree = hashlib.sha256(content).hexdigest()
    return dict(file_count=len(files), tree_sha256=tree, initial_tree_sha256=INITIAL_SUMO_FILES,
                matches_initial=tree == INITIAL_SUMO_FILES)


def _state(root, pathspec=()):
    actual = {
        "branch": _git(root, "branch", "--show-current").decode().strip(),
        "head": _git(root, "rev-parse", "HEAD").decode().strip(),
    }
    unstaged = _git(root, "diff", "--binary", *pathspec)
    staged = _git(root, "diff", "--binary", "--cached", *pathspec)
    for label, delta in (("unstaged", unstaged), ("staged", staged)):
        actual[label + "_diff_sha256"] = hashlib.sha256(delta).hexdigest()
        actual[label + "_diff_bytes"] = len(delta)
    return actual, unstaged


def verify_siblings(reference=None, *, strict=True):
    """Require raw equality by default. Report the scoped SUMO observation too.

    The sole non-strict exception is the H2Oplus gitlink from frozen master
    to the checked-out HEAD. The historical parent digest is descriptive only.
    """
    repos = json.loads(Path(reference or reference_path()).read_bytes())["repos"]
    observations = {}
    for name in SIBLINGS:
        root = Path(repos[name]["path"])
        actual, delta = _state(root)
        expected = {k: repos[name][k] for k in actual}
        row = dict(actual, expected=expected, matches_pre_phase3=actual == expected)
        scoped = actual
        if name == "SUMO_ruiguang_parent":
            scoped, _ = _state(root, ("--", "SUMO_ruiguang/"))
            diff_text = delta.decode()
            h2o_head = _git(root / "H2Oplus", "rev-parse", "HEAD").decode().strip()
            gitlink_only = (
                actual["branch"] == expected["branch"] and actual["head"] == expected["head"]
                and actual["staged_diff_bytes"] == 0
                and actual["staged_diff_sha256"] == expected["staged_diff_sha256"]
                and _git(root, "diff", "--name-only") == b"H2Oplus\n"
                and gitlink_target(diff_text) == h2o_head
            )
            row.update(pathspec="SUMO_ruiguang/", scoped=scoped,
                       initial_parent_sha256=INITIAL_PARENT, sumo_files=_sumo_files(root / "SUMO_ruiguang"),
                       matches_initial_parent=actual["unstaged_diff_sha256"] == INITIAL_PARENT,
                       gitlink_only_h2oplus=gitlink_only)
            _check(row["sumo_files"]["file_count"] == 165 and row["sumo_files"]["matches_initial"],
                   "SUMO files changed during audit")
            if actual != expected:
                _check(not strict and gitlink_only, "unscoped SUMO parent fingerprint mismatch")
                row["gitlink_diff"] = diff_text
        row["scoped_matches_pre_phase3"] = scoped == expected
        _check(scoped == expected, f"pre-phase fingerprint mismatch for {name}")
        observations[name] = row
    return observations


def _config_files(path):
    config = ET.parse(path)
    files = {}
    for tag in ("net-file", "additional-files", "route-files"):
        for name in config.find("input/" + tag).get("value").split(","):
            file = (path.parent / name.strip()).resolve()
            _check(file.name not in files, "ambiguous input basename")
            files[file.name] = file
    return files


def _base_assets(root):
    config = root / "online_control/control_sim_traci_period.sumocfg"
    paths = [config, *_config_files(config).values(),
             *sorted((config.parent / "initialize_obj").glob("save_obj_*.add.xml")),
             config.parent / "intersection_delay/a_sorted_busline_edge.xml"]
    return {p.relative_to(root).as_posix(): _digest(p) for p in paths}


def _historical_assets(row):
    """Archived runtime SHA records and demand-source hashes, distinct from Git blobs."""
    files = {}
    for group in (row["scenario"]["source_content_sha256"],
                  row["scenario"]["runtime_input_sha256"], row["source_sha256"]):
        for path, digest in group.items():
            if "SUMO_ruiguang/" in path and path.endswith((".xml", ".sumocfg")):
                relative = path.split("SUMO_ruiguang/")[-1]
                _check(files.setdefault(relative, digest) == digest, "source hash collision")
    return files


def _scenarios(network):
    """Hash exactly the private nominal inputs used for the live bridge."""
    from bus_h2o.route_a.continuation import prepared_scenario
    from bus_h2o.route_a.pilot_1a_runner import generate_scenario

    variants = []
    with TemporaryDirectory(prefix="lineage_") as tmp:
        for block in (9101, 9102):
            for demand in (0.75, 1.0, 1.25):
                folder = generate_scenario(block, demand, scenario_root=tmp, sumo_root=network)
                for continuation in (False, True):
                    with prepared_scenario(folder, online_control=network / "online_control",
                                           continuation=continuation) as episode:
                        data = _config_files(episode.config_path)
                        hashes = {k: _digest(v) for k, v in data.items()}
                        for obj in (episode.root_dir / "initialize_obj").glob("*.xml"):
                            hashes[obj.name] = _digest(obj)
                        counts = {key: episode.metadata[key] for key in (
                            "core_count", "background_count", "trip_count", "demand_seed")}
                        variants.append(dict(block=block, demand=demand, continuation=continuation,
                                             sha256=hashes, **counts))
    return variants


def _archive(root):
    """Recompute historical scores from the archived W, V and departure counts."""
    import h5py

    frozen = _git(TRACK, "rev-parse", "e5f1f4fb^{commit}").decode().strip()
    route_a = _git(TRACK, "rev-parse", "feat/route-a-overhaul").decode().strip()
    result = {"frozen_master": frozen, "route_a": route_a, "rollups": {},
              "matched_parent_checkpoints": {}, "derived_passenger_sha256": {}}
    historical = {}
    for group in ARCHIVES:
        folder = Path("reproducibility") / ("h2oplus_" + group + "_results")
        index = {}
        for line in _git(TRACK, "ls-tree", "-r", frozen, "--", folder.as_posix()).splitlines():
            metadata, path = line.decode().split("\t", 1)
            index[path] = metadata.split()[2]
        _check(not _git(TRACK, "diff", "--name-only", frozen, route_a, "--", str(folder)),
               f"archives changed on Route A in {group}")
        scores = defaultdict(list)
        for key, blob in sorted(index.items()):
            if "h2oplus-v19-completion-safety-" not in key or not Path(key).match("sumo_seed*.json"):
                continue
            data = (TRACK / key).read_bytes()
            # Check the actual row being read against the immutable Git object.
            actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            _check(actual == blob, f"altered archival episode {key}")
            row = json.loads(data)
            if not historical:
                result["archive_hash_source"] = key
                result["contract"] = {
                    "raw_prefix_and_first_slot": row["raw_state_names"][:20],
                    "canonical_prefix_and_first_slot": row["canonical_state_names"][:19],
                    **row["contract"],
                }
            assets = _historical_assets(row)
            for name, sha in assets.items():
                _check(historical.setdefault(name, sha) == sha, f"base asset changed in {key}")
            result.setdefault("asset_count_by_archive", {})[group] = len(assets)
            result["derived_passenger_sha256"][Path(key).parent.name] = {
                name: sha for name, sha in row["scenario"]["scenario_sha256"].items()
                if name.endswith(".xml")}
            _check(row["episode"]["observed_end_time_seconds"] == 24000, "archive horizon")
            p = row["passengers"]
            y = (2 * p["accrued_wait_seconds_total"] + p["accrued_in_vehicle_seconds_total"]
                 ) / p["departed_passengers"]
            _check(math.isclose(y, row["passenger_welfare"][
                "accrued_generalized_seconds_per_departed_passenger"]), "historical welfare drift")
            variant = row["method"].split("-seed")[0].split("safety-")[-1]
            scores[variant].append((y, p["completion_rate"], row["sumo_seed"],
                                    row["scenario"]["selection_seed"], row["runtime"]["sumo_version"]))
        result["rollups"][group] = {
            variant: {"episodes": len(rows), "Y_departed": statistics.mean(ys),
                      "completion": statistics.mean(rs), "sumo_seeds": sorted(set(seeds)),
                      "passenger_seeds": sorted(set(demand)), "sumo": sorted(set(versions))}
            for variant, rows in scores.items()
            for ys, rs, seeds, demand, versions in [zip(*rows)]
        }
        _check(len(scores["quarter-load-sixty"]) == (150 if group == ARCHIVES[-1] else 45),
               "missing v19/v20 reserve rows")
    representative = json.loads((TRACK / result["archive_hash_source"]).read_bytes())
    file = root / "bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5"
    with h5py.File(file, "r") as h:
        result["dataset"] = dict(sha256=_digest(file), transitions=len(h["rewards"]),
                                 raw_width=h["raw_observations"].shape[1],
                                 canonical_width=h["observations"].shape[1],
                                 reward_semantics=h.attrs["reward_semantics"],
                                 transition_semantics=h.attrs["transition_semantics"])
    _check(result["dataset"]["sha256"] == representative["dataset"]["sha256"],
           "v7 HDF5 differs from archive")
    methods = TRACK / "reproducibility/h2oplus_v19_completion_safety_evaluation_methods_v1.json"
    for method in json.loads(methods.read_bytes())["methods"]:
        if method["variant"] == "quarter-load-sixty":
            checkpoint = root / "reproducibility" / method["checkpoint"]
            sha = _digest(checkpoint)
            _check(sha == method["checkpoint_sha256"], "historical parent checkpoint drift")
            result["matched_parent_checkpoints"][method["checkpoint"]] = sha
    _check(len(result["matched_parent_checkpoints"]) == 5, "missing parent checkpoints")
    return historical, result


def _tdag005(root):
    import numpy as np
    import openpyxl

    source = root / "env/data"
    books = {}
    for path in sorted(source.glob("*.xlsx")):
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            rows = list(workbook.active.values)[1:]
            books[path.name] = dict(sha256=_digest(path), rows=len(rows))
            if path.name == "time_table.xlsx":
                books[path.name]["last_launch_seconds"] = max(row[0] for row in rows)
        finally:
            workbook.close()
    rewards = root / "model/sac_v2_bus/rewards.npy"
    return {
        "published": {"source": PAPER_005, "features": [
            "bus", "station", "time period", "direction", "forward headway",
            "backward headway", "segment velocity"],
            "abstract_approximate_episode_returns": [-430000, -530000]},
        "implementation": {
            "workbooks": books, "config": json.loads((root / "env/config.json").read_bytes()),
            "SUMO_assets": [p.relative_to(root).as_posix()
                            for pattern in ("*.net.xml", "*.rou.xml", "*.sumocfg")
                            for p in sorted(root.rglob(pattern))],
            "raw_fields": 7 + books["route_news.xlsx"]["rows"] // 2,
            "model_files": sorted(p.relative_to(root).as_posix()
                                  for p in (root / "model").rglob("*") if p.is_file()),
            "unattributed_rewards": np.load(rewards, allow_pickle=False).tolist(),
            "reward_array_sha256": _digest(rewards),
            "sources": {name: _digest(root / name) for name in (
                "env/bus.py", "env/sim.py", "env/station.py", "sac_v2_bus.py")},
        },
    }


def _hold_v3(path):
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        policy = f["policy_id"][:]
        observed = f["observations"][:, 10]
        return dict(
            sha256=_digest(path), observations=list(f["observations"].shape),
            actions=list(f["actions"].shape), model=json.loads(f.attrs["model_spec"]),
            policies={k: int((policy == v).sum()) for k, v in json.loads(f.attrs["policy_names"]).items()},
            terminal_flags=int(np.count_nonzero(f["terminals"][:])),
            timeout_flags=int(np.count_nonzero(f["timeouts"][:])),
            observation_time_max=float(observed.max()),
            observations_after_18000=int((observed > 18000).sum()),
        )


MEASURES = ("return", "passenger_wait_mean_s", "passenger_in_vehicle_mean_s",
            "passenger_total_mean_s", "completed_passenger_legs", "hold_mean_s")


def _summary(rows):
    result = {"n": len(rows)}
    for metric in MEASURES:
        values = [r[metric] for r in rows]
        result[metric] = {"mean": statistics.mean(values), "std": statistics.stdev(values)}
    return result


def _shard_selection(run, learned):
    """Rebuild the sibling's pre-concatenation Pandas type inference.

    A CSV with only numeric labels yields integers, a CSV with 'final'
    yields strings. The same epoch can then be two separate group keys.
    Check every retained metric against the canonical full-episode file.
    """
    import pandas as pd

    fragments = defaultdict(dict)
    inputs = {}
    for path in sorted((run / "eval").glob("learned_eval*_shard_*/metrics.csv")):
        frame = pd.read_csv(path, usecols=[
            "method", "train_seed", "checkpoint_label", "sumo_seed", *MEASURES])
        inputs[str(path.relative_to(run))] = _digest(path)
        for row in frame.to_dict("records"):
            label = row["checkpoint_label"]
            key = row["method"], int(row["train_seed"]), str(label), type(label).__name__
            fragments[key][int(row["sumo_seed"])] = {k: row[k] for k in MEASURES}
    groups, split = defaultdict(list), []
    seen = set()
    for key, rows in sorted(fragments.items()):
        method, seed, label, dtype = key
        for sumo, row in rows.items():
            identity = method, seed, label, sumo
            _check(identity not in seen and all(
                math.isclose(row[k], learned[key[:3]][sumo][k], abs_tol=1e-10, rel_tol=1e-12)
                for k in MEASURES), f"shard mismatch at {identity}")
            seen.add(identity)
        info = dict(method=method, training_seed=seed, checkpoint=label,
                    inferred_type=dtype, sumo_seeds=sorted(rows))
        if len(rows) < len(learned[key[:3]]):
            split.append(info)
        values = {k: statistics.mean(row[k] for row in rows.values()) for k in MEASURES}
        groups[method, seed].append((info, values))
    _check(len(seen) == sum(map(len, learned.values())), "incomplete shard reconstruction")
    selected = defaultdict(list)
    partial_winners = []
    for (method, seed), choices in groups.items():
        info, values = max(choices, key=lambda pair: pair[1]["return"])
        selected[method].append(values)
        if info in split:
            partial_winners.append(info)
    return selected, dict(shard_sha256=inputs, typed_groups=len(fragments),
                          normalized_groups=len(learned), fragments=split,
                          selected_fragments=partial_winners)


def _tdag059(root):
    """Independent reaggregation of the canonical revision rows, including all sensitivities."""
    dataset = _hold_v3(root / "data/datasets_hold_v3/merged_all_hold_v3.h5")
    _check(dataset["sha256"] in (root / "paper/revision_evidence_map.md").read_text(),
           "hold-only dataset differs from the revision evidence map")
    run = root / "experiment_output/revision_hold_v3_20260718"
    source = run / "analysis/full_episode_eval_data.csv"
    meta = json.loads((run / "manifest/manifest_meta.json").read_bytes())
    jobs = json.loads((run / "manifest/train_jobs.json").read_bytes())
    inventory = {}
    for job in jobs:
        script = job["cmd"].split("&& ")[-1].split()[1]
        method = inventory.setdefault(job["method"], {
            "script": script, "sha256": _digest(root / script), "seeds": []})
        method["seeds"].append(job["seed"])
    seeds = set(meta["common_sumo_seeds"])
    learned, deterministic = defaultdict(dict), defaultdict(dict)
    native_counts, arrived_counts = [], []
    equal_person_leg_counts = 0
    arrivals_by_rule = defaultdict(list)
    with source.open(newline="") as file:
        for count, row in enumerate(csv.DictReader(file), 1):
            _check(row["terminated_by"] == "env_done" and float(row["sim_time"]) == 18000
                   and not row["error"], "incomplete archived evaluation")
            m = row["method"]
            seed = int(row["sumo_seed"])
            people = int(row["completed_passenger_persons"])
            native_counts.append(int(row["completed_passenger_legs"]))
            arrived_counts.append(int(row["legacy_completed_passengers"]))
            equal_person_leg_counts += people == native_counts[-1]
            _check(people + int(row["pending_passengers"]) == 15079, "registration count drift")
            numbers = {k: float(row[k]) for k in MEASURES}
            _check(math.isclose(numbers["passenger_total_mean_s"],
                                numbers["passenger_wait_mean_s"] +
                                numbers["passenger_in_vehicle_mean_s"]), "legacy accounting drift")
            if row["kind"] == "baseline":
                table = deterministic[m, seed]
                index = int(row["policy_seed"])
                if index == 42:
                    arrivals_by_rule[m].append(arrived_counts[-1])
            else:
                table = learned[m, int(float(row["train_seed"])), row["checkpoint_label"]]
                index = seed
            _check(index not in table, "duplicate archive row")
            table[index] = numbers
    _check(count == meta["baseline_eval_tasks"] + meta["learned_eval_tasks_expected"],
           "archive coverage changed")
    rules, by_seed = defaultdict(list), defaultdict(dict)
    for (m, seed), repeats in deterministic.items():
        _check(set(repeats) == set(meta["train_seeds"])
               and all(r == repeats[42] for r in repeats.values()),
               f"replicates differ in {m} seed {seed}")
        rules[m].append(repeats[42])
    for (m, seed, label), rows in sorted(learned.items()):
        _check(seeds == set(rows), f"incomplete checkpoint {m} {seed} {label}")
        by_seed[m, seed][label] = {k: statistics.mean(r[k] for r in rows.values()) for k in MEASURES}
    best, final = defaultdict(list), defaultdict(list)
    for (m, seed), checkpoints in by_seed.items():
        best[m].append(max(checkpoints.values(), key=lambda r: r["return"]))
        final[m].append(checkpoints["final"])
    literal, label_audit = _shard_selection(run, learned)
    aggregates = {"ten_seed_selected": {m: _summary(rows) for m, rows in best.items()}}
    for kind, data in (("main_methods_best", literal), ("main_methods_final", final),
                       ("transportation_baselines", rules)):
        aggregates[kind] = {m: _summary(rows) for m, rows in data.items()}
        with (run / "analysis" / ("table_" + kind + ".csv")).open(newline="") as f:
            reference = {r["method"]: r for r in csv.DictReader(f)}
        _check(set(data) == set(reference), f"{kind} inventory drift")
        for method, summary in aggregates[kind].items():
            for k in MEASURES:
                for statistic in ("mean", "std"):
                    _check(math.isclose(float(reference[method][k + "_" + statistic]),
                                        summary[k][statistic], rel_tol=1e-10, abs_tol=1e-8),
                           f"{method} {kind} {k} {statistic} differs from reference")
    for method, returns in PUBLISHED_RETURNS.items():
        _check([round(aggregates["main_methods_" + stage][method]["return"]["mean"])
                for stage in ("best", "final")] == returns, f"publication mismatch for {method}")
    sources = {name: _digest(root / name) for name in (
        "env/envs/sumo_gym_env.py", "env/sumo_env/rl_bridge.py", "eval_revision_metrics.py",
        "agents/model.py", "agents/bus_spec.py", "scripts/analyze_revision_results.py",
        "scripts/train_wsrl_pipeline.py", "train_offline_only.py", "train_wsrl.py")}
    coverage = dict(
        registered=15079, native_legs_range=[min(native_counts), max(native_counts)],
        traci_arrived_persons_range=[min(arrived_counts), max(arrived_counts)],
        equal_native_person_and_leg_counts=equal_person_leg_counts,
        mean_arrived_by_rule={m: statistics.mean(rows) for m, rows in arrivals_by_rule.items()},
    )
    return {
        "published": {"source": PAPER_059, "selected_final_returns": PUBLISHED_RETURNS,
                      "WSRL_selected_completed_leg_s": 1266, "schedule_completed_leg_s": 1167},
        "reproduction": {"source": str(source.relative_to(root)), "sha256": _digest(source),
                         "rows": count, "training_jobs": len(jobs), "seeds": sorted(seeds),
                         "checkpoints": len(learned), "replicate_sets": len(deterministic),
                         "checkpoint_label_audit": label_audit,
                         "record_coverage": coverage,
                         "validated_against_frozen_tables": True, **aggregates},
        "datasets_hold_v3": dataset, "source_hashes": sources, "inventory": inventory,
        "policy_input": [
            "line", "bus", "within-line stop ordinal", "hour index", "direction",
            "forward headway", "backward headway", "waiting", "line headway",
            "base dwell", "sim time", "dynamic forward target minus headway if present else 0",
            "co-line forward headway", "co-line backward headway", "segment mean speed",
            "previous raw action for same bus else 0"],
    }


def audit():
    """Bind the paper inputs to the actual external assets and frozen archives."""
    before = verify_siblings(strict=False)
    refs = json.loads(reference_path().read_bytes())["repos"]
    parent = Path(refs["H2Oplus"]["path"])
    offline = Path(refs["offline-sumo"]["path"])
    # This is the directory selected by offline-sumo/eval_revision_metrics.py.
    implementation = (offline / "eval_revision_metrics.py").read_text()
    _check('"_standalone_f543609"' in implementation, "unexpected offline scenario path")
    historical_network = offline.parent / "sumo-rl/_standalone_f543609/SUMO_ruiguang"
    network = Path(refs["SUMO_ruiguang_parent"]["path"]) / "SUMO_ruiguang"
    base = _base_assets(network)
    sibling = _base_assets(historical_network)
    edge = "online_control/intersection_delay/a_sorted_busline_edge.xml"
    _check(sibling[edge] == _digest(offline / "env/network_data" / Path(edge).name),
           "offline-sumo edge map drift")
    history, archive = _archive(parent)
    _check(base == history == sibling, "inherited input discrepancy")
    _check(network == parent.parent / "SUMO_ruiguang", "unexpected Route A network")
    # Check the on-disk XML of the archived realizations if present. Most
    # worktrees only contain Git-tracked manifests, so inspect the main cache.
    cache = {}
    for name, hashes in archive["derived_passenger_sha256"].items():
        for folder in ("development_scenarios_v19/completion_safety_v1",
                       "development_scenarios_v20/full_control_v1",
                       "formal_confirmation_scenarios_v20/v1"):
            path = parent / "bus_h2o" / folder / name
            if path.is_dir():
                for file, sha in hashes.items():
                    if (path / file).is_file():
                        actual = _digest(path / file)
                        cache[str((path / file).relative_to(parent))] = actual
                        _check(sha == actual, f"archived scenario differs for {name}/{file}")
    inventory = {
        "paths": {"SUMO_ruiguang": str(network), "tdag059": str(historical_network),
                  "offline_sumo": str(offline), "tdag005": refs[CATEGORICAL]["path"]},
        "base_sha256": {
            "SUMO_ruiguang": base, "tdag059": sibling, "frozen_master_evidence": history,
            "route_a_resolved_sources": _base_assets(parent.parent / "SUMO_ruiguang"),
        },
        "count_identical_inputs": len(base), "archived_derived_cache_sha256": cache,
        "H2Oplus": archive, "tdag059": _tdag059(offline),
        "tdag005": _tdag005(Path(refs[CATEGORICAL]["path"])),
        "pre_phase3_reference_sha256": _digest(reference_path()),
        "before": before,
    }
    inventory["route_a_paired_scenarios"] = _scenarios(network)
    inventory["after"] = verify_siblings(strict=False)
    _check(inventory["before"] == inventory["after"], "sibling drift during lineage audit")
    return inventory


def contracts():
    """Keep reviewable code locations alongside implementation semantics."""
    return {
        "tdag059": {
            "action": "clip(30*raw+30,0,60) seconds after predicted exchange, speed factor 1",
            "dwell": "4+max(1.5*alight,2.5*board)",
            "reward": ("d_i=abs(H_i-T_i), w=d_f/(d_f+d_b+1e-6), R=T_f/max(T_b,1e-6), "
                       "P_i=20*tanh((d_i-0.5*T_i)/30) if present and T_i>0 else 0. "
                       "-w*d_f-(1-w)*d_b-abs(H_f-R*H_b)/(1+R)-max(0,P_f+P_b). "
                       "One neighbor gives -d_i-max(0,P_i), neither gives -50."),
            "return": "sum of next different-station rewards matched to pending same-bus decisions",
            "metric": ("Mean of recorded wait + max(0,alight-board) per valid travel_data_l "
                       "leg, including completed transfer legs, excluding unresolved legs."),
            "adaptive_rule": {
                "notation": "e_i=T_i-H_i, clip to [0,60] seconds",
                "printed": "clip(0.75*e_f-0.35*e_b)",
                "implemented": "clip(0.75*max(0,e_f)-0.35*max(0,e_b))",
            },
            "sources": ["env/envs/sumo_gym_env.py:190-252",
                        "env/sumo_env/rl_bridge.py:81,254-309,522-567,600-634,746-906",
                        "_standalone_f543609/SUMO_ruiguang/online_control/sim_obj/passenger.py:43-87",
                        "eval_revision_metrics.py:36-44,70-80,146-205,298-429", "agents/bus_spec.py",
                        "scripts/analyze_revision_results.py:183-192,463-489"],
        },
        "tdag005": {
            "observations": ("bus, last station, floor(t/3600), direction, Hf, Hb, "
                             "1.5*queue_next + segment_length/speed_limit, 21 directional speeds"),
            "action": "0..60 s extra dwell after 4+max(alight,2*board), next state on same bus",
            "reward": ("d_i=abs(H_i-360), w=d_f/(d_f+d_b+1e-6), "
                       "-w*d_f-(1-w)*d_b-0.5*abs(H_f-H_b)-20*I(max(d_f,d_b)>180). "
                       "One neighbor uses -d_i before the same outlier test. "
                       "Cases with neither neighbor are skipped."),
            "sources": ["env/bus.py:105-136,220-292", "env/sim.py:30-66,86-104,156-238",
                        "sac_v2_bus.py:229-254,540-581"],
        },
        "H2Oplus": {
            "reward": "negative integral of 2*waiting + onboard between consecutive network tokens",
            "sensor_incompatibility": ("Archive uses the realized OD rate per hour, "
                                       "24,000 s horizon normalization, and the 16-slot v7 contract. "
                                       "Route A requires a frozen causal prior and physical headways."),
            "sources": ["e5f1f4fb:bus_h2o/sumo_env/rl_bridge.py:483,1193-1230",
                        "SUMO_ruiguang/online_control/sim_obj/stop.py:43-59",
                        "bus_h2o/mdp_contract_v7.py:34-126",
                        "SimpleSAC/evaluate_transit_v19_completion_safety_reserve.py:55-132",
                        "SimpleSAC/evaluate_transit_v20_formal_confirmation.py"],
        },
        "Route_A": {
            "welfare": "sum_i(2*W_i + V_i)/N_registered within fixed entry cohort, including unfinished",
            "service": "observed serial exchange, four-second minimum, protect final exchange to t+3",
            "timing": "one command at service readiness, cap charged on whole-second ticks if enabled",
            "features": ("Headway inputs include the observed gaps, targets and presence flags. "
                         "A2 adds causal rate and load. "
                         "MPC shares line, trip, stop, clock, launch, headway, h_H, overlay, "
                         "budget, handover slack and downstream prior. L0 imputes corridor inputs. "
                         "L uses load, speed, queues, recent eligible arrivals and competing service ETAs."),
            "sources": ["bus_h2o/route_a/baseline_contract.py", "bus_h2o/route_a/service_v2.py",
                        "bus_h2o/route_a/continuation.py", "bus_h2o/route_a_control_screen/features.py",
                        "bus_h2o/phase3_changsha_bridge/live_mpc.py"],
        },
    }


def markdown(report):
    archive = report["H2Oplus"]
    sibling = report["tdag059"]
    replay = sibling["reproduction"]
    mixed = replay["checkpoint_label_audit"]
    coverage = replay["record_coverage"]
    corridor = report["tdag005"]["implementation"]
    dataset = sibling["datasets_hold_v3"]
    lines = [
        "## Panel 1. What the four projects share",
        "",
        "The two Zhang et al. studies share authors and a holding-control question. "
        "Only the [offline study](%s) uses the Changsha SUMO inputs. The "
        "[categorical SAC study](%s) uses a separate Python corridor." % (PAPER_059, PAPER_005),
        "",
        "| Evidence | Original setting | What was verified here | Boundary for Route A |",
        "|---|---|---|---|",
        f"| [tdag059, Tables 2–6]({PAPER_059}) | 12 directional services, 389 trips, ten "
        "18,000 s SUMO episodes per checkpoint. WSRL selected return −710,544 ± 17,162. "
        "WSRL completed-leg time 1,266 ± 18 s, schedule 1,167 ± 11 s. | "
        f"Reaggregated {replay['rows']:,} frozen episodes and checked every selected, final and "
        "rule mean and SD for six metrics. Checkpoint labels split across some shards. | "
        "The 24,000 s bridge uses common controls, demand perturbations and strict sensors. "
        "Its starting score borrows the completed-leg definition. |",
        f"| [tdag005, abstract and §§4–5]({PAPER_005}) | Shared categorical SAC on a bidirectional "
        "line. Approximate shaped returns −430k versus −530k. | "
        f"Four workbooks, {corridor['raw_fields']} raw implementation fields. The single archived "
        "reward value lacks a run identity and the model directory has no policy weights. "
        "No numerical reproduction of that paper is claimed. | No Changsha OD, map, action stream "
        "or comparable passenger-time endpoint. |",
        f"| Frozen H2Oplus `{archive['frozen_master'][:8]}` | Historical v19/v20 on the same map, "
        "different traffic and passenger seeds. | Verified five parent checkpoint digests and "
        "recomputed the historical reserve scores from Git-verified episode records. | "
        "Replacing the realized-demand sensor or replaying holds on changed stop times would "
        "change the policy experiment. |",
        f"| Route A `{archive['route_a'][:8]}` | Strict event timing, causal arrival prior, "
        "full entry cohort. | Rebuilt private nominal XML for both blocks, all three demands "
        "and both horizons. | Only the matched controller comparisons enter Panel 2. "
        "No Changsha RL fitting. |",
        "",
        "### Input lineage and SHA-256",
        "",
        "The offline working copy's `eval_revision_metrics.py` selects "
        "`sumo-rl/_standalone_f543609/SUMO_ruiguang`. It also reads "
        "`offline-sumo/env/network_data/a_sorted_busline_edge.xml`, verified against the "
        "matching map below. Route A resolves the separate `sumo-rl/SUMO_ruiguang` tree. "
        "The Git snapshots reference external data. For frozen master the evidence is the "
        "archived runtime input, demand-source and source-code hash dictionaries. "
        "The v19 and v20 development records cover 14 files. The v20 formal records also "
        "cover the edge map. The two Git branches have identical archive blobs.",
        "",
        "| Shared source path under SUMO_ruiguang | SHA-256 in both trees and historical records |",
        "|---|---|",
    ]
    base = report["base_sha256"]["SUMO_ruiguang"]
    for name, sha in sorted(base.items()):
        lines.append(f"| `{name}` | `{sha}` |")
    lines.extend([
        "",
        "These are the source bytes. The v20 passenger realizations use their own jittered "
        "files. The JSON records all historical realization digests and "
        f"{len(report['archived_derived_cache_sha256'])} direct checks against cached XML. "
        "Route A also rewrites the timetable, bus, line and passenger objects in temporary "
        "directories. Finite service preserves the original launches even though the XML "
        "serialization changes. Continued service adds 144 launches and background riders. "
        "The next table gives the nominal bridge inputs at the published schedule. "
        "Shock and dispatch variants are separate from this inventory.",
        "",
        "| Block | Demand | Trips | Core + background | Direct XML SHA-256 | Transfer XML SHA-256 |",
        "|---|---:|---:|---:|---|---|",
    ])
    timetable = {}
    for row in report["route_a_paired_scenarios"]:
        digest = row["sha256"]
        timetable[row["trip_count"]] = digest["2_bus_timetable.rou.xml"]
        lines.append(f"| {row['block']} | {row['demand']:.2f} | {row['trip_count']} | "
                     f"{row['core_count']} + {row['background_count']} | "
                     f"`{digest['passengers_direct.rou.xml']}` | `{digest['passengers_transfer.rou.xml']}` |")
    lines += ["", *[f"- The {n}-trip timetable has SHA-256 `{sha}`." for n, sha in timetable.items()]]
    lines.extend([
        "",
        "The separate corridor repository contains no SUMO configuration, network or route XML. "
        "Its first worksheet in each workbook gives the following counts excluding the header.",
        "",
        "| Python corridor input | Rows | SHA-256 |",
        "|---|---:|---|",
    ])
    for name, book in corridor["workbooks"].items():
        lines.append(f"| `env/data/{name}` | {book['rows']} | `{book['sha256']}` |")
    lines.extend([
        "",
        "### Frozen episode reconstruction",
        "",
        f"Source `offline-sumo/{replay['source']}`, SHA-256 `{replay['sha256']}`. "
        "All 2,970 learned episodes reached 18,000 s. Each of the five rules had ten SUMO "
        "seeds with five identical policy-seed checks apiece. The independent rule sample "
        "size is ten. The reconstruction reads the working copy's v3 manifests and shards "
        "directly. It runs no sibling code or checkpoint. The JSON records the source hashes, "
        "including files outside the sibling's committed HEAD.",
        "",
        f"**Checkpoint grouping affects selected results.** "
        "`scripts/analyze_revision_results.py` reads shards separately, then groups by "
        "`checkpoint_label`. Purely numeric files infer integers. Files containing "
        "`final` infer strings. One epoch can consequently have two group means. "
        f"The observed {mixed['typed_groups']} groups collapse to {mixed['normalized_groups']} "
        f"complete ten-seed groups after matching on the text label. "
        f"{len(mixed['selected_fragments'])} training runs selected partial seed sets. "
        "For WSRL seed 42 and online SAC seed 456, the selected epoch 300 fragment included "
        "only SUMO seed 2031. All retained shard metrics reconcile with the full-episode "
        "file. This difference arises during aggregation.",
        "",
        f"Published values come from [Tables 3 and 4]({PAPER_059}). Literal columns preserve the "
        "shard-derived types. The ten-seed sensitivity joins the two fragments before "
        "maximizing the training seed's mean return. Both use the same episodes. Final "
        "checkpoints and rule results have no such split. Bracketed dispersion is the "
        "sample SD across training seeds. Times are seconds per completed leg.",
        "",
        "| Method | Seeds | Published selected / final | Literal selected [SD] | "
        "Ten-seed selected [SD] | Literal final | Selected W+V, literal / ten-seed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for method, row in sorted(replay["main_methods_best"].items()):
        final = replay["main_methods_final"][method]
        corrected = replay["ten_seed_selected"][method]
        published = " / ".join(f"{v:,}" for v in PUBLISHED_RETURNS.get(method, [])) or "Sensitivity"
        lines.append(f"| {method} | {row['n']} | {published} | "
                     f"{row['return']['mean']:,.1f} [{row['return']['std']:,.1f}] | "
                     f"{corrected['return']['mean']:,.1f} [{corrected['return']['std']:,.1f}] | "
                     f"{final['return']['mean']:,.1f} | {row['passenger_total_mean_s']['mean']:.2f} / "
                     f"{corrected['passenger_total_mean_s']['mean']:.2f} |")
    lines.extend([
        "",
        "The implementation uses BC imitation, CQL with twin critics and RE-SAC with ten "
        "critics, a mean minus two standard deviations penalty and a 0.005 cloning term "
        "(100,000 offline steps). Online SAC starts from scratch. WSRL uses a seed-matched "
        "100,000-step advantage-weighted regression warm start. RLPD draws 50% offline "
        "samples in its primary replay batches. Their online budgets are 30,000 SUMO "
        "decisions. E10 denotes ten critics, UTD4 four updates per new decision. The "
        "0.25 and 0.75 RLPD rows vary the offline fraction. The JSON gives each script "
        "and seed from `manifest/train_jobs.json`.",
        "",
        "| Rule | Return | W | V | W+V | Recorded legs | TraCI arrivals |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for method, row in sorted(replay["transportation_baselines"].items()):
        values = " | ".join(f"{row[k]['mean']:,.2f}" for k in MEASURES[:-1])
        lines.append(f"| {method} | {values} | {coverage['mean_arrived_by_rule'][method]:,.2f} |")
    lines.extend([
        "",
        "### Observation, action and outcome contracts",
        "",
        f"**tdag059.** The offline HDF5 SHA-256 is `{dataset['sha256']}`, matching "
        f"`paper/revision_evidence_map.md`. It has {dataset['observations'][0]:,} "
        f"transitions and {dataset['observations_after_18000']:,} observations later than "
        f"18,000 s (maximum {dataset['observation_time_max']:,.0f} s). No terminal or timeout "
        "flag is set. The evaluation horizon therefore does not describe all training rows.",
        "",
        "Input order in `env/envs/sumo_gym_env.py` and `eval_revision_metrics.py` is "
        + ", ".join(sibling["policy_input"]) + ". The five category cardinalities "
        "are 12, 389, 47, 7 and 2. The 16 raw values become 39 embedding coordinates plus "
        "11 numeric values in `agents/model.py`. The 533-trip configuration exceeds the "
        "bus vocabulary. Unknown-ID substitution would conflate buses.",
        "",
        "Legacy action timing uses the first eligible stop tick at or after predicted exchange "
        "`4 + max(1.5 alighters, 2.5 boarders)`. The bridge skips isolated buses, "
        "uses the follower's last recorded forward gap or target, and sets the duration "
        "to base plus `clip(30a+30,0,60)` seconds with speed factor 1. Same-bus transitions "
        "close at the next distinct station. Return sums those next-event rewards and "
        "omits unmatched final actions. Let H and T denote the observed and target headways.",
        "",
        "`" + report["contracts"]["tdag059"]["reward"] + "`",
        "",
        "A leg requires six native fields, numeric board, alight, wait and travel values, "
        "and nonnegative wait and travel times. The total averages recorded wait plus "
        "`max(0,alight−board)` over such records. A completed transfer leg can count even "
        "if the journey is unfinished. A TraCI fallback exists if the native list is empty.",
        "",
        "**The archived record set is unusually small.** Across "
        f"{coverage['equal_native_person_and_leg_counts']:,} rows the number of distinct people "
        "with a recorded leg equals the leg count exactly. The native count ranges from "
        f"{coverage['native_legs_range'][0]} to {coverage['native_legs_range'][1]} against "
        f"{coverage['traci_arrived_persons_range'][0]:,} to {coverage['traci_arrived_persons_range'][1]:,} "
        "TraCI person arrivals and 15,079 registered people. The sibling bridge removes arrived "
        "people before its ten-second passenger update and stores their elapsed time separately. "
        "It never calls `passenger_end` to append final legs. The active-passenger updater "
        "records a leg on an observed return to a stop. Aggregate counts alone cannot identify "
        "every recorded journey. Strict Route A's legacy path appends final on-bus arrivals "
        "directly (`bus_h2o/sumo_env/rl_bridge.py`, lines 1246–1266). Native Step 0 in "
        "Panel 2 instead copies the ten-second active-rider sampling rule on the strict "
        "24,000 s trajectory. A second ledger counts all observed completed legs. "
        "Neither replays the published 18,000 s experiment.",
        "",
        f"The [printed adaptive formula]({PAPER_059}) clips `0.75 e_f − 0.35 e_b` "
        "to 0–60 s for `e=T−H`. The implementation rectifies each deficit first. "
        "For deficits 10 and −20 s the printed hold is 14.5 s and the implemented "
        "hold is 7.5 s. The schedule rule instead clips scheduled arrival minus "
        "actual arrival before dwell. The reference heuristic clips the forward "
        "deficit when a leader exists. The Daganzo-inspired variant scales it by 0.6.",
        "",
        f"**tdag005.** [Sections 4 and 5]({PAPER_005}) describe bus, station, time period, "
        "direction, two headways and segment velocity. The supplied shared SAC implementation embeds "
        "the first four categories. Its actual observation is "
        + report["contracts"]["tdag005"]["observations"] + ". "
        "Trips are spaced 360 s apart per direction with a 180 s offset. The last "
        "workbook launch is at 46,980 s. Demand updates every 20 s and speeds every "
        "300 s. Reverse-direction OD at X13–X15 is multiplied by 0.4. An eligible bus "
        "receives 0–60 s extra dwell after modeled service `4+max(alighters,2 boarders)`. "
        "Replay pairs different stations of the same bus. The episode ends when all "
        "trips have launched and no buses remain on route.",
        "",
        "`" + report["contracts"]["tdag005"]["reward"] + "`",
        "",
        "### Frozen H2Oplus compatibility",
        "",
        "The v7 HDF5 SHA-256 is `" + archive["dataset"]["sha256"] + "`. Its "
        f"{archive['dataset']['transitions']:,} chronological transitions encode "
        "245 raw and 229 canonical fields. Five global fields cover time, simultaneous "
        "decision count, within-batch index and network waiting and onboard counts. "
        "Each of 16 slots carries activity, line, station, two gaps and targets, "
        "stranded and onboard counts, eligible arrival rate, base dwell, presence "
        "flags, capacity and previous action. Capacity enters the normalized ratios. "
        "The JSON lists exact order and scales. Reward integrates negative `2W+V` "
        "between consecutive network decisions. Historical Y divides accrued "
        "generalized seconds by departed passengers. The table recomputes it from "
        "W and V in every reserve and parent episode, then averages episodes equally.",
        "",
        "| Historical archive | SUMO seeds | Reserve | Episodes | Y per departed passenger | Completion |",
        "|---|---|---|---:|---:|---:|",
    ])
    for group in ARCHIVES:
        for variant, row in sorted(archive["rollups"][group].items()):
            seeds = row["sumo_seeds"]
            lines.append(f"| {group} | {seeds[0]}–{seeds[-1]} | {variant} | {row['episodes']} | "
                         f"{row['Y_departed']:.4f} | {100*row['completion']:.4f}% |")
    lines.extend([
        "",
        "The frozen v19 reserve reuses v14 actors trained with 25,000 simulator events "
        "and a v17 20 s floor. v20 wraps v19. The quarter-load guard requires a "
        "leader, no active follower, positive estimated arrivals, at most 25% load and "
        "progress in [0.15,0.75) of 24,000 s. Frozen `rl_bridge.py` lines 483 and "
        "1193–1230 obtain the rate from the evaluation day's entire OD list. "
        "`sim_obj/stop.py` lines 43–59 bin even later entries by hour. "
        "Reusing that feature would expose future demand. Substituting the causal prior "
        "or changing the progress denominator alters a guard input. No archived row "
        "covers block 9101. The causal A2 arm uses physical headways and the frozen prior "
        "and must be identified separately from these actors.",
        "",
        "**Route A.** Each registered journey contributes all observed waiting at twice "
        "weight and all observed riding once, including unfinished riders. For service v2 "
        "the action follows observed serial exchange with due exits resolved, a four-second "
        "minimum dwell and protection through three seconds after the last exchange. "
        "The controls use physical headway feedback, except zero and the independent "
        "schedule rule. " + report["contracts"]["Route_A"]["features"] + " "
        "The JSON includes source paths for each contract. The bridge isolates accounting, "
        "door service and continuation within the common controls. It cannot estimate "
        "a change in learning performance between these studies.",
    ])
    return "\n".join(lines) + "\n"


def save(report):
    report["contracts"] = contracts()
    DIAGNOSTICS.mkdir(exist_ok=True)
    (DIAGNOSTICS / "lineage.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (DIAGNOSTICS / "lineage.md").write_text(markdown(report))


if __name__ == "__main__":
    save(audit())
