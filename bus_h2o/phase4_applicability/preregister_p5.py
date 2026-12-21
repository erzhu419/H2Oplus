"""Lock Phase 5 from source hashes, frozen metadata and published integer totals."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import chi2, nct, t

from . import protocol_p4 as registry
from .protocol_p4 import pilot

ROOT = Path(__file__).resolve().parents[1]
DEST = registry.DIAGNOSTICS / "phase5_preregistration_contract.json"
SUPERSEDES = "05d9b16406632ee81903504fa57fa891e9fe8e7a1b647fd0d01ff9bfb291f990"
PLANNING_REPORT = "phase3_comparators/diagnostics/phase3_d0_d1_d2_d5_report.json"
PLANNING_SHA256 = "e33c5c3f550d6d1543b511970bb7d53ec4d7412e8bb642f44a024af3b5e9549e"
MODULES = ("network_b", "network_b_pilot1c", "phase3_comparators", "phase4_applicability")
ENCODER = "e6aa492f855b0a4aad1daa42d54227ef7e71341c135f474a9148eb1f3ee35300"
TRAINING = "eb4ea176ff2a5fb938a4bd2f4196aacc3aacfdddabfbce2bd0c04d924534fba9"
FROZEN = {
    "network_b_pilot1c/diagnostics/artifacts/teacher.npz":
        "61cfce9bc5a6a96051f696c65c78bed0e0451d5924b5e0656843d39c74c1d18f",
    "network_b_pilot1c/diagnostics/artifacts/teacher_L0.npz":
        "31fb4304196ed5b21dc7d8dc01446eec8472fefe867c4b848b57e3405561988c",
    "network_b_pilot1c/diagnostics/artifacts/offline_42.npz":
        "f44b207221490c59b1dcba16ccc6393662202e26e9e6fae3c1cf4d8909978d3f",
    "phase3_comparators/diagnostics/artifacts/GBDT_MPC_student_L1_20.npz":
        "6f99d62abac1936a5280ced9cc9575276904919f666752f24d28b8ed0297e32f",
}
SYMBOLS = dict(M0="L0_MPC_p4", M1="L_MPC_p4", O4="one_move_MPC_p4",
               B0="BC_MPC_student_L0", B1="BC_MPC_student_L1")
SECONDARY = ["one_move_MPC_p8", "GBDT_MPC_student_L1", "L_MPC_s5fix"]
TESTS = [
    ("A_d(M)", "broad live MPC gain", 1.),
    ("A_d(B0-B1)", "broad live student gain", 1.),
    ("1+A_d(M1-B1)", "student loss below one second", .5),
    ("A_d(O4-B1)", "student improvement over one move p4", .5),
    ("S_d(M)", "stress live MPC gain", 3.),
    ("S_d(B0-B1-0.8*M)", "stress raw retention", .75),
    ("S_d(M0-B1-0.8*M)", "stress common-reference retention", .75),
]


def phase3_daily_sds():
    """Use only the Tier-W archived day-major, cell-minor welfare totals."""
    raw = (ROOT / PLANNING_REPORT).read_bytes()
    if sha256(raw).hexdigest() != PLANNING_SHA256:
        raise ValueError("Phase 3 planning report digest mismatch")
    report = json.loads(raw)
    protocol, ledger = report["protocol"], report["ledger"]
    if (protocol["cells"] != list(map(list, pilot.CELLS))
            or protocol["stressed"] != list(map(list, pilot.HIGHLIGHTS))
            or ledger["fields"][:3] != ["N_core", "N_background", "seconds_core"]):
        raise ValueError("Phase 3 planning ledger schema mismatch")
    rows = ledger["by_layout"]["coupled"]
    census = np.asarray(rows[SYMBOLS["M0"]])[:, 0]

    def core(symbol):
        arm = SYMBOLS[symbol]
        fits = [f"{arm}@{s}" for s in registry.SEEDS] if symbol in ("B0", "B1") else [arm]
        totals = np.asarray([rows[key] for key in fits])
        if np.any(totals[:, :, 0] != census) or np.any(census <= 0):
            raise ValueError("unpaired Phase 3 core census")
        # Identical denominators allow averaging the fitted numerators first.
        return (totals[:, :, 2].mean(axis=0) / census).reshape(16, 16)

    def day(cost, indices=range(16)):
        return cost[:, indices].mean(axis=1)

    stress = [pilot.CELLS.index(c) for c in pilot.HIGHLIGHTS]
    m0, m1, o4, b0, b1 = map(core, ("M0", "M1", "O4", "B0", "B1"))
    m = m0 - m1
    daily = np.array([day(m), day(b0 - b1), 1 + day(m1 - b1), day(o4 - b1),
                      day(m, stress), day(b0 - b1 - .8 * m, stress),
                      day(m0 - b1 - .8 * m, stress)])
    return daily.std(axis=1, ddof=1)


def planning_power(sds):
    """Bound the joint probability without assuming independent endpoints."""
    distances = np.array([distance for _, _, distance in TESTS])
    multipliers = dict(plugin=1., k_16=sqrt(15 / chi2.ppf(.05, 15)),
                       k_8=sqrt(7 / chi2.ppf(.05, 7)))
    bounds = {}
    for name, k in multipliers.items():
        power = nct.sf(t.ppf(.975, 99), 99, 10 * distances / (k * sds))
        bounds[name] = [100 * max(0., 1 - (1 - power).sum()), 100 * power.min()]
    return dict(
        phase3_ledger=dict(path=PLANNING_REPORT, sha256=PLANNING_SHA256, layout="coupled",
                           days=16, cells=16, stress_cells=2, fit_seeds=registry.SEEDS, ddof=1),
        sd_multipliers=multipliers, k_n="sqrt((n-1)/chi2.ppf(0.05,n-1))",
        joint_bounds_pct=bounds)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def sources():
    result = {}
    for module in MODULES:
        files = {p.relative_to(ROOT).as_posix(): file_sha(p)
                 for p in sorted((ROOT / module).rglob("*.py"))}
        if not files:
            raise ValueError("missing core module")
        result[module] = dict(files=files, sha256=digest(files))
    return result


def check_archives():
    # Metadata and file bytes only. No torch.load, encoder fixture or day replay.
    fit = json.loads(registry.TRAINING.read_bytes())
    if (fit.pop("training_sha256") != TRAINING or digest(fit) != TRAINING
            or fit["contract_sha256"] != ENCODER or digest(fit["encoder_contract"]) != ENCODER
            or fit["prices"]["matched"] != 4):
        raise ValueError("Pilot binding mismatch")
    for name, expected in FROZEN.items():
        if file_sha(ROOT / name) != expected:
            raise ValueError("archive changed " + name)
    for name, teacher in (("teacher", "L_MPC_matched"), ("teacher_L0", "L0_MPC_matched")):
        item = fit["archives"][name]
        if (item["teacher_arm"] != teacher or item["days"] != 48 or item["decisions"] != 21504
                or FROZEN["network_b_pilot1c/diagnostics/" + item["path"]] != item["sha256"]):
            raise ValueError("mismatched teacher labels")


def build(timestamp):
    if datetime.fromisoformat(timestamp).utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("UTC timestamp required")
    registry.validate_partitions_p4()
    days = registry.SEALED_CONFIRM
    donors = tuple(range(15901, 16001))
    seeds = tuple(range(45, 55))
    pilot.validate_partitions(*registry.PARTITIONS.values(), donors, seeds, registry.SEEDS)
    if days != tuple(range(15001, 15101)) or registry.PARTITIONS["SEALED_CONFIRM"] != days:
        raise ValueError("confirmation bank changed")
    allocation = dict(offline=pilot.OFFLINE, validation=pilot.VALIDATION, cells=pilot.CELLS)
    sds = phase3_daily_sds()
    spec = dict(
        schema_version="5.1.0", timestamp_utc=timestamp, status="SEALED_HOLD",
        supersedes_contract_sha256=SUPERSEDES, authorized=False,
        authorization=False, amendment="v4", source_review="Route_A_Batch004_TierW_Review.md section 5",
        code=sources(), code_hash_rule="SHA256 of sorted compact JSON mapping bus_h2o paths to Python file SHA256",
        generator_source_sha256=file_sha(ROOT / "route_a_control_screen/run_network_b_screen.py"),
        runtime=dict(python="3.8.20", torch="2.4.1", sumo="1.25.0", libsumo="1.25.0",
                     torch_threads=1, blas_threads=1, max_workers=8),
        frozen_files_sha256=FROZEN, pilot_encoder_sha256=ENCODER, pilot_training_sha256=TRAINING,
        allocation=allocation, allocation_sha256=digest(allocation),
        design=dict(days=days, cells=pilot.CELLS, stress=pilot.HIGHLIGHTS, day_cells_per_policy=1600,
                    independent_unit="traffic day", n=100, df=99, layout="coupled", parking=False,
                    independent_lanes=False, berth_capacity=1, flexible_share=.7, kappa=1., signals=False,
                    capacity=50, native_merge_priority=True, horizon_s=14400, warmup_s=1800,
                    core_duration_s=7200, tail_s=3600, drain_s=1800, recovery=False,
                    generator="Pilot _PilotConfig and stochastic_manifest with original draw order"),
        rng=dict(registry=registry.PARTITIONS, recipient_role="SEALED_CONFIRM",
                 partition_rule="Reuse only the pre-reserved SEALED_CONFIRM identity among 15 roles",
                 confirmation_donors=donors, donor_assignment="one to one in order, donor = recipient + 900",
                 fit_seeds=seeds, fit_rng="torch.manual_seed per paired mask, CPU deterministic algorithms",
                 dispatch="Random(day).randrange(H/2), B offset H/2, donor uses recipient phase",
                 eligibility="Random(f'{day}-{cohort}-{direction_index}').sample, historical cohort rounding",
                 approach="Random(f'branch-v1-{day}').gauss(0,1) once per sorted core launch, both links",
                 total_delay_s="clip(2*round(sigma*Z/2),-90,250 if H=600 else 150), ties to even",
                 sharing="Identical exogenous days for all cells, arms and seeds. No donor reuse as a recipient."),
        candidate=dict(
            pair=[SYMBOLS["B0"], SYMBOLS["B1"]], architecture="Pilot 1C ResidualQ(use_quad_prior=True)",
            encoder="Pilot1C-4+4-v1", loading_guard="verify_training() before any checkpoint load (P2-3E-01)",
            forecast="link_one", rival="L0 published periodic timetable only, L1 realized causal rival state",
            timing="Reset timetable, neutral launches, estimate at arrival 1. Decisions after mandatory service "
                   "see passenger events at t and vehicle events through t-1. No latent delay or true pressure.",
            actuator="Pilot menu at stops 2 to 5, zero otherwise, minimum core difference with reference tie",
            teachers=dict(B0=["L0_MPC_p4", "teacher_L0.npz"], B1=["L_MPC_p4", "teacher.npz"]),
            teacher_tapes_per_mask=48, teacher_decisions_per_mask=21504,
            normalization="Pilot trainer.normalization on offline_42.npz",
            seeds=seeds, updates=10000, batch_size=256, sampling="torch.randint with replacement",
            optimizer="AdamW", lr=.001, weight_decay=.0001, gradient_clipping=False,
            schedule="CosineAnnealingLR T_max=9999 eta_min=0.0001",
            objective="hard-label cross entropy of negative core advantages on valid menu commands",
            validation_days=pilot.VAL_SEEDS, checkpoints=[2000, 4000, 6000, 8000, 10000],
            selection="lowest mean Pilot validation Y_core per mask and seed, earliest tie",
            prospective_hash_lock="Before bank access append all 20 selected checkpoint SHA256s to a signed "
                                  "immutable manifest bound to this contract. No reselection or substitution.",
            prohibited_promotions=["ETA-only", "age-masked", "mask dropout", "corrected teacher", "price 8"],
            portfolio="Execute each fit separately. Average ten paired costs within day-cell, then cells then days. "
                      "Uniform once-per-deployment fit choice conditional on archives. No action vote."),
        estimands=dict(
            S="sum_i(2*W_i+V_i) in seconds, accrue until alighting or horizon, unfinished included",
            N="all entrants by immutable entry cohort, background = warmup + tail",
            Y_core="S_core/N_core", Y_bg="S_bg/N_bg", Y_all="(S_core+S_bg)/(N_core+N_bg)",
            R="completed/N separately for core and background", bus_hours="active bus seconds / 3600",
            primary="equal-cell Y_core", primary_companion="equal-cell Y_all",
            sensitivity="passenger_pooled_Y_all = sum_dc(mean_fit(S_core+S_bg))/sum_dc(N_core+N_bg)",
            pairing="Subtract paired day-cell costs before averaging. Use traffic-day clusters for uncertainty."),
        primary=dict(
            symbols=SYMBOLS, M="M0-M1", A_d="equal mean over all 16 recurring cells on day d",
            S_d="equal mean over the two fixed stress cells on day d", endpoint="Y_core",
            tests=[dict(order=i, D_jd=formula, claim=claim, planning_distance=distance,
                        phase3_day_sd=sds[i - 1])
                   for i, (formula, claim, distance) in enumerate(TESTS, 1)],
            null="E[D_jd] <= 0", alternative="E[D_jd] > 0", sidedness="one-sided", alpha=.025,
            critical="t(0.975,99)", lower_bound="mean_d(D_jd) - t(0.975,99)*sample_sd_d(D_jd)/10",
            reject="lower_bound > 0", fwer="fixed sequence, stop formal rejection at first failure, "
                   "publish later estimates as exploratory only. No minimum, ratio or seed-level tests."),
        power=dict(
            fixed_budget_days=100, model="conditional Gaussian noncentral t at planning distances",
            **planning_power(sds),
            interpretation="Phase 3 empirical SD planning bounds conditional on chosen alternatives. "
                           "The earlier 90% joint assurance under historical k_8 stress is withdrawn.",
            outcome_driven_extensions=False, threshold_changes=False, reordering=False, interim_efficacy=False),
        secondary=dict(
            mandatory=SECONDARY, inference="descriptive, outside the seven-test family",
            placebo=dict(arms=["M1", "B1"], all_fits=True, donor_role="confirmation_donors",
                         prescription="Same policy and fit, matched dispatch origin and cycle, donor rival "
                                      "snapshots strictly before t, preserve own observations and recipient tape",
                         contrasts=["shuffled-live", "restricted-shuffled"], strata=["Broad", "Stressed"]),
            negative_control="Show denominator signs and both linear retention margins by headway and pooled. "
                             "Only display ratios for positive MPC gain. No uniform claim from the portfolio."),
        safety=dict(
            references=["L0_MPC_p4", "L_MPC_p4", "one_move_MPC_p4", "one_move_MPC_p8", "own_skip6",
                        "GBDT_MPC_student_L1", "L_MPC_s5fix"],
            unit="100-day paired mean within each original cell and comparator, separate core and background",
            candidate="B1 portfolio and every individual B1 fit", max_harm_s=5., max_completion_loss_pp=.10,
            harm="candidate minus comparator Y", completion_loss_pp="100*(comparator R - candidate R)",
            veto="Any excess or hard physical violation vetoes deployment, including any individual fit. "
                 "Separate operational screen outside primary FWER and power.",
            strict_zero_core_loss_row="report candidate minus comparator Y_core <= 0 for each cell",
            individual_point_pass="all seven D means > 0 using the individual pair and all safety screens pass"),
        native=dict(inside_sealed_run=True, sumo="1.25.0", days=days[:10], cells=pilot.HIGHLIGHTS,
                    policies=["L0_MPC_p4", "L_MPC_p4", "one_move_MPC_p4", "BC_MPC_student_L1@45"],
                    episodes=80, requirement="recompute actions, reconcile integer visits, passengers and clocks, "
                    "no missed alightings, teleports, premature departures or occupancy violation"),
        failure=dict(
            exclusions="none", retries="infrastructure faults only, identical immutable inputs, log all attempts",
            policy_failure="retain as outcome, veto deployment, no formal pass with missing outcomes",
            defect="substantive post-access defect consumes bank for affected analysis, require a new plan",
            release="single disclosure after completeness, independent code and protocol sign-off and exact audits"),
        prerequisites=[
            "Separate Milestone 5 Tier-L and Tier-W clearance and explicit Phase 5 release before bank access",
            "Dedicated sealed runner and pre-experiment checks, freeze all input and candidate hashes first",
            "P2-05 private sidecar fixtures and unchanged workspace contents and timestamps before merged runs",
            "P2-02 keep 28/32 mismatched validation assignments unpaired, require one allocation digest for new pairs",
            "P2-03 integer reconciliation, aggregate absolute tolerance 1e-9, sibling trees read-only"],
        output_schema=dict(
            row_key=["day", "cell", "policy", "fit", "manifest_sha256", "checkpoint_sha256"],
            fields=["N_core", "N_bg", "W_core", "W_bg", "V_core", "V_bg", "completed_core", "completed_bg",
                    "Y_core", "Y_bg", "Y_all", "R_core", "R_bg", "denials_core", "denials_bg", "bus_hours",
                    "peak_active", "unserved_core", "unserved_bg", "service_failures"],
            summaries=["equal-cell core, background and all, passenger-pooled all, day-clustered uncertainty",
                       "seven daily statistics, bounds, fixed-sequence verdicts, secondary contrasts, native parity",
                       "portfolio and all ten fits, median, range, worst fit, point-pass count and all failures",
                       "raw and common-reference margins and ratios, each headway and pooled, worst cells, "
                       "zero-core-loss row and all safety vetoes, preserve development seed 44 failure separately"]))
    return json.loads(json.dumps(spec, allow_nan=False))


def encode(spec):
    return (json.dumps(spec, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def verify(path=DEST, archives=False):
    record = json.loads(path.read_bytes())
    if path.read_bytes() != encode(build(record["timestamp_utc"])):
        raise ValueError("contract schema, source hash or protocol mismatch")
    if archives:
        check_archives()
    return file_sha(path)


def write(supersede=False):
    check_archives()
    if supersede:
        if file_sha(DEST) != SUPERSEDES:
            raise ValueError("only the registered historical contract may be superseded")
        record = build(datetime.now(timezone.utc).isoformat(timespec="seconds"))
        pending = DEST.with_suffix(".json.pending")
        with pending.open("xb") as f:
            f.write(encode(record))
        verify(pending)
        pending.replace(DEST)
        return verify(DEST)
    # Preserve the original timestamp on a reproducible rerun.
    if DEST.exists():
        return verify(DEST)
    record = build(datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with DEST.open("xb") as f:
        f.write(encode(record))
    return verify(DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supersede", action="store_true",
                        help="Replace only the digest-pinned historical contract under SEALED_HOLD.")
    print(write(parser.parse_args().supersede))
