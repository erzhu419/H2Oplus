"""Independent scalar reconstruction from a complete set of integer episode records."""

from collections import defaultdict
from contextvars import ContextVar
from functools import lru_cache
from fractions import Fraction
from math import fsum, isfinite, sqrt
from statistics import mean, stdev

from scipy.stats import t

from . import attestation
from .contract_gate import B0, B1, CELLS, FITS, M0, M1, O4, REFS, SEEDS, STRESS, TREE
from .ledger import logical
from .provenance import MANIFEST_PIN, PIN, canonical, digest, is_sha256, require, strict

METRICS = ("Y_core", "Y_bg", "Y_all", "pooled_Y_all")
FIELDS = ("entrants", "W", "V", "completed", "waiting", "onboard", "denials")
REPORT_FIELDS = {"mode", "days", "units", "contract_sha256", "manifest_sha256", "records_sha256",
                 "operations", "welfare", "contrasts", "native"}
DEVELOPMENT_FIELDS = {"runner_sha256", "runtime_sha256"}
CONFIRMATION_FIELDS = {"primary", "companions", "safety", "scalar_checks", "deployment_veto",
                       "retention", "fits", "point_passes", "failures", "fit_summary"}
SCREENS = ("portfolio", *map(str, SEEDS))
RETENTION_GROUPS = ("Stressed", "H360", "H600")
# Independent of the renderer and the reducer's labels.
CORE_TESTS = ("A(M0−M1)", "A(B0−B1)", "1+A(M1−B1)", "A(O4−B1)", "S(M0−M1)",
              "S(B0−B1−0.8M)", "S(M0−B1−0.8M)")
# Markdown alone cannot prove a records digest. Keep the last independently
# verified JSON digest in this execution context, without retaining any rows.
_verified_report = ContextVar("phase5_verified_report", default=None)


def expected(days, mini):
    """Enumerate by role independently of the dispatcher's policy bundles."""
    result = set()
    require(len(days) == len(set(days)) == (2 if mini else 100)
            and all(type(d) is int for d in days), "day census")
    for d in days:
        for c in (STRESS if mini else CELLS):
            for arm in ((M0, M1, O4) if mini else REFS):
                result.add(("genuine", d, c, arm, None, "fast", None))
            for seed in ((45,) if mini else SEEDS):
                result.add(("genuine", d, c, B1, seed, "fast", None))
                if not mini:
                    result.add(("genuine", d, c, B0, seed, "fast", None))
            for fit in ((None, 45) if mini else (None, *SEEDS)):
                for role in ("donor", "shuffle"):
                    result.add((role, d, c, M1 if fit is None else B1, fit, "fast", d+900))
            if d in days[:10] and c in STRESS:
                for arm in (M0, M1, O4, B1):
                    result.add(("genuine", d, c, arm, 45 if arm == B1 else None, "native", None))
    require(len(result) == (48 if mini else 78480), "logical census")
    return result


class AuditMismatch(ValueError):
    """Retain only a registered logical key and canonical mismatch digests."""

    def __init__(self, reason, logical_key=None, expected_sha256=None, actual_sha256=None):
        super().__init__(reason)
        self.logical_key = logical_key
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256


def fault_metadata(exc):
    """Never copy arbitrary exception text, values or partial reports into a disclosure."""
    fields = {}
    if type(exc) is AuditMismatch:
        key = exc.logical_key
        if type(key) is tuple and len(key) == 7:
            role, day, cell, arm, fit, engine, donor = key
            if (type(day) is int and type(cell) is tuple and cell in CELLS
                    and (fit is None or type(fit) is int) and (arm, fit) in FITS
                    and engine in ("native", "fast") and role in ("genuine", "shuffle", "donor")
                    and (donor is None if role == "genuine" else type(donor) is int and donor == day+900)):
                fields["logical_key"] = key
        if is_sha256(exc.expected_sha256) and is_sha256(exc.actual_sha256):
            fields.update(expected_sha256=exc.expected_sha256, actual_sha256=exc.actual_sha256)
    return fields


def _compare(a, b):
    if type(a) is float:
        require(type(b) is float and isfinite(b) and abs(a-b) <= 1e-9, "aggregate drift")
    elif isinstance(a, dict):
        require(type(b) is dict and a.keys() == b.keys(), "field mismatch")
        for k in a:
            _compare(a[k], b[k])
    elif isinstance(a, list):
        require(type(b) is list and len(a) == len(b), "length mismatch")
        for x, y in zip(a, b):
            _compare(x, y)
    else:
        require(type(a) is type(b) and a == b, "exact value mismatch")


def compare(a, b):
    try:
        _compare(a, b)
    except (ValueError, TypeError, AttributeError) as exc:
        # Hash the compared section, never expose the differing scalar.
        raise AuditMismatch("analysis discrepancy", expected_sha256=digest(a),
                            actual_sha256=digest(b)) from exc


def _check_digests(obj):
    if isinstance(obj, dict):
        for name, value in obj.items():
            if name in ("source_sha256", "archives", "helpers", "trees", "runner", "training_code",
                        "binaries", "runner_sources"):
                require(isinstance(value, dict) and value and all(is_sha256(v) for v in value.values()),
                        "invalid inventory digest")
            elif name == "sha256" or name.endswith(("_sha256", "_digest")):
                require(is_sha256(value), "invalid audit digest")
            else:
                _check_digests(value)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_digests(item)


def natural(x):
    return type(x) is int and x >= 0


def reconcile(rows, days, mini, manifest):
    keys = expected(days, mini)
    if rows.keys() != keys:
        raise AuditMismatch("incomplete logical keys", min(keys - rows.keys(), default=None))
    _check_digests(manifest)
    weights = {(r["public"], r["seed"]): r["checkpoint"]["sha256"] for r in manifest["training"]}
    weights[TREE, None] = next(v for k, v in manifest["inputs"]["archives"].items()
                              if k.endswith("GBDT_MPC_student_L1_20.npz"))
    tapes, totals = {}, defaultdict(int)
    for key, r in rows.items():
        try:
            _check_row(key, r, rows, weights, tapes, totals)
        except AuditMismatch:
            raise
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise AuditMismatch("invalid evidence", key) from exc
    require(len(set(tapes.values())) == len(tapes) == (8 if mini else 3200), "traffic pairing")
    for key, n in totals.items():
        require(n == ({"core": 5120, "bg": 3840} if mini else
                      {"core": 32768, "bg": 24576})[key[-1]], "per-arm day census")


def _check_row(key, r, rows, weights, tapes, totals):
    role, d, c, a, fit, engine, donor = key
    for field in ("manifest_sha256", "passengers_sha256", "visits_sha256"):
        require(is_sha256(r[field]), "trace digest")
    checkpoint = weights.get((a, fit))
    if a in (B0, B1, TREE):
        require(is_sha256(checkpoint) and is_sha256(r["checkpoint_sha256"]), "checkpoint digest")
    if r["checkpoint_sha256"] != checkpoint:
        raise AuditMismatch("model mismatch", key, checkpoint, r["checkpoint_sha256"])
    if role == "genuine":
        require(r["history_sha256"] is None, "unexpected donor")
    else:
        require(is_sha256(r["history_sha256"]), "history digest")
        if role == "shuffle":
            h = rows["donor", d, c, a, fit, "fast", donor]["history_sha256"]
            if h != r["history_sha256"]:
                raise AuditMismatch("unmatched donor", key, h, r["history_sha256"])
    require(logical(r) == key, "logical key mismatch")
    ident = (donor if role == "donor" else d, c)
    tape = tapes.setdefault(ident, r["manifest_sha256"])
    if tape != r["manifest_sha256"]:
        raise AuditMismatch("unpaired tape", key, tape, r["manifest_sha256"])
    if engine == "native":
        fast = rows[role, d, c, a, fit, "fast", None]
        native = dict(r, key=fast["key"])
        if canonical(native) != canonical(fast):
            raise AuditMismatch("native discrepancy", key, digest(fast), digest(native))
    h, _, _, pressure = c
    trips = 4 * (12600 // h)
    require(all(natural(r[k]) for k in ("visits", "passengers", "opportunities",
                                       "bus_seconds", "peak_fleet"))
            and r["visits"] == trips * 10 and r["opportunities"] == trips * 4
            and r["passengers"] == round(trips*40*pressure)
            and 0 < r["peak_fleet"] <= trips and 0 < r["bus_seconds"] <= r["peak_fleet"]*14400
            and canonical(r["failures"]) == canonical(dict(warnings=0, premature_departures=0,
                                                            teleports=0, missed_alightings=0)),
            "invalid service or truncated log")
    for cohort, window in (("core", 7200), ("bg", 5400)):
        x = r[cohort]
        n = x["entrants"]
        require(set(x) == set(FIELDS) and all(natural(v) for v in x.values())
                and n == round(4*(window//h)*40*pressure)
                and n == x["completed"]+x["waiting"]+x["onboard"]
                and x["W"] + x["V"] <= 14400*n, "cohort balance")
        if engine == "fast":
            totals[role, d, a, fit, cohort] += n
    require(3*r["core"]["entrants"] == 4*r["bg"]["entrants"], "welfare weights")
    _check_episode_view(r)


def _check_episode_view(row):
    """Reconstruct the registered fields from validated integer evidence, without tolerances."""
    from .engines import contract_episode_view
    c, b = row["core"], row["bg"]
    nc, nb = c["entrants"], b["entrants"]
    sc, sb = 2*c["W"] + c["V"], 2*b["W"] + b["V"]
    expected = dict(N_core=nc, N_bg=nb, W_core=c["W"], W_bg=b["W"], V_core=c["V"], V_bg=b["V"],
                    completed_core=c["completed"], completed_bg=b["completed"],
                    Y_core=sc/nc, Y_bg=sb/nb, Y_all=(sc+sb)/(nc+nb),
                    R_core=c["completed"]/nc, R_bg=b["completed"]/nb,
                    denials_core=c["denials"], denials_bg=b["denials"],
                    bus_hours=row["bus_seconds"]/3600, peak_active=row["peak_fleet"],
                    unserved_core=nc-c["completed"], unserved_bg=nb-b["completed"],
                    service_failures=sum(row["failures"].values()))
    actual = contract_episode_view(row)
    require(type(actual) is dict and canonical(actual) == canonical(expected), "episode projection")


def _summary(v, detailed=False):
    v = list(map(float, v))
    n = len(v)
    avg, sd = float(mean(v)), stdev(v)
    half = float(t.isf(.025, n-1))*sd/sqrt(n)
    ans = dict(mean=avg, lower=avg-half, upper=avg+half)
    if detailed:
        vals = sorted(v)
        q = []
        for k in range(5):
            i, rem = divmod(k*(n-1), 4)
            q.append(float(vals[i] if not rem else (vals[i]*(4-rem)+vals[i+1]*rem)/4))
        ans.update(days=v, constant=min(v) == max(v), sd=float(sd), quantiles=q,
                   leave_one_out=[(fsum(v)-x)/(n-1) for x in v])
    return ans


def _scope(report, mini):
    from .engines import UNITS
    fields = DEVELOPMENT_FIELDS if mini else CONFIRMATION_FIELDS
    require(type(report) is dict and set(report) == REPORT_FIELDS | fields
            and report["mode"] == ("development" if mini else "confirmation"), "report mode or fields")
    days = report["days"]
    require(type(days) is list and all(type(d) is int for d in days)
            and len(days) == len(set(days)) == (2 if mini else 100)
            and report["units"] == UNITS, "report days or units")
    require(report["contract_sha256"] == PIN and report["manifest_sha256"] == MANIFEST_PIN,
            "report provenance")
    _check_digests(report)


def verify(rows, days, mini, m, report):
    """Bind the exact report only after all independent evidence checks succeed."""
    _verify(rows, days, mini, m, report)
    _verified_report.set(digest(report))


def _confirmation_census(report):
    """Check the enclosing maps before comparing their individual scientific results."""
    require(set(report["companions"]) == set(METRICS) - {"Y_core"}, "companion coverage")
    require(set(report["fits"]) == set(map(str, SEEDS))
            and type(report["fit_summary"]) is list and len(report["fit_summary"]) == 7,
            "fit coverage")
    require(set(report["retention"]) == set(SCREENS), "retention coverage")
    require(set(report["safety"]) == {*SCREENS, "overall_veto"}, "safety coverage")
    for key in SCREENS:
        require(set(report["retention"][key]) == set(RETENTION_GROUPS), "retention group coverage")
        require(set(report["safety"][key]) == {"rows", "strict_core", "veto", "worst_harm", "worst_loss"},
                "safety field coverage")


def _verify(rows, days, mini, m, report):
    """Reconstruct from scalar passenger sums without importing the reducer."""
    _scope(report, mini)
    require(report["days"] == list(days), "report day sequence")
    if mini:
        signed = attestation.verify(attestation.RECEIPT)
        require(all(report[k] == signed[k] for k in DEVELOPMENT_FIELDS), "development provenance")
    else:
        _confirmation_census(report)
    reconcile(rows, days, mini, m)
    require(report["records_sha256"] == digest([digest(rows[k]) for k in sorted(rows)]),
            "report records digest")
    cells = STRESS if mini else CELLS
    expected_native = dict(episodes=16, visits=17920, passengers=71680, opportunities=7168) if mini else dict(
        episodes=80, visits=89600, passengers=358400, opportunities=35840)
    compare(expected_native, report["native"])
    records = defaultdict(dict)
    for k, r in rows.items():
        role, d, c, arm, fit, engine, _ = k
        if engine == "fast" and role != "donor":
            name = arm + ("" if fit is None else "@" + str(fit))
            records[name + ("_shuffled" if role == "shuffle" else "")][d, c] = r
    require(set(records) == set(report["operations"]), "operational coverage")
    for name, block in records.items():
        seconds = sum(r["bus_seconds"] for r in block.values())
        ops = dict(bus_seconds=seconds, bus_hours=seconds/3600, service_failures=0,
                   peak_fleet=max(r["peak_fleet"] for r in block.values()))
        for cohort in ("core", "bg"):
            x = ops[cohort] = {k: sum(r[cohort][k] for r in block.values()) for k in FIELDS}
            x.update(R=x["completed"]/x["entrants"], unserved=x["entrants"]-x["completed"])
        compare(ops, report["operations"][name])

    @lru_cache(None)
    def daily(name, group, endpoint):
        if name not in records:
            fits = [daily(name.replace(B1, B1+"@"+str(i)).replace(B0, B0+"@"+str(i)), group, endpoint)
                    for i in SEEDS]
            return [sum(day)/10 for day in zip(*fits)]
        selected = groups[group]
        vector = []
        for day in days:
            pairs = []
            for cell in selected:
                r = records[name][day, cell]
                cohorts = [r[endpoint[2:]]] if endpoint in ("Y_core", "Y_bg") else [r["core"], r["bg"]]
                pairs.append((sum(2*x["W"]+x["V"] for x in cohorts), sum(x["entrants"] for x in cohorts)))
            if endpoint == "pooled_Y_all":
                vector.append(Fraction(sum(x for x, _ in pairs), sum(n for _, n in pairs)))
            else:
                vector.append(sum(Fraction(x, n) for x, n in pairs)/len(pairs))
        return vector

    groups = dict(Broad=cells, Stressed=STRESS, H360=STRESS[:1], H600=STRESS[1:])
    if not mini:
        groups["Other"] = tuple(c for c in CELLS if c not in STRESS)
    names = set(records) | (set() if mini else {B0, B1, B1+"_shuffled"})
    require(set(report["welfare"]) == names and set(report["contrasts"]) == set(groups), "coverage")
    for name in names:
        compare({e: _summary(daily(name, "Broad", e)) for e in METRICS}, report["welfare"][name])
    for g in groups:
        pairs = {}
        for suff in (("@45",) if mini else ("", *("@" + str(i) for i in SEEDS))):
            a, b = B0+suff, B1+suff
            pairs[b+"_shuffled minus live"] = b+"_shuffled", b
            if not mini:
                pairs[a+" minus shuffled"] = a, b+"_shuffled"
                pairs[a+" minus live"] = a, b
        pairs[M1+"_shuffled minus live"] = M1+"_shuffled", M1
        pairs[M0+" minus shuffled"] = M0, M1+"_shuffled"
        pairs[M0+" minus live"] = M0, M1
        for ref in ((M0, M1, O4) if mini else REFS):
            target = B1+"@45" if mini else B1
            pairs[ref+" minus "+target] = ref, target
        require(pairs.keys() == report["contrasts"][g].keys(), "contrast coverage")
        for name, (left, right) in pairs.items():
            compare({e: _summary([x-y for x, y in zip(daily(left, g, e), daily(right, g, e))])
                     for e in METRICS}, report["contrasts"][g][name])
    if mini:
        return

    def vectors(suffix, e):
        matrix = []
        for group in ("Broad", "Stressed"):
            matrix.append(list(zip(*(daily(name, group, e) for name in
                                     (M0, M1, O4, B0+suffix, B1+suffix)))))
        broad = [(a-b, x-y, 1+b-y, o-y) for a, b, o, x, y in matrix[0]]
        stress = [(a-b, (x-y)-4*(a-b)/5, (a-b)/5-(y-b)) for a, b, _, x, y in matrix[1]]
        return [list(v) for v in (*zip(*broad), *zip(*stress))]

    for e in METRICS:
        prior, adjusted = True, 0.
        target = report["primary"] if e == "Y_core" else report["companions"][e]
        require(len(target) == 7, "sequential census")
        for v, actual in zip(vectors("", e), target):
            row = _summary(v, True)
            if e == "Y_core":
                p = None if row["constant"] else float(t.cdf(-10*row["mean"]/row["sd"], 99))
                adjusted = None if adjusted is None or p is None else max(adjusted, p)
                row.update(formal=prior and row["lower"] > 0, exploratory=not prior,
                           p=p, adjusted_p=adjusted)
                prior = row["formal"]
            compare(row, actual)

    checks, veto, failures, points = 0, False, [], []
    for key in SCREENS:
        seeds = SEEDS if key == "portfolio" else [int(key)]
        block = report["safety"][key]
        by_key = {(x["reference"], tuple(x["cell"]), x["cohort"]): x for x in block["rows"]}
        require(len(by_key) == len(block["rows"]) == 224, "duplicate safety row")
        unsafe, zero = False, True
        for ref in REFS:
            for c in cells:
                for cohort in ("core", "bg"):
                    total = seconds = loss = 0
                    for d in days:
                        r = records[ref][d, c][cohort]
                        for seed in seeds:
                            x = records[B1+"@"+str(seed)][d, c][cohort]
                            total += x["entrants"]
                            seconds += 2*(x["W"]-r["W"]) + x["V"]-r["V"]
                            loss += r["completed"]-x["completed"]
                    harm, comp = seconds > 5*total, loss > total//1000
                    unsafe |= harm or comp
                    zero &= cohort != "core" or seconds <= 0
                    checks += 2
                    compare(dict(cell=list(c), reference=ref, cohort=cohort, N_tot=total, S_gap=seconds,
                                 comp_gap=loss, harm_s=seconds/total, comp_loss_pp=100*loss/total,
                                 harm_veto=harm, completion_veto=comp,
                                 zero_core_loss=seconds <= 0 if cohort == "core" else None),
                            by_key[ref, c, cohort])
        require(block["strict_core"] is zero and block["veto"] is unsafe, "safety verdict")
        for tag, field in (("worst_harm", "harm_s"), ("worst_loss", "comp_loss_pp")):
            compare(max(by_key.values(), key=lambda x: x[field]), block[tag])
        veto |= unsafe
        suf = "" if key == "portfolio" else "@"+key
        if suf:
            values = [float(mean(v)) for v in vectors(suf, "Y_core")]
            passed = not unsafe and min(values) > 0
            compare(dict(means=values, point_pass=passed), report["fits"][key])
            points.append(values)
            if not passed:
                failures.append(key)
        for g in RETENTION_GROUPS:
            a, b, x, y = [mean(daily(n, g, "Y_core")) for n in (M0, M1, B0+suf, B1+suf)]
            delta = a-b
            compare(dict(denominator=float(delta), sign=int(delta > 0)-int(delta < 0),
                         raw_margin=float(x-y-4*delta/5), common_margin=float(a-y-4*delta/5),
                         raw_ratio=float((x-y)/delta) if delta > 0 else None,
                         common_ratio=float((a-y)/delta) if delta > 0 else None), report["retention"][key][g])
    require(report["deployment_veto"] is report["safety"]["overall_veto"] is veto
            and checks == report["scalar_checks"] == 4928
            and report["failures"] == failures and report["point_passes"] == 10-len(failures),
            "portfolio verdict")
    for i, column in enumerate(zip(*points)):
        vals = sorted(column)
        compare(dict(minimum=vals[0], maximum=vals[-1], median=(vals[4]+vals[5])/2,
                     worst=[str(s) for s, v in zip(SEEDS, column) if v == vals[0]]),
                report["fit_summary"][i])


def _table(lines, header):
    """Read one mandatory Markdown table without relying on the renderer."""
    require(lines.count(header) == 1, "missing or duplicate table")
    start = lines.index(header) + 1
    width = header.count("|") - 1
    require(lines[start:start+1] == ["|---"*width+"|"], "missing table separator")
    rows = []
    for line in lines[start+1:]:
        if not line.startswith("|"):
            break
        fields = tuple(x.strip() for x in line.split("|")[1:-1])
        require(line.endswith("|") and len(fields) == width and all(fields), "malformed table row")
        rows.append(fields)
    return rows


def _number(value):
    return "undefined" if value is None else format(value, ".9g")


def _interval(row):
    return "{mean:.6f} [{lower:.6f}, {upper:.6f}]".format_map(row)


TEST_HEADER = "| Test | Mean and marginal 95% interval | p | Adjusted p | Status |"
FIT_HEADER = "| Fit | Seven means in order | Veto | Zero loss in every core comparison |"
VETO_HEADER = "| Vetoed fit | Cell | Reference | Cohort | Harm s | Loss pp |"


def _test_rows(report):
    for index, name in enumerate(CORE_TESTS):
        row = report["primary"][index]
        status = "exploratory" if row["exploratory"] else "passed" if row["formal"] else "failed"
        if row["constant"]:
            status += ", audit constant days"
        yield name, _interval(row), _number(row["p"]), _number(row["adjusted_p"]), status


def _safety_rows(report):
    expected_fits, vetoes = [], []
    for key in sorted(SCREENS):
        block = report["safety"][key]
        means = ([r["mean"] for r in report["primary"]] if key == "portfolio"
                 else report["fits"][key]["means"])
        expected_fits.append((key, ", ".join(map(_number, means)), "VETO" if block["veto"] else "CLEAR",
                              "yes" if block["strict_core"] else "no"))
        for r in block["rows"]:
            if r["harm_veto"] or r["completion_veto"]:
                vetoes.append((key, str(r["cell"]), r["reference"], r["cohort"],
                               _number(r["harm_s"]), _number(r["comp_loss_pp"])))
    return expected_fits, vetoes


def _confirmation_sections(report, lines):
    require(lines.count("## Ordered core tests") == 1, "missing ordered tests")
    tests = _table(lines, TEST_HEADER)
    require(tests == list(_test_rows(report)), "ordered test sequence or values")
    safety = report["safety"]
    require(set(safety) == {*SCREENS, "overall_veto"}, "safety coverage")
    veto = any(safety[k]["veto"] for k in SCREENS)
    decision = "VETO" if veto else "CLEAR"
    require(report["deployment_veto"] is safety["overall_veto"] is veto
            and [s for s in lines if s.startswith("Deployment status ")]
            == [f"Deployment status **{decision}**"], "deployment status")
    fits = _table(lines, FIT_HEADER)
    rows = _table(lines, VETO_HEADER)
    expected_fits, vetoes = _safety_rows(report)
    require(fits == expected_fits, "fit safety values")
    require(rows == vetoes
            and {row[0] for row in rows} == {k for k in SCREENS if safety[k]["veto"]},
            "missing or changed veto rows")


def _expected_table(header, rows):
    separator = "|---" * (header.count("|") - 1) + "|"
    body = ("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join((header, separator, *body))


def _confirmation_blocks(clean):
    fits, vetoes = _safety_rows(clean)
    companions = ((metric, name, _interval(clean["companions"][metric][i]))
                  for metric in sorted(METRICS[1:]) for i, name in enumerate(CORE_TESTS))
    summaries = ((name, _number(row["median"]),
                  _number(row["minimum"]) + " to " + _number(row["maximum"]), row["worst"])
                 for name, row in zip(CORE_TESTS, clean["fit_summary"]))
    fields = ("denominator", "sign", "raw_margin", "common_margin", "raw_ratio", "common_ratio")
    retention = ((fit, group, *(_number(clean["retention"][fit][group][key]) for key in fields))
                 for fit in sorted(SCREENS) for group in sorted(RETENTION_GROUPS))
    decision = "VETO" if clean["deployment_veto"] else "CLEAR"
    return [
        "## Ordered core tests",
        "The 1 s noninferiority allowance is about half the developmental broad MPC gain. "
        "A passing retention margin applies to the pooled stress stratum. "
        "Development fit 44 failed both Block 1 margins and remains separate.",
        _expected_table(TEST_HEADER, _test_rows(clean)),
        "The JSON includes all day vectors, quartiles and leave-one-day-out means.",
        _expected_table("| Companion | Test | Estimate |", companions),
        "## Individual fits and operational vetoes",
        f"Deployment status **{decision}**",
        f"Point passes {clean['point_passes']}/{len(SEEDS)}. Failed fits {clean['failures']}. "
        f"All {clean['scalar_checks']:,} safety checks enter the deployment decision. "
        "These checks screen observed means and do not certify population safety.",
        _expected_table(FIT_HEADER, fits),
        _expected_table("| Test | Median | Range | Worst fits |", summaries),
        _expected_table("| Fit | Stress | MPC gain | Sign | Raw margin | Common margin | Raw ratio | Common ratio |",
                        retention),
        "Full strict core rows and worst cells accompany the integer gaps in JSON.",
        _expected_table(VETO_HEADER, vetoes),
    ]


def _operation_rows(clean):
    for policy, totals in sorted(clean["operations"].items()):
        for cohort in ("core", "bg"):
            counts = totals[cohort]
            yield (policy, cohort, counts["entrants"], format(counts["R"], ".6f"),
                   counts["waiting"], counts["onboard"], counts["denials"],
                   format(totals["bus_hours"], ".6f"), totals["peak_fleet"], totals["service_failures"])


def _expected_markdown(clean):
    """Reconstruct the complete UTF-8 publication from verified JSON without renderer or reducer code."""
    mini = clean["mode"] == "development"
    census = ("SUMO 1.25.0 matched {episodes:,} independent fast episodes, {visits:,} visits, "
              "{passengers:,} passengers and {opportunities:,} opportunities at stops 2–5. "
              "No differing records, warnings, premature releases, missed alightings or teleports occurred. "
              "Sentinels cover two stress cells and only one live student, fit 45.").format_map(clean["native"])
    blocks = [
        "# Phase 5 permitted-day verification" if mini else "# Phase 5 paired confirmation",
        f"Scientific JSON SHA-256 `{digest(clean)}`",
        f"Contract SHA-256 `{clean['contract_sha256']}`",
        f"Checkpoint manifest SHA-256 `{clean['manifest_sha256']}`",
        f"Logical records SHA-256 `{clean['records_sha256']}`",
    ]
    if mini:
        # Development has an extra blank line between the census and the cost section.
        blocks.extend(["Development only. The two days and four arms support a parity check. "
                       "No formal claim or safety clearance follows.", census + "\n"])
    else:
        blocks.extend(["Inference conditions on the frozen training archives and ten paired fits. "
                       "One deployment draws a single fit uniformly. Day clusters supply uncertainty. "
                       "Marginal t intervals assume a valid day model and are approximate under non-normality.",
                       census])
        blocks.extend(_confirmation_blocks(clean))

    blocks.extend(["## Accrued cost by entry cohort",
                   "Values are generalized seconds per entrant through 14,400 s with marginal 95% day intervals. "
                   "Each cell has equal weight except in the final column."])
    for title, values in [("Levels", clean["welfare"]), *sorted(clean["contrasts"].items())]:
        rows = ((name, *(_interval(row[key]) for key in METRICS)) for name, row in sorted(values.items()))
        blocks.append("### " + title)
        blocks.append(_expected_table("| Policy or contrast | Core | Background | All | Pooled all |", rows))
    blocks.append("## Operating totals")
    blocks.append(_expected_table(
        "| Policy | Cohort | Entrants | Completion | Waiting | Onboard | Denials | Bus h | Peak | Failures |",
        _operation_rows(clean)))
    return ("\n\n".join(blocks) + "\n").encode("utf-8")


def check_markdown(report, content):
    """Check both the rendered bytes and the independently verified publication scope."""
    from .render import markdown
    mini = report.get("mode") == "development"
    _scope(report, mini)
    require(_verified_report.get() == digest(report), "unverified or changed report")
    clean = strict(canonical(report))
    expected = _expected_markdown(clean)
    require(type(content) is bytes and content == markdown(report) == markdown(clean)
            == markdown(dict(reversed(list(clean.items()))))
            and digest(report) == digest(clean) == _verified_report.get(),
            "non-deterministic Markdown")
    lines = content.decode().splitlines()
    for label, value in (("Scientific JSON", digest(clean)), ("Contract", PIN),
                         ("Checkpoint manifest", MANIFEST_PIN), ("Logical records", clean["records_sha256"])):
        require(lines.count(f"{label} SHA-256 `{value}`") == 1, "Markdown provenance")
    if not mini:
        _confirmation_sections(clean, lines)
    require(content == expected, "independent Markdown byte mismatch")
