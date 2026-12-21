"""Stable report bytes, separate from attempt order, logs and runtime measurements."""

from .provenance import digest


def number(x):
    return "undefined" if x is None else f"{x:.9g}"


def estimate(v):
    return f"{v['mean']:.6f} [{v['lower']:.6f}, {v['upper']:.6f}]"


def _status(veto):
    return "VETO" if veto else "CLEAR"


def markdown(report):
    from .reducer import ENDPOINTS, TESTS
    mini = report["mode"] == "development"
    n = report["native"]
    lines = ["# Phase 5 permitted-day verification" if mini else "# Phase 5 paired confirmation", "",
             f"Scientific JSON SHA-256 `{digest(report)}`", "",
             f"Contract SHA-256 `{report['contract_sha256']}`", "",
             f"Checkpoint manifest SHA-256 `{report['manifest_sha256']}`", "",
             f"Logical records SHA-256 `{report['records_sha256']}`", "",
             ("Development only. The two days and four arms support a parity check. "
              "No formal claim or safety clearance follows." if mini else
              "Inference conditions on the frozen training archives and ten paired fits. "
              "One deployment draws a single fit uniformly. Day clusters supply uncertainty. "
              "Marginal t intervals assume a valid day model and are approximate under non-normality."),
             "", f"SUMO 1.25.0 matched {n['episodes']:,} independent fast episodes, "
             f"{n['visits']:,} visits, {n['passengers']:,} passengers and "
             f"{n['opportunities']:,} opportunities at stops 2–5. No differing records, "
             "warnings, premature releases, missed alightings or teleports occurred. "
             "Sentinels cover two stress cells and only one live student, fit 45.", ""]
    if not mini:
        safety = report["safety"]
        screens = sorted((k, v) for k, v in safety.items() if k != "overall_veto")
        lines += ["## Ordered core tests", "",
                  "The 1 s noninferiority allowance is about half the developmental broad MPC gain. "
                  "A passing retention margin applies to the pooled stress stratum. "
                  "Development fit 44 failed both Block 1 margins and remains separate.", "",
                  "| Test | Mean and marginal 95% interval | p | Adjusted p | Status |",
                  "|---|---|---|---|---|"]
        for name, r in zip(TESTS, report["primary"]):
            state = "exploratory" if r["exploratory"] else "passed" if r["formal"] else "failed"
            if r["constant"]:
                state += ", audit constant days"
            lines.append(f"| {name} | {estimate(r)} | {number(r['p'])} | {number(r['adjusted_p'])} | {state} |")
        lines += ["", "The JSON includes all day vectors, quartiles and leave-one-day-out means.", "",
                  "| Companion | Test | Estimate |", "|---|---|---|"]
        for e, values in sorted(report["companions"].items()):
            for name, r in zip(TESTS, values):
                lines.append(f"| {e} | {name} | {estimate(r)} |")
        lines += ["", "## Individual fits and operational vetoes", "",
                  f"Deployment status **{_status(safety['overall_veto'])}**", "",
                  f"Point passes {report['point_passes']}/10. Failed fits {report['failures']}. "
                  "All 4,928 safety checks enter the deployment decision. "
                  "These checks screen observed means and do not certify population safety.", "",
                  "| Fit | Seven means in order | Veto | Zero loss in every core comparison |",
                  "|---|---|---|---|"]
        for k, block in screens:
            if k == "portfolio":
                means = [v["mean"] for v in report["primary"]]
            else:
                means = report["fits"][k]["means"]
            lines.append(f"| {k} | {', '.join(map(number, means))} | {_status(block['veto'])} | "
                         f"{'yes' if block['strict_core'] else 'no'} |")
        lines += ["", "| Test | Median | Range | Worst fits |", "|---|---|---|---|"]
        for name, v in zip(TESTS, report["fit_summary"]):
            lines.append(f"| {name} | {number(v['median'])} | {number(v['minimum'])} to "
                         f"{number(v['maximum'])} | {v['worst']} |")
        lines += ["", "| Fit | Stress | MPC gain | Sign | Raw margin | Common margin | Raw ratio | Common ratio |",
                  "|---|---|---|---|---|---|---|---|"]
        for k, block in sorted(report["retention"].items()):
            for g, v in sorted(block.items()):
                fields = ("denominator", "sign", "raw_margin", "common_margin", "raw_ratio", "common_ratio")
                lines.append(f"| {k} | {g} | " + " | ".join(number(v[x]) for x in fields) + " |")
        lines += ["", "Full strict core rows and worst cells accompany the integer gaps in JSON.", "",
                  "| Vetoed fit | Cell | Reference | Cohort | Harm s | Loss pp |", "|---|---|---|---|---|---|"]
        for k, block in screens:
            for v in block["rows"]:
                if v["harm_veto"] or v["completion_veto"]:
                    lines.append(f"| {k} | {v['cell']} | {v['reference']} | {v['cohort']} | "
                                 f"{number(v['harm_s'])} | {number(v['comp_loss_pp'])} |")
    lines += ["", "## Accrued cost by entry cohort", "",
              "Values are generalized seconds per entrant through 14,400 s with marginal 95% day intervals. "
              "Each cell has equal weight except in the final column.", ""]
    for name, table in [("Levels", report["welfare"]), *sorted(report["contrasts"].items())]:
        lines += [f"### {name}", "", "| Policy or contrast | Core | Background | All | Pooled all |",
                  "|---|---|---|---|---|"]
        for k, v in sorted(table.items()):
            lines.append(f"| {k} | " + " | ".join(estimate(v[e]) for e in ENDPOINTS) + " |")
        lines.append("")
    lines += ["## Operating totals", "",
              "| Policy | Cohort | Entrants | Completion | Waiting | Onboard | Denials | Bus h | Peak | Failures |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in sorted(report["operations"].items()):
        for k in ("core", "bg"):
            x = r[k]
            lines.append(f"| {name} | {k} | {x['entrants']} | {x['R']:.6f} | {x['waiting']} | "
                         f"{x['onboard']} | {x['denials']} | {r['bus_hours']:.6f} | {r['peak_fleet']} | "
                         f"{r['service_failures']} |")
    return ("\n".join(lines)+"\n").encode()


def terminal_failure(ledger):
    """Emit only authenticated integrity metadata, never reduction output or exception text."""
    from .provenance import canonical, require
    require(ledger.faults and not ledger.retry_allowed, "missing terminal evidence")
    faults = ledger.terminal_faults
    integrity = dict(ledger.custody.identity, ledger_head_sha256=ledger.head,
                     terminal_fault_count=len(faults), completed_jobs=len(ledger.done),
                     pending_jobs=len(ledger.pending), logical_rows=len(ledger.rows),
                     infrastructure_events=len(ledger.infrastructure))
    report = dict(status="HOLD", outcome="TERMINAL_FAILURE", formal=False, deployment_veto=True,
                  retry_allowed=False, faults=faults, integrity=integrity)
    lines = ["# HOLD / TERMINAL_FAILURE", "", "Deployment is vetoed. No retry is permitted.", "",
             "## Run integrity", ""]
    lines.extend(f"- {k} `{v}`" for k, v in sorted(integrity.items()))
    lines += ["", "## Terminal faults", ""]
    lines.extend("- `" + canonical(fault).decode() + "`" for fault in faults)
    return report, ("\n".join(lines) + "\n").encode()
