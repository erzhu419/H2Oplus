"""One-time selection and independent CPU replay of the complete paired inventory."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import subprocess
import sys

import numpy as np
import torch

from bus_h2o.network_b_pilot1c import checks, trainer
from . import attestation, student
from .provenance import (ART, B0, B1, DIAG, MANIFEST, MANIFEST_PIN, PACKAGE, PILOT, PIN, ROOT, SEEDS,
                         WEIGHTS, canonical, contract, digest, file_sha, require, runtime,
                         sources, strict, verify_inputs)

REPORT = DIAG / "prospective_training_report.md"
MODULE = "bus_h2o.phase5_confirmation.train_prospective"


def inventory(expected, *, frozen=True):
    """Check every logical binding and byte before deserializing any tensor."""
    raw = MANIFEST.read_bytes()
    require(sha256(raw).hexdigest() == expected == MANIFEST_PIN, "external manifest digest")
    m = strict(raw)
    # The frozen map describes the code at selection. Only the preparation receipt
    # can bind a later execution map to this exact checkpoint lineage.
    receipt = attestation.verify(attestation.RECEIPT)
    require(digest(m["runner"]) == m["runner_sha256"]
            and receipt["manifest_sha256"] == expected
            and receipt["runner_sources"] == sources(PACKAGE)
            and digest(receipt["runner_sources"]) == receipt["runner_sha256"]
            and receipt["contract_sha256"] == m["inputs"]["contract_sha256"] == PIN,
            "runner or contract drift")
    require(canonical([(r["seed"], r["public"]) for r in m["training"]])
            == canonical(student.JOBS), "winner census")
    hashes, paths = set(), set()
    for r in m["training"]:
        seed, arm = r["seed"], r["public"]
        student.guard(seed, arm, r["internal"], r["teacher"], r["live"])
        cp = r["checkpoint"]
        name = f"{seed}_{r['internal']}_pre_None.pt"
        path = WEIGHTS / name
        require(cp["file"] == name and path.resolve() == path and file_sha(path) == cp["sha256"]
                and cp["sha256"] not in hashes and r["alpha"] is None
                and (not frozen or path.stat().st_mode & 0o777 == 0o444), "checkpoint binding")
        hashes.add(cp["sha256"])
        paths.add(path)
        history = r["history"]
        require(tuple(h["step"] for h in history) == student.STEPS
                and all(len(h["episodes"]) == len(h["representative"]) == 8
                        and h["validation"] == float(np.mean(h["episodes"])) for h in history)
                and (r["validation"], r["best_step"]) ==
                min((h["validation"], h["step"]) for h in history)
                and r["normalization_sha256"] == digest(m["normalization"]), "selection record")
    require(paths == set(WEIGHTS.iterdir()), "unexpected checkpoint file")
    return m


def validated(expected, *, frozen=True):
    m = inventory(expected, frozen=frozen)
    current = runtime()
    receipt = attestation.verify(attestation.RECEIPT)
    require(m["inputs"] == verify_inputs() and receipt["runtime_sha256"] == digest(current)
            and canonical(receipt["runtime"]) == canonical(current), "inventory drift")
    # Retain every historical binding, with additional import paths and files allowed
    # only in the independently checked execution inventory.
    for name, old in m["runtime"].items():
        value = current[name]
        if name in ("imports", "binaries"):
            value = {k: value[k] for k in old}
        require(canonical(old) == canonical(value), "training environment drift")
    require(m["normalization"] == student.archives(), "normalization drift")
    require(checks.verify_training(MANIFEST) == m, "prospective encoder binding")
    return m


def load_winner(m, seed, arm):
    """Validate the signed row, model architecture and normalization at load time."""
    require(type(seed) is int and (seed, arm) in student.JOBS, "fit")
    row = m["training"][student.JOBS.index((seed, arm))]
    student.guard(seed, arm, row["internal"], row["teacher"], row["live"])
    require((seed, arm) == (row["seed"], row["public"]), "swapped row")
    raw = (WEIGHTS / row["checkpoint"]["file"]).read_bytes()
    require(sha256(raw).hexdigest() == row["checkpoint"]["sha256"], "changed weight")
    checks.verify_training(PILOT / "training.json")
    require(checks.verify_training(MANIFEST) == m, "manifest changed")
    obj = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    require(set(obj) == {"quad", "reference_only", "weights"} and obj["quad"] is True
            and obj["reference_only"] is False, "architecture or fallback")
    model = trainer._new_model(row["internal"], m["normalization"])
    tensors = obj["weights"]
    require(row["shapes"] == {k: list(t.shape) for k, t in tensors.items()}
            and all(torch.isfinite(t).all() and t.dtype == torch.float32 for t in tensors.values())
            and all(torch.equal(tensors[k], getattr(model, k)) for k in ("mu", "sd", "sd_A")),
            "tensor mismatch")
    model.load_state_dict(tensors, strict=True)
    return model.eval(), row["live"]


def _replay(expected, index):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m = inventory(expected, frozen=False)
    require(verify_inputs() == m["inputs"], "reload provenance")
    row = m["training"][index]
    model, live = load_winner(m, row["seed"], row["public"])
    result = student.evaluate(model, live)
    best = next(p for p in row["history"] if p["step"] == row["best_step"])
    require(all(canonical(best[k]) == canonical(v) for k, v in result.items()), "reload mismatch")
    print(digest(result))


def replay_all(expected):
    """Each subprocess gets the external byte pin and starts with a clean interpreter."""
    m = inventory(expected, frozen=False)

    def run(i):
        out = subprocess.check_output([sys.executable, "-B", "-m", MODULE, "_replay", expected, str(i)],
                                      cwd=ROOT.parent, text=True)
        r = m["training"][i]
        best = next(p for p in r["history"] if p["step"] == r["best_step"])
        require(out.strip() == digest({k: v for k, v in best.items() if k not in ("step", "lr")}),
                "independent replay receipt")
        return out.strip()

    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(run, range(20)))


def training_report(m, expected):
    lines = ["# Prospective student training under SEALED_HOLD", "",
             f"Manifest SHA-256 `{expected}`", "", f"Contract SHA-256 `{PIN}`", "",
             "Each mask used the original 48 OFFLINE assignments, three per cell, with 21,504 "
             "hard p4 labels. Normalization came from offline_42.npz. L0 used teacher_L0.npz "
             "and periodic rivals. L1 used teacher.npz and realized rivals through the internal "
             "BC_MPC_student alias. Both used the 4+4 encoder and quadratic prior.", "",
             "The frozen student loop drew 256 samples with replacement per update. It minimized "
             "masked cross-entropy over negative core differences with AdamW, initial rate 0.001, "
             "weight decay 0.0001, no clipping and cosine decay to 0.0001 over 9,999 transitions. "
             "Each mask reset the same CPU seed. TD and online entry points were blocked.", "",
             "Each fit used eight assigned PILOT_VAL days, 11201–11208. Only 11203 has H600 stress. "
             "No H360 stress day occurs. This historical imbalance was retained. Across 20 fits "
             "there were 100 checkpoint scores from 800 validation episodes, followed by 160 "
             "verification episodes in 20 clean processes. Lowest mean core cost won, earliest "
             "step on ties. Every episode cost and full command vector digest reproduced exactly.",
             "", "| Seed | Mask | 2k | 4k | 6k | 8k | 10k | Step | Winner SHA-256 |",
             "|---:|:---|---:|---:|---:|---:|---:|---:|:---|"]
    for r in m["training"]:
        curve = " | ".join(f"{h['validation']:.9f}" for h in r["history"])
        lines.append(f"| {r['seed']} | {r['public'][-2:]} | {curve} | {r['best_step']} | "
                     f"`{r['checkpoint']['sha256']}` |")
    return "\n".join(lines) + "\n"


def freeze():
    require(not MANIFEST.exists(), "refusing to replace manifest")
    meta = strict((ART / "inputs.json").read_bytes())
    require(all(file_sha(PACKAGE / k) == v for k, v in meta["training_code"].items())
            and meta["inputs"] == verify_inputs() and meta["runtime"] == runtime(),
            "training provenance changed")
    rows = [strict(student.receipt(*job).read_bytes()) for job in student.JOBS]
    runner = sources(PACKAGE)
    m = checks.bind_training(dict(meta, training=rows, runner=runner, runner_sha256=digest(runner),
                                  recipe=contract()["candidate"]))
    with MANIFEST.open("x") as stream:
        json.dump(m, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
    expected = file_sha(MANIFEST)
    validated(expected, frozen=False)
    replay_all(expected)
    for path in WEIGHTS.iterdir():
        path.chmod(0o444)
    inventory(expected)
    with REPORT.open("x") as out:
        out.write(training_report(m, expected))
    MANIFEST.chmod(0o444)
    from .attestation import RECEIPT, attest, preparation
    attest(RECEIPT, preparation())
    print("Verified 20/20", expected)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_replay":
        _replay(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:] == ["train"]:
        student.train()
        freeze()
    else:
        raise SystemExit("Expected train without overrides")
