"""One-time compatibility audit for the specific unbound Round 3E training file."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .checks import bind_training, verify_training
from .trainer import ARTIFACTS


REPORT_SHA256 = "885829f0a77fdfd90008344915e3445cc6f012880196a541f4a08b45c28a2d59"
UNBOUND_SHA256 = "c7f1d16a3e8b346e0d8fdb179c4944fff735e9e47d71b562127b666a3ec6b5de"
CONTRACT_SHA256 = "e6aa492f855b0a4aad1daa42d54227ef7e71341c135f474a9148eb1f3ee35300"


def _checked_bytes(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected Round 3E file {path.name}")
    return data


def migrate():
    """Never invoked by evaluation. Reject any other historical training manifest."""
    path = ARTIFACTS / "training.json"
    report = json.loads(_checked_bytes(ARTIFACTS.parent / "pilot1c_report.json", REPORT_SHA256))
    fit = json.loads(_checked_bytes(path, UNBOUND_SHA256))
    if any(fit[k] != report[k] for k in ("prices", "archives")):
        raise ValueError("training archive metadata differs from Round 3E")
    for archive in fit["archives"].values():
        _checked_bytes(ARTIFACTS.parent / archive["path"], archive["sha256"])
    for run, frozen in zip(fit["training"], report["training"]):
        if any(value != frozen[key] for key, value in run.items()):
            raise ValueError("training run differs from Round 3E")
        for group in ("offline", "online", "arch_b"):
            for record in run[group]:
                ckpt = record["checkpoint"]
                _checked_bytes(ARTIFACTS / ckpt["file"], ckpt["sha256"])
    bound = bind_training(fit)
    if bound["contract_sha256"] != CONTRACT_SHA256:
        raise ValueError("Round 3E fixture or encoder semantics changed")
    for source, digest in bound["encoder_contract"]["source_sha256"].items():
        if report["source_sha256"][source] != digest:
            raise ValueError(f"incompatible Round 3E source {source}")
    # Validate the complete file before replacing the local manifest.
    with NamedTemporaryFile(dir=ARTIFACTS, mode="w", delete=False, encoding="utf-8") as f:
        json.dump(bound, f, allow_nan=False, indent=2)
        f.write("\n")
    tmp = Path(f.name)
    try:
        verify_training(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return bound["contract_sha256"]


if __name__ == "__main__":
    print(migrate())
