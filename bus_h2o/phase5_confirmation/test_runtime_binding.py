"""Verify the executable environment without loading any traffic."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

from . import attestation, contract_gate, provenance, train_prospective
from .provenance import MANIFEST_PIN, digest, file_sha


def test_executed_numerical_files_and_frozen_lineage():
    signed = attestation.verify(attestation.RECEIPT)
    assert signed == attestation.preparation()
    assert signed["manifest_sha256"] == MANIFEST_PIN
    assert signed["runner_sha256"] == digest(signed["runner_sources"])
    runtime = signed["runtime"]
    assert signed["runtime_sha256"] == digest(runtime)
    assert runtime["distributions"] == dict(numpy="1.24.3", scipy="1.10.1", torch="2.4.1",
                                             libsumo="1.25.0")
    for module in ("scipy.special._ufuncs", "scipy.special._ufuncs_cxx",
                   "scipy.stats._continuous_distns", "scipy.stats._distn_infrastructure",
                   "scipy.linalg._fblas", "numpy.core._multiarray_umath", "torch._C",
                   "libsumo._libsumo"):
        path = Path(sys.modules[module].__file__).resolve()
        assert runtime["imports"][module] == str(path)
        assert runtime["binaries"][str(path)] == file_sha(path)


def test_reject_each_file_drift_at_admission(monkeypatch):
    signed = attestation.verify(attestation.RECEIPT)
    observed = deepcopy(signed["runtime"])
    monkeypatch.setattr(attestation, "runtime", lambda: observed)
    for path, checksum in signed["runtime"]["binaries"].items():
        observed["binaries"][path] = "0" * 64
        with pytest.raises(ValueError, match="preparation binding"):
            contract_gate.authorize("dry_run")
        observed["binaries"][path] = checksum


def test_reject_distribution_and_source_drift(monkeypatch):
    version = provenance.version
    monkeypatch.setattr(provenance, "version",
                        lambda name: "1.10.1+other" if name == "scipy" else version(name))
    with pytest.raises(ValueError, match="distribution"):
        provenance.runtime()
    monkeypatch.setattr(train_prospective, "sources", lambda package: {})
    with pytest.raises(ValueError, match="runner"):
        train_prospective.inventory(MANIFEST_PIN)
