"""Verify the executable environment without loading any traffic."""

from copy import deepcopy
from pathlib import Path
import re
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


def test_all_mapped_numerical_libraries_are_bound():
    observed = provenance.runtime()
    signed = attestation.verify(attestation.RECEIPT)["runtime"]
    assert observed == signed
    binaries = signed["binaries"]
    prefix = Path(sys.prefix).resolve()
    prefixes = ("libblas", "libcblas", "liblapack", "libopenblas", "libmkl",
                "libomp", "libiomp", "libgomp", "libtorch", "libsumo", "libxerces",
                "libproj", "libgdal", "libgfortran", "libquadmath")
    paths = {Path(line[line.index("/"):]).resolve()
             for line in Path("/proc/self/maps").read_text().splitlines()
             if "/" in line and re.search(r"\.so(?:\.|$)", line)}
    relevant = {p for p in paths if prefix in p.parents or p.name.startswith(prefixes)}
    assert {"libblas.so.3.9.0", "libcblas.so.3.9.0", "liblapack.so.3.9.0",
            "libmkl_core.so.2", "libmkl_def.so.2", "libmkl_gnu_thread.so.2",
            "libmkl_intel_lp64.so.2", "libmkl_intel_thread.so.2", "libmkl_vml_def.so.2"
            } <= {p.name for p in relevant}
    assert not {str(p) for p in relevant} - binaries.keys()
    for path in relevant:
        assert binaries[str(path)] == file_sha(path)


def test_reject_each_file_drift_at_admission(monkeypatch):
    signed = attestation.verify(attestation.RECEIPT)
    observed = deepcopy(signed["runtime"])
    monkeypatch.setattr(attestation, "runtime", lambda: observed)
    for path, checksum in signed["runtime"]["binaries"].items():
        observed["binaries"][path] = "0" * 64
        with pytest.raises(ValueError, match="preparation binding"):
            contract_gate.authorize("dry_run")
        del observed["binaries"][path]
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
