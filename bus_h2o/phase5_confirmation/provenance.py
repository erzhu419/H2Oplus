"""Byte pins and reproducible inventories. Never open a historical outcome ledger."""

import json
import os
import platform
import re
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
DIAG = PACKAGE / "diagnostics"
ART = DIAG / "artifacts"
WEIGHTS = ART / "checkpoints"
MANIFEST = DIAG / "prospective_checkpoints_manifest.json"
MANIFEST_PIN = "be95aa890b68f959190e4a039bebc2ab48638b366a3bb699d50f9c284638c655"
PILOT = ROOT / "network_b_pilot1c/diagnostics/artifacts"
CONTRACT = ROOT / "phase4_applicability/diagnostics/phase5_preregistration_contract.json"
PIN = "7b5f762b43c8ce23c23af60e8bfceb9286291d879954c40c655e74a1cf4b466c"
PREVIOUS = "05d9b16406632ee81903504fa57fa891e9fe8e7a1b647fd0d01ff9bfb291f990"
ENCODER = "e6aa492f855b0a4aad1daa42d54227ef7e71341c135f474a9148eb1f3ee35300"
TRAINING = "0c19835b082a95f125ec62479b0739d2303701ca082ca765355e5f281e3af9cf"
HELPERS = {
    "route_a_control_screen/network_b_live.py":
        "9902f4b9770ea60938743f3d883ceb3fbd5ae0b3d48d9c141c6e6078867f6727",
    "route_a_control_screen/__init__.py":
        "6251b806b052a406b9f9c511d65ad7cfdfbafae8eb6fc1d8f9d678d8e14d37af",
}
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
LIBRARY_PREFIXES = ("libblas", "libcblas", "liblapack", "libopenblas", "libmkl",
                    "libomp", "libiomp", "libgomp", "libtorch", "libsumo", "libxerces",
                    "libproj", "libgdal", "libgfortran", "libquadmath")
REQUIRED_DISPATCH = frozenset((
    "libblas.so.3.9.0", "libcblas.so.3.9.0", "liblapack.so.3.9.0", "libmkl_core.so.2",
    "libmkl_def.so.2", "libmkl_gnu_thread.so.2", "libmkl_intel_lp64.so.2",
    "libmkl_intel_thread.so.2", "libmkl_vml_def.so.2",
))
SEEDS = tuple(range(45, 55))
B0, B1 = "BC_MPC_student_L0", "BC_MPC_student_L1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def strict(raw):
    def unique(items):
        require(len(items) == len(dict(items)), "duplicate key")
        return dict(items)

    obj = json.loads(raw, object_pairs_hook=unique)
    canonical(obj)  # Includes overflows such as 1e600.
    return obj


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def is_sha256(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "missing or indirect file " + str(path))
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def sources(directory):
    require(directory.resolve() == directory, "indirect tree")
    return {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(directory.rglob("*.py"))}


def contract():
    raw = CONTRACT.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "contract byte pin")
    c = strict(raw)
    require(c["status"] == "SEALED_HOLD" and c["authorized"] is False
            and c["authorization"] is False and c["supersedes_contract_sha256"] == PREVIOUS,
            "historical seal")
    return c


def verify_inputs():
    c = contract()
    trees = {}
    for name, record in c["code"].items():
        files = sources(ROOT / name)
        require(files == record["files"] and digest(files) == record["sha256"], name)
        trees[name] = digest(files)
    require(len(trees) == 4 and sum(len(v["files"]) for v in c["code"].values()) == 76,
            "source census")
    helpers = dict(HELPERS)
    helpers["route_a_control_screen/run_network_b_screen.py"] = c["generator_source_sha256"]
    for name in ("network_b/sumo_compiler.py", "network_b/sumo_runner.py"):
        helpers[name] = c["code"]["network_b"]["files"][name]
    for name, expected in {**helpers, **c["frozen_files_sha256"]}.items():
        require(file_sha(ROOT / name) == expected, "input digest " + name)
    require(file_sha(PILOT / "training.json") == TRAINING, "Pilot training bytes")
    from bus_h2o.network_b_pilot1c import protocol as p, checks
    from bus_h2o.phase4_applicability import protocol_p4 as p4
    a = dict(offline=p.OFFLINE, validation=p.VALIDATION, cells=p.CELLS)
    require(digest(a) == c["allocation_sha256"] == digest(c["allocation"])
            and canonical(p4.PARTITIONS) == canonical(c["rng"]["registry"]), "allocation")
    p.validate_partitions(*p4.PARTITIONS.values(), c["rng"]["confirmation_donors"], SEEDS)
    fit = checks.verify_training(PILOT / "training.json")
    require(fit["contract_sha256"] == ENCODER == c["pilot_encoder_sha256"]
            and fit["training_sha256"] == c["pilot_training_sha256"]
            and fit["prices"]["matched"] == 4, "P2-3E-01")
    for name, label in (("teacher", "L_MPC_matched"), ("teacher_L0", "L0_MPC_matched")):
        item = fit["archives"][name]
        require(item["teacher_arm"] == label and item["decisions"] == 21504
                and item["days"] == 48 and item["path"] == "artifacts/" + name + ".npz"
                and item["sha256"] == file_sha(PILOT / (name + ".npz")), "teacher label")
    planning = c["power"]["phase3_ledger"]
    require(planning["sha256"] == "e33c5c3f550d6d1543b511970bb7d53ec4d7412e8bb642f44a024af3b5e9549e",
            "archived planning receipt")
    return dict(contract_sha256=PIN, trees=trees, helpers=helpers, training_file_sha256=TRAINING,
                training_sha256=fit["training_sha256"], encoder_sha256=ENCODER,
                allocation_sha256=digest(a), archives=c["frozen_files_sha256"],
                planning_receipt=planning, allocation=c["allocation"])


def _mapped_libraries():
    """Collect the loaded files, rejecting deleted or replaced mappings."""
    prefix = Path(sys.prefix).resolve(strict=True)
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        path = Path(fields[5]).resolve()
        if (not re.search(r"\.so(?:\.|$| \(deleted\)$)", path.name)
                or not (prefix in path.parents or path.name.startswith(LIBRARY_PREFIXES))):
            continue
        require(not fields[5].endswith(" (deleted)"), "deleted shared library")
        stat = path.stat()
        device = tuple(int(n, 16) for n in fields[3].split(":"))
        require((os.major(stat.st_dev), os.minor(stat.st_dev)) == device
                and stat.st_ino == int(fields[4]), "replaced shared library")
        mapped.add(path)
    require(REQUIRED_DISPATCH <= {p.name for p in mapped}, "incomplete numerical dispatch")
    return mapped


def runtime():
    require(all(os.environ.get(k) == "1" for k in THREADS), "set all three thread limits to 1")
    import numpy as np
    import torch
    import scipy.linalg
    import scipy.special
    import scipy.stats
    import libsumo
    import sumo
    import threadpoolctl
    torch.set_num_threads(1)
    # Preload the lazy dependencies of custody, analysis and the first-update
    # check so that all three paths bind the same complete set of extensions.
    import fcntl
    import statistics
    import torch._dynamo
    scipy.stats.t.cdf(0.0, 99)
    scipy.stats.t.ppf(0.975, 99)
    np.linalg.svd(np.eye(2))
    torch.mm(torch.eye(2), torch.eye(2))
    # Both reducers use the Student t distribution via complementary tail methods.
    special = scipy.special
    require(special.stdtr is special._ufuncs.stdtr and special.stdtrit is special._ufuncs.stdtrit
            and all(getattr(scipy.stats.t, name).__module__ == "scipy.stats._distn_infrastructure"
                    and getattr(scipy.stats.t, "_" + name).__module__ == "scipy.stats._continuous_distns"
                    for name in ("ppf", "isf", "cdf", "sf")),
            "Student t implementation")
    modules = (np, torch, scipy, libsumo, sumo, threadpoolctl, np.core._multiarray_umath,
               torch._C, libsumo.libsumo, libsumo.libsumo._libsumo, scipy.linalg._fblas,
               special, special._ufuncs, scipy.stats, scipy.stats._continuous_distns,
               scipy.stats._distn_infrastructure)
    if "scipy.special._ufuncs_cxx" in sys.modules:
        modules += (sys.modules["scipy.special._ufuncs_cxx"],)
    paths = {m.__name__: str(Path(m.__file__).resolve()) for m in modules}
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    torch=str(torch.__version__), libsumo=version("libsumo"),
                    sumo=libsumo.getVersion()[1].split()[-1])
    require(versions == dict(python="3.8.20", numpy="1.24.3", scipy="1.10.1", torch="2.4.1",
                             libsumo="1.25.0", sumo="1.25.0"), "runtime versions")
    distributions = {name: version(name) for name in ("numpy", "scipy", "torch", "libsumo")}
    require(all(versions[name] == build for name, build in distributions.items()),
            "distribution version drift")
    bins = [sys.executable, *paths.values(), Path(torch.__file__).parent / "lib/libtorch_cpu.so"]
    for name in ("sumo", "netconvert"):
        binary = Path(sumo.SUMO_HOME) / "bin" / name
        require(subprocess.check_output([str(binary), "--version"]).splitlines()[0].split()[-1]
                == b"1.25.0", name)
        bins.append(binary)
    pools = sorted(threadpoolctl.threadpool_info(), key=lambda row: row["filepath"])
    require(any(p["user_api"] == "blas" for p in pools)
            and all(p["num_threads"] == 1 for p in pools) and torch.get_num_threads() == 1,
            "thread discipline")
    bins.extend(p["filepath"] for p in pools)
    files = {Path(f).resolve(strict=True) for f in bins} | _mapped_libraries()
    return dict(versions=versions, distributions=distributions, imports=paths, libraries=pools,
                torch_threads=1, blas_threads=1,
                binaries={str(path): file_sha(path) for path in sorted(files)})
