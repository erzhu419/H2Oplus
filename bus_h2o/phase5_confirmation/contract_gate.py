"""No traffic imports or side effects on admission. The historical contract grants no access."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from weakref import WeakKeyDictionary

from .attestation import EXECUTION_ANNEX_PIN, RECEIPT
from .provenance import (ART, B0, B1, DIAG, MANIFEST, MANIFEST_PIN, PACKAGE, PIN,
                         REQUIRED_DISPATCH, ROOT, SEEDS,
                         canonical, contract, digest, file_sha, is_sha256, require, sources, strict)

M0, M1, O4 = "L0_MPC_p4", "L_MPC_p4", "one_move_MPC_p4"
TREE = "GBDT_MPC_student_L1"
REFS = (M0, M1, O4, "one_move_MPC_p8", "own_skip6", TREE, "L_MPC_s5fix")
SENTINELS = ((M0, None), (M1, None), (O4, None), (B1, 45))
FITS = tuple((r, None) for r in REFS) + tuple((a, s) for a in (B0, B1) for s in SEEDS)
DRY = (14001, 14002)
STRESS = ((360, "sigma_75", .5, 1.), (600, "sigma_120", .5, 1.))
CELLS = tuple((h, "sigma_" + str(sigma), rho, p)
              for h, levels in ((360, (45, 75)), (600, (75, 120)))
              for sigma in levels for rho in (.5, 2.) for p in (.6, 1.))
AUTHORITY = Path("/etc/h2oplus/phase5")
RELEASE = AUTHORITY / "release.json"
DRY_RESULT = DIAG / "permitted_dry_run.json"
DRY_REPORT = DIAG / "permitted_dry_run.md"
ATTEMPT = ART / "single_attempt" / "ledger.jsonl"


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT.parent).decode().strip()


def check_commit(commit):
    # All authorized untracked inputs are already ignored artifacts or detached files.
    # There are no exceptions for visible untracked paths.
    require(type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit)
            and commit == _git("rev-parse", "HEAD^{commit}")
            and not _git("status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none")
            and _git("rev-parse", "--show-toplevel") == str(ROOT.parent), "unclean or mutable release")
    tracked = set(_git("ls-files", "--", "bus_h2o/phase5_confirmation").splitlines())
    for p in [ROOT / name for name in sources(PACKAGE)] + [MANIFEST, RECEIPT, DRY_RESULT, DRY_REPORT]:
        require(str(p.relative_to(ROOT.parent)) in tracked, "uncommitted runner")


def _external(name, private=False):
    path = AUTHORITY / name
    for p in (AUTHORITY, path):
        require(p.resolve() == p and p.stat().st_uid == 0 and not p.stat().st_mode & 0o022,
                "untrusted release authority")
    if private:
        require(not path.stat().st_mode & 0o007, "ledger key permissions")
    return path


def signed_release():
    if not RELEASE.is_file():
        raise PermissionError("SEALED_HOLD. Detached authorization absent")
    raw = _external("release.json").read_bytes()
    result = subprocess.run(["/usr/bin/openssl", "dgst", "-sha256", "-verify",
                             str(_external("release.pem")), "-signature",
                             str(_external("release.sig"))], input=raw, capture_output=True)
    require(result.returncode == 0, "invalid release signature")
    return strict(raw)


def scope(c):
    return dict(recipients=c["design"]["days"], donors=c["rng"]["confirmation_donors"],
                cells=CELLS, references=REFS, candidates=(B0, B1), seeds=SEEDS, donor_offset=900,
                native_days=c["native"]["days"], native_cells=STRESS, native_arms=SENTINELS,
                roles=("genuine", "shuffle", "donor"), engines=("fast", "native"), attempts=1)


def custody_path(value):
    require(type(value) is str and Path(value).is_absolute(), "absolute custody path required")
    path = Path(value)
    require(str(path) == value and ROOT.parent not in path.parents and path != ROOT.parent
            and path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1
            and not (path.parent.stat().st_mode | path.stat().st_mode) & 0o022,
            "custody must be a private, detached, provisioned file")
    return path


def check_release(r, c):
    """Compare typed complete arrays before any model, worker, traffic or cache access."""
    require(type(r) is dict and r.get("authorized_for_sealed_execution") is True
            and r.get("contract_sha256") == PIN and canonical(r.get("allowlists")) == canonical(scope(c))
            and all(type(r.get(k)) is str and re.fullmatch("[a-zA-Z0-9_-]{1,128}", r[k])
                    for k in ("release_token", "run_id")), "invalid or partial release")
    require(set(r) == {"authorized_for_sealed_execution", "contract_sha256", "allowlists",
                       "release_token", "run_id", "commit", "manifest_sha256", "runner_sha256",
                       "runtime_sha256", "preparation_sha256", "ledger_key_sha256", "custody_path",
                       "execution_annex_sha256", "tier_l_audit_receipt_sha256",
                       "tier_l", "tier_w", "private_sidecar", "independent_audit", "dry_run_sha256"}
            and all(r[k] is True for k in ("tier_l", "tier_w", "private_sidecar", "independent_audit")),
            "missing sign-off")
    require(all(is_sha256(v) for k, v in r.items() if k.endswith("_sha256")), "release digest")
    require(r["execution_annex_sha256"] == EXECUTION_ANNEX_PIN
            == file_sha(_external("Route_A_Batch005_TierW_Review.md"))
            and r["tier_l_audit_receipt_sha256"] == file_sha(_external("tier_l_audit_receipt.json")),
            "execution annex or independent Tier-L receipt mismatch")
    custody_path(r["custody_path"])
    check_commit(r["commit"])
    require(r["manifest_sha256"] == MANIFEST_PIN == file_sha(MANIFEST)
            and r["runner_sha256"] == digest(sources(PACKAGE))
            and r["preparation_sha256"] == file_sha(RECEIPT)
            and r["dry_run_sha256"] == file_sha(DRY_RESULT), "stale authorization")
    key = _external("ledger.key", private=True).read_bytes()
    require(len(key) >= 32 and sha256(key).hexdigest() == r["ledger_key_sha256"], "ledger key")
    return key


def _admit(mode):
    require(type(mode) is str and mode in ("dry_run", "execute", "report"), "mode or frozen training")
    sealed = mode in ("execute", "report")
    release = signed_release() if sealed else None
    c = contract()
    require(canonical(CELLS) == canonical(c["design"]["cells"])
            and canonical(STRESS) == canonical(c["design"]["stress"])
            and list(REFS) == c["safety"]["references"] and list(SEEDS) == c["candidate"]["seeds"],
            "registration mismatch")
    key = check_release(release, c) if sealed else None
    from .attestation import preparation, verify
    signed = verify(RECEIPT)
    binaries = signed["runtime"]["binaries"]
    require(REQUIRED_DISPATCH <= {Path(name).name for name in binaries}
            and all(is_sha256(value) for value in binaries.values())
            and signed["runtime_sha256"] == digest(signed["runtime"])
            and canonical(signed) == canonical(preparation()), "preparation binding")
    if sealed:
        from .render import markdown
        dry = verify(DRY_RESULT)
        require(dry["manifest_sha256"] == MANIFEST_PIN and dry["contract_sha256"] == PIN
                and dry["days"] == list(DRY) and dry["mode"] == "development"
                and dry["native"] == dict(episodes=16, visits=17920, passengers=71680, opportunities=7168)
                and is_sha256(dry["records_sha256"]) and markdown(dry) == DRY_REPORT.read_bytes(),
                "unverified dry run")
        require(all(release[k] == signed[k] == dry[k] for k in ("runner_sha256", "runtime_sha256")),
                "runtime or source authorization")
    from .train_prospective import validated
    validated(MANIFEST_PIN)
    return mode, canonical(release), key, MANIFEST_PIN


class PermissionHandle:
    """Identity capability. No caller-supplied fields, deserialization or copies confer access."""

    __slots__ = ("__weakref__",)

    def __new__(cls):
        raise PermissionError("use authorize")

    def __reduce__(self):
        raise PermissionError("permission handles cannot be serialized")


def _capabilities():
    token = object()
    issued = WeakKeyDictionary()
    temporary = WeakKeyDictionary()
    active = WeakKeyDictionary()

    def authorize(mode):
        info = _admit(mode)
        handle = object.__new__(PermissionHandle)
        issued[handle] = (token, info)
        return handle

    def state(permission, modes):
        if type(permission) is not PermissionHandle or permission not in issued:
            raise PermissionError("no authority")
        seal, (mode, release, key, pin) = issued[permission]
        if seal is not token or mode not in modes:
            raise PermissionError("wrong mode")
        return mode, strict(release), key, pin

    @contextmanager
    def development_path(permission):
        state(permission, ("dry_run",))
        require(permission not in temporary, "development ledger already active")
        with TemporaryDirectory(dir=ART, prefix="development-") as directory:
            temporary[permission] = Path(directory) / "ledger.jsonl"
            try:
                yield temporary[permission]
            finally:
                del temporary[permission]

    def ledger_access(permission, path):
        info = state(permission, ("dry_run", "execute", "report"))
        expected = temporary.get(permission) if info[0] == "dry_run" else ATTEMPT
        if type(path) is not type(ATTEMPT) or path != expected:
            raise PermissionError("wrong ledger scope")
        return info

    @contextmanager
    def attempt(permission):
        from .ledger import Ledger
        state(permission, ("execute", "report"))
        with Ledger(permission, ATTEMPT) as ledger:
            active[permission] = ledger
            try:
                yield ledger
            finally:
                del active[permission]

    def traffic_mode(permission):
        mode = state(permission, ("dry_run", "execute"))[0]
        if mode == "execute" and (permission not in active or not active[permission].retry_allowed):
            raise PermissionError("no active attempt")
        return mode

    return authorize, state, development_path, ledger_access, attempt, traffic_mode


authorize, state, development_path, ledger_access, attempt, _traffic_mode = _capabilities()
del _capabilities


def design(permission):
    mode = state(permission, ("dry_run", "execute", "report"))[0]
    if mode == "dry_run":
        return DRY, STRESS, SENTINELS
    return tuple(contract()["design"]["days"]), CELLS, FITS


def _check_day(mode, role, day, cell):
    require(type(role) is str and role in ("recipient", "donor")
            and type(day) is int and type(cell) is tuple
            and tuple(map(type, cell)) == (int, str, float, float) and cell in CELLS,
            "invalid role, day or cell")
    recipient = day if role == "recipient" else day - 900
    if mode == "dry_run":
        require(recipient in DRY and cell in STRESS, "development assignment only")
    else:
        require(15001 <= recipient <= 15100, "unregistered assignment")


def check_day(permission, role, day, cell):
    _check_day(_traffic_mode(permission), role, day, cell)


def check_job(permission, job, *, replay=False):
    mode = state(permission, ("dry_run", "execute", "report"))[0] if replay else _traffic_mode(permission)
    day, cell, arm, fit = job
    _check_day(mode, "recipient", day, cell)
    options = SENTINELS if mode == "dry_run" else FITS
    require(type(arm) is str and (fit is None or type(fit) is int) and (arm, fit) in options,
            "policy or fit")
    if arm in (M1, B1):
        _check_day(mode, "donor", day + 900, cell)
