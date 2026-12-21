"""No traffic imports or side effects on admission. The historical contract grants no access."""

from hashlib import sha256
from pathlib import Path
import re
import subprocess
from weakref import WeakKeyDictionary

from .provenance import (B0, B1, DIAG, MANIFEST, PACKAGE, PIN, ROOT, SEEDS, canonical,
                         contract, digest, file_sha, require, sources, strict)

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
RECEIPT = DIAG / "preparation.json"
DRY_RESULT = DIAG / "permitted_dry_run.json"
DRY_REPORT = DIAG / "permitted_dry_run.md"


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT.parent).decode().strip()


def check_commit(commit):
    require(type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit)
            and commit == _git("rev-parse", "HEAD^{commit}")
            and not _git("status", "--porcelain", "--untracked-files=no"), "unclean or mutable release")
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


def check_release(r, c):
    """Compare typed complete arrays before any model, worker, traffic or cache access."""
    require(isinstance(r, dict) and r.get("authorized_for_sealed_execution") is True
            and r.get("contract_sha256") == PIN and canonical(r.get("allowlists")) == canonical(scope(c))
            and all(type(r.get(k)) is str and re.fullmatch("[a-zA-Z0-9_-]{1,128}", r[k])
                    for k in ("release_token", "run_id")), "invalid or partial release")
    require(set(r) == {"authorized_for_sealed_execution", "contract_sha256", "allowlists",
                       "release_token", "run_id", "commit", "manifest_sha256", "runner_sha256",
                       "runtime_sha256", "preparation_sha256", "ledger_key_sha256",
                       "tier_l", "tier_w", "private_sidecar", "independent_audit", "dry_run_sha256"}
            and all(r[k] is True for k in ("tier_l", "tier_w", "private_sidecar", "independent_audit")),
            "missing sign-off")
    check_commit(r["commit"])
    require(r["manifest_sha256"] == file_sha(MANIFEST)
            and r["runner_sha256"] == digest(sources(PACKAGE))
            and r["preparation_sha256"] == file_sha(RECEIPT)
            and r["dry_run_sha256"] == file_sha(DRY_RESULT), "stale authorization")
    key = _external("ledger.key", private=True).read_bytes()
    require(len(key) >= 32 and sha256(key).hexdigest() == r["ledger_key_sha256"], "ledger key")
    return key


class Permission:
    """An empty object cannot authorize a job. Only issued handles have a registry entry."""


_issued = WeakKeyDictionary()


def authorize(mode):
    require(type(mode) is str and mode in ("train", "dry_run", "execute", "report"), "mode")
    sealed = mode in ("execute", "report")
    release = signed_release() if sealed else None
    c = contract()
    require(canonical(CELLS) == canonical(c["design"]["cells"])
            and canonical(STRESS) == canonical(c["design"]["stress"])
            and list(REFS) == c["safety"]["references"] and list(SEEDS) == c["candidate"]["seeds"],
            "registration mismatch")
    key = check_release(release, c) if sealed else None
    if mode == "train":
        from .student import train
        from .train_prospective import freeze
        train()
        return freeze()
    from .attestation import preparation, verify
    signed = verify(RECEIPT)
    require(signed == preparation(), "preparation binding")
    pin = release["manifest_sha256"] if sealed else signed["manifest_sha256"]
    from .train_prospective import inventory, validated
    m = inventory(pin)
    if sealed:
        from .render import markdown
        dry = verify(DRY_RESULT)
        require(dry["manifest_sha256"] == pin and dry["contract_sha256"] == PIN
                and dry["days"] == list(DRY) and dry["mode"] == "development"
                and dry["native"] == dict(episodes=16, visits=17920, passengers=71680, opportunities=7168)
                and markdown(dry) == DRY_REPORT.read_bytes(), "unverified dry run")
        require(digest(m["runtime"]) == release["runtime_sha256"], "runtime authorization")
        require(all(file_sha(Path(path)) == checksum for path, checksum in m["runtime"]["binaries"].items()),
                "runtime binary drift")
    validated(pin)
    permission = Permission()
    _issued[permission] = (mode, release, key, pin)
    return permission


def state(permission, modes):
    if type(permission) is not Permission or permission not in _issued:
        raise PermissionError("no authority")
    info = _issued[permission]
    if info[0] not in modes:
        raise PermissionError("wrong mode")
    return info


def design(permission):
    mode = state(permission, ("dry_run", "execute", "report"))[0]
    if mode == "dry_run":
        return DRY, STRESS, SENTINELS
    return tuple(contract()["design"]["days"]), CELLS, FITS


def check_day(permission, role, day, cell):
    mode = state(permission, ("dry_run", "execute"))[0]
    require(type(role) is str and role in ("recipient", "donor")
            and type(day) is int and type(cell) is tuple
            and tuple(map(type, cell)) == (int, str, float, float) and cell in CELLS,
            "invalid role, day or cell")
    recipient = day if role == "recipient" else day - 900
    if mode == "dry_run":
        require(recipient in DRY and cell in STRESS, "development assignment only")
    else:
        require(15001 <= recipient <= 15100, "unregistered assignment")


def check_job(permission, job):
    day, cell, arm, fit = job
    check_day(permission, "recipient", day, cell)
    options = SENTINELS if state(permission, ("dry_run", "execute"))[0] == "dry_run" else FITS
    require(type(arm) is str and (fit is None or type(fit) is int) and (arm, fit) in options,
            "policy or fit")
    if arm in (M1, B1):
        check_day(permission, "donor", day + 900, cell)
