"""Authenticated append-only transactions with a detached single-attempt high-water mark."""

from contextlib import ExitStack
import fcntl
import hmac
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import contract_gate as gate
from .provenance import canonical, digest, is_sha256, require, strict


def logical(row):
    _digests(row)
    role, d, c, a, s, engine, donor = row["key"]
    require(type(d) is int and (s is None or type(s) is int)
            and (donor is None or type(donor) is int)
            and tuple(map(type, c)) == (int, str, float, float)
            and role in ("genuine", "shuffle", "donor") and engine in ("fast", "native")
            and (donor is None if role == "genuine" else donor == d + 900), "logical types")
    require(all(is_sha256(row.get(k)) for k in ("manifest_sha256", "passengers_sha256", "visits_sha256"))
            and (row["history_sha256"] is None if role == "genuine" else is_sha256(row["history_sha256"]))
            and (is_sha256(row["checkpoint_sha256"]) if a in (gate.B0, gate.B1, gate.TREE)
                 else row["checkpoint_sha256"] is None), "invalid row digest")
    return role, d, tuple(c), a, s, engine, donor


def assignment(job):
    d, cell, arm, fit = job
    return d, tuple(cell), arm, fit


def _digests(obj):
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _digests(item)
    elif isinstance(obj, dict):
        for name, value in obj.items():
            if name in ("mac", "sha256") or name.endswith(("_sha256", "_digest")):
                if value is None and name in ("history_sha256", "checkpoint_sha256"):
                    continue  # logical() checks these role-dependent nulls.
                require(is_sha256(value), "noncanonical ledger digest")
            else:
                _digests(value)


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CustodyStore:
    """Lock the stable parent inode across replacement, replay, dispatch and publication."""

    def __init__(self, permission):
        mode, release, self.key, pin = gate.state(permission, ("execute", "report"))
        self.mode = mode
        self.path = gate.custody_path(release["custody_path"])
        self.identity = dict(run_id=release["run_id"], contract_sha256=gate.PIN,
                             checkpoint_manifest_sha256=pin, runner_source_sha256=release["runner_sha256"],
                             release_sha256=digest(release), attempt_seq=1)

    def __enter__(self):
        self.fd = os.open(self.path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.current = strict(self.path.read_bytes())
            self.fresh = self.current == dict(run_id=self.identity["run_id"], status="UNUSED")
            if self.fresh:
                require(self.mode == "execute", "unconsumed run ID")
            else:
                _digests(self.current)
                record = dict(self.current)
                mac = record.pop("mac")
                require(hmac.compare_digest(mac, self._mac(record))
                        and all(record[k] == v for k, v in self.identity.items()), "custody binding")
                require(record["status"] == "ACTIVE" if self.mode == "execute" else
                        record["status"] in ("COMPLETE", "TERMINAL_FAILURE", "DISCLOSURE_STAGED"),
                        "consumed attempt")
            return self
        except BaseException:
            os.close(self.fd)
            raise

    def __exit__(self, *exc):
        os.close(self.fd)

    def _mac(self, record):
        return hmac.digest(self.key, canonical(["phase5-custody", record]), "sha256").hex()

    def snapshot(self, ledger):
        status = ("DISCLOSED" if ledger.disclosed else "DISCLOSURE_STAGED" if ledger.staged else
                  "TERMINAL_FAILURE" if ledger.faults else "COMPLETE" if ledger.closed else "ACTIVE")
        record = dict(self.identity, ledger_head_sha256=ledger.head, ledger_seq=ledger.sequence,
                      terminal_fault_count=len(ledger.faults), terminal_faults=ledger.terminal_faults,
                      retry_allowed=ledger.retry_allowed, status=status)
        if ledger.staged:
            record.update(ledger.staged)
        _digests(record)
        return dict(record, mac=self._mac(record))

    def verify(self, ledger):
        require(canonical(self.snapshot(ledger)) == canonical(self.current)
                == canonical(strict(self.path.read_bytes())), "custody head mismatch")

    def advance(self, ledger):
        require(canonical(strict(self.path.read_bytes())) == canonical(self.current), "custody changed")
        record = self.snapshot(ledger)
        require(ledger.sequence == (1 if self.fresh else self.current["ledger_seq"]+1),
                "custody sequence mismatch")
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as out:
            out.write(canonical(record) + b"\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, self.path)
        os.fsync(self.fd)
        self.current, self.fresh = record, False


def _process(pid):
    """A PID alone can be reused. Include the boot and Linux process start tick."""
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                started=int(stat[19]))


def _terminated(identity):
    try:
        return _process(identity["pid"]) != identity
    except ProcessLookupError:
        return True
    except FileNotFoundError:
        # A missing procfs or a hidden process does not establish termination.
        try:
            os.kill(identity["pid"], 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False
    except OSError:
        return False


class Ledger:
    """Authenticate the handle and exact path before any storage operation."""

    def __init__(self, permission, path, *, readonly=False):
        self.mode, release, key, pin = gate.ledger_access(permission, path)
        self.permission, self.path, self.readonly = permission, path, readonly
        self.custody = None
        if self.mode == "dry_run":
            self.key, self.head = b"development-only", pin
        else:
            require(not readonly, "reporting requires fault and disclosure journaling")
            self.custody = CustodyStore(permission)
            self.key, self.head = key, digest(release)
        require(is_sha256(self.head), "ledger binding")
        self.initial_head = self.head
        self.rows, self.pending, self.done, self.faults = {}, {}, set(), []
        self.infrastructure = []
        self.closed = self.disclosed = False
        self.staged = None
        self.sequence = 0

    @property
    def retry_allowed(self):
        return not (self.closed or self.faults or self.staged or self.disclosed)

    @property
    def terminal_faults(self):
        fields = ("event", "reason", "job", "logical_key", "expected_sha256", "actual_sha256")
        return [{k: record[k] for k in fields if k in record} for record in self.faults]

    def __enter__(self):
        gate.ledger_access(self.permission, self.path)
        self.stack = ExitStack()
        try:
            fresh = False
            if self.custody:
                self.stack.enter_context(self.custody)
                fresh = self.custody.fresh
            path = self.path
            require(path.parent.resolve() == path.parent and not path.is_symlink(), "indirect ledger")
            if fresh:
                path.parent.mkdir(mode=0o700)
                sync_directory(path.parent.parent)
            elif self.custody:
                require(path.is_file(), "consumed run ID without local ledger")
            if path.exists():
                require(path.is_file() and path.stat().st_nlink == 1, "invalid ledger file")
            flags = os.O_NOFOLLOW | (os.O_RDONLY if self.readonly else os.O_RDWR | os.O_APPEND)
            if fresh:
                flags |= os.O_CREAT | os.O_EXCL
            elif not self.custody and not self.readonly:
                flags |= os.O_CREAT
            fd = os.open(path, flags, 0o600)
            self.stream = self.stack.enter_context(os.fdopen(fd, "rb" if self.readonly else "r+b"))
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for record, mac in self._chain():
                self._apply(record)
                self.head = mac
                self.sequence += 1
            if fresh:
                sync_directory(path.parent)
                self.append("consume")
            self.verify()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def _chain(self):
        head = self.initial_head
        self.stream.seek(0)
        for line in self.stream:
            require(line.endswith(b"\n"), "torn ledger")
            record = strict(line)
            _digests(record)
            mac = record.pop("mac")
            expected = self._mac(head, record)
            require(is_sha256(mac) and hmac.compare_digest(mac, expected), "broken ledger chain")
            head = mac
            yield record, head

    def verify(self, *, full=False):
        if full:
            head = self.initial_head
            for _, head in self._chain():
                pass
            require(head == self.head, "ledger head mismatch")
        require(os.path.samestat(os.fstat(self.stream.fileno()), self.path.stat())
                and not self.path.is_symlink() and self.stream.tell() == self.path.stat().st_size,
                "ledger replaced or truncated")
        if self.custody:
            self.custody.verify(self)

    def _mac(self, head, data):
        return hmac.digest(self.key, canonical([head, data]), "sha256").hex()

    def _apply(self, record):
        require(not self.disclosed, "already disclosed")
        event = record["event"]
        if event == "consume":
            require(self.custody and not self.sequence, "duplicate run ID")
            return
        if self.staged is not None:
            require(record == dict(self.staged, event="disclosure"), "staged disclosure mismatch")
            self.disclosed = True
            return
        if event == "disclosure_staged":
            require((self.closed or self.faults) and self.mode == "report", "no interim reporting")
            require(set(record) == {"event", "report_sha256", "markdown_sha256"}, "disclosure digests")
            self.staged = {k: record[k] for k in ("report_sha256", "markdown_sha256")}
            return
        require(event != "disclosure", "missing staged disclosure")
        if event in ("reconciliation_fault", "analysis_fault"):
            require(not self.faults and (event != "analysis_fault" or self.closed), "invalid terminal fault")
            self.faults.append(record)
            return
        require(not self.closed, "finalized attempt")
        if event == "complete":
            require(not self.pending and not self.faults, "incomplete attempt")
            self.closed = True
            return
        job = assignment(record["job"])
        gate.check_job(self.permission, job, replay=True)
        if event == "start":
            require(job not in self.pending and job not in self.done and not self.faults, "duplicate job")
            self.pending[job] = record["coordinator"]
            return
        if event == "result":
            block = {}
            for row in record["rows"]:
                key = logical(row)
                require(key[1:5] == job and key not in block, "misassigned or duplicate key")
                if key in self.rows:
                    require(digest(row) == digest(self.rows[key]), "logical key conflict")
                    raise ValueError("duplicate result")
                block[key] = row
            require(job in self.pending and block, "unscheduled result")
            self.rows.update(block)
            self.done.add(job)
        else:
            require(event in ("infrastructure", "failure", "unresolved", "cancelled") and job in self.pending,
                    "invalid attempt")
            if event == "failure":
                self.faults.append(record)
            elif event == "infrastructure":
                require(not self.faults and record["reason"] in ("BrokenProcessPool", "coordinator_terminated"),
                        "unverified infrastructure loss")
                self.infrastructure.append(record)
            elif event == "cancelled":
                require(not self.faults and self.infrastructure
                        and self.infrastructure[-1]["reason"] == "BrokenProcessPool"
                        and assignment(record["pool_loss_job"]) == assignment(self.infrastructure[-1]["job"]),
                        "unverified cancellation")
            else:
                require(self.faults, "unexplained missing outcome")
        del self.pending[job]

    def append(self, event, **fields):
        require(not self.readonly and not self.stream.closed, "read-only ledger")
        if self.mode == "report":
            require(event in ("reconciliation_fault", "analysis_fault", "disclosure_staged", "disclosure"),
                    "report scope")
        elif self.mode == "execute":
            require(event not in ("disclosure_staged", "disclosure", "analysis_fault"), "execution scope")
        if event == "start":
            fields["coordinator"] = _process(os.getpid())
        data = dict(fields, event=event)
        _digests(data)
        mac = self._mac(self.head, data)
        raw = canonical(dict(data, mac=mac)) + b"\n"
        self._apply(data)
        self.stream.write(raw)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.head = mac
        self.sequence += 1
        if self.custody:
            self.custody.advance(self)

    def recover(self):
        self.verify()
        require(self.retry_allowed, "consumed attempt")
        pending = sorted(self.pending)
        if not all(_terminated(self.pending[job]) for job in pending):
            for job in pending:
                self.append("failure", job=job, reason="UnverifiedInterruption")
            raise RuntimeError("Unverified interruption. Attempt on hold")
        for job in pending:
            self.append("infrastructure", job=job, reason="coordinator_terminated")
