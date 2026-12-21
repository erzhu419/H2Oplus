"""Single-writer, append-only, authenticated JSONL transactions per policy assignment."""

import fcntl
import hmac
import os

from .provenance import canonical, digest, require, strict


def logical(row):
    role, d, c, a, s, engine, donor = row["key"]
    require(type(d) is int and (s is None or type(s) is int)
            and (donor is None or type(donor) is int)
            and tuple(map(type, c)) == (int, str, float, float), "logical types")
    return role, d, tuple(c), a, s, engine, donor


def assignment(job):
    d, cell, arm, fit = job
    return d, tuple(cell), arm, fit


class Ledger:
    """Lock through replay and dispatch. Every start is durable before submitting work."""

    def __init__(self, path, binding, key, readonly=False):
        self.stream = path.open("rb" if readonly else "a+b")
        self.key, self.head = key, binding
        self.rows, self.pending, self.done, self.faults = {}, set(), set(), []
        self.readonly = readonly
        self.closed = False

    def __enter__(self):
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.stream.seek(0)
            for line in self.stream:
                require(line.endswith(b"\n"), "torn ledger")
                record = strict(line)
                mac = record.pop("mac")
                require(hmac.compare_digest(mac, self._mac(record)), "broken ledger chain")
                self._apply(record)
                self.head = mac
            return self
        except BaseException:
            self.stream.close()
            raise

    def __exit__(self, *exc):
        self.stream.close()

    def _mac(self, data):
        return hmac.digest(self.key, canonical([self.head, data]), "sha256").hex()

    def _apply(self, record):
        require(not self.closed, "finalized attempt")
        event = record["event"]
        if event == "complete":
            require(not self.pending and not self.faults, "incomplete attempt")
            self.closed = True
            return
        job = assignment(record["job"])
        if event == "start":
            require(job not in self.pending and job not in self.done and not self.faults, "duplicate job")
            self.pending.add(job)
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
            require(event in ("infrastructure", "failure") and job in self.pending, "invalid attempt")
            if event == "failure":
                self.faults.append(record)
        self.pending.remove(job)

    def append(self, event, **fields):
        require(not self.readonly, "read-only ledger")
        data = dict(fields, event=event)
        mac = self._mac(data)
        raw = canonical(dict(data, mac=mac)) + b"\n"
        self._apply(data)
        self.stream.write(raw)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.head = mac

    def recover(self):
        require(not self.closed and not self.faults, "consumed attempt")
        for job in sorted(self.pending):
            self.append("infrastructure", job=job, reason="interrupted coordinator")
