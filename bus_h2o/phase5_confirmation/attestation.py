"""Local integrity signature only. No preparation key can grant execution authority."""

import base64
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .provenance import (ART, DIAG, MANIFEST, MANIFEST_PIN, PACKAGE, PIN, canonical, digest,
                         file_sha, require, runtime, sources, strict)

OPENSSL = "/usr/bin/openssl"
RECEIPT = DIAG / "preparation.json"
EXECUTION_ANNEX_PIN = "9f8bc3af1f823b62fdbc1b7bb746e17d089bff723d284efe5a884d1584b79e8d"


def attest(path, payload):
    """Create a one-use, local preparation key and discard it immediately after signing."""
    with TemporaryDirectory(dir=ART) as directory:
        key = str(Path(directory) / "private.pem")
        subprocess.run([OPENSSL, "genpkey", "-algorithm", "EC", "-pkeyopt",
                        "ec_paramgen_curve:P-256", "-out", key], check=True)
        public = subprocess.check_output([OPENSSL, "pkey", "-in", key, "-pubout"])
        signature = subprocess.check_output([OPENSSL, "dgst", "-sha256", "-sign", key],
                                            input=canonical(payload))
    with path.open("xb") as stream:
        stream.write(canonical(dict(payload=payload, public=public.decode(),
                                    signature=base64.b64encode(signature).decode())) + b"\n")
    path.chmod(0o444)


def verify(path):
    record = strict(path.read_bytes())
    with TemporaryDirectory(dir=ART) as directory:
        pub, sig = Path(directory)/"key.pem", Path(directory)/"signature"
        pub.write_text(record["public"])
        sig.write_bytes(base64.b64decode(record["signature"], validate=True))
        process = subprocess.run([OPENSSL, "dgst", "-sha256", "-verify", str(pub), "-signature",
                                  str(sig)], input=canonical(record["payload"]), capture_output=True)
        require(process.returncode == 0, "invalid preparation signature")
    return record["payload"]


def preparation():
    """Bind the executing code and environment separately from the frozen training record."""
    require(file_sha(MANIFEST) == MANIFEST_PIN, "frozen manifest lineage")
    runner, environment = sources(PACKAGE), runtime()
    return dict(purpose="preparation only", contract_sha256=PIN, manifest_sha256=MANIFEST_PIN,
                execution_annex_sha256=EXECUTION_ANNEX_PIN,
                runner_sources=runner, runner_sha256=digest(runner),
                runtime=environment, runtime_sha256=digest(environment),
                report_sha256=file_sha(DIAG / "prospective_training_report.md"))
