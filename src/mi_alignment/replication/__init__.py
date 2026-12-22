"""Cross-dataset replication. The original Stieger analyses stay independent."""

import hashlib
from pathlib import Path

from .. import checkpoints
from ..report import provenance

PROTOCOL = "replication-1"


def software():
    # Keep historical Stieger fingerprints valid. This package has its own digest.
    info = provenance()
    digest = hashlib.sha256()
    compute = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        if path.stem in ("analysis", "readers", "__init__"):
            compute.update(path.read_bytes())
    info["replication_sha256"] = digest.hexdigest()
    return info, checkpoints.software_hash(
        [PROTOCOL, info["code_sha256"], compute.hexdigest()]
    )


def input_token(version, site, person, files):
    if isinstance(files, dict):
        files = [p for day in sorted(files) for p in files[day]]
    records = []
    for path in files:
        stat = path.stat()
        records.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    return checkpoints.digest([version, site, person, records])
