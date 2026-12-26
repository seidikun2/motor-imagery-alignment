"""Private, content-addressed visit cache. Store arrays without pickle."""

import hashlib
import json
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from mi_alignment import checkpoints

from .features import Visit, prepare


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def software(foundation):
    module = Path(__file__).resolve().parent
    other = foundation / "src" / "motor_imagery"
    import mi_alignment

    base = Path(mi_alignment.__file__).resolve().parent
    core = sorted(p for p in base.rglob("*.py") if "comparison" not in p.parts)
    code = [sha(p) for p in [*core, *sorted(module.glob("*.py"))]]
    if other.is_dir():
        code.extend(sha(p) for p in sorted(other.rglob("*.py")))
    return checkpoints.software_hash(checkpoints.digest(code))


def _read(path, token):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    meta = json.loads(str(data.pop("meta")))
    if meta.pop("token") != token:
        raise ValueError("Cache identity mismatch")
    features = {key[2:]: data.pop(key) for key in list(data) if key.startswith("x_")}
    return Visit(**meta, **data, x=features)


def visit(folder, version, key, paths, load):
    """Fingerprint input payloads, software, visit identity and trial selections."""
    token = checkpoints.digest([version, key, [sha(p) for p in paths]])
    path = folder / (token + ".npz")
    if path.exists():
        try:
            v = _read(path, token)
            return v, v.qc
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            EOFError,
            BadZipFile,
            zlib.error,
        ):
            pass
    d = load()
    v, qc = prepare(key[1], key[2], d)
    qc["input_token"] = token
    qc["fingerprint"] = hashlib.sha256(np.ascontiguousarray(d["eeg"])).hexdigest()
    qc["reference_trials"] = int(v.markers.get("reference_trials", 0)) if v else 0
    if "repair" in d:
        qc["donor_ok"] = qc["report_known"]
        qc["missing_reference"] = int(qc["reference_trials"] == 0)
    if not v or d.get("missing_reference"):
        return v, qc
    arrays = {k: a for k, a in vars(v).items() if isinstance(a, np.ndarray)}
    meta = {k: a for k, a in vars(v).items() if k not in arrays and k != "x"}
    arrays.update({"x_" + k: a for k, a in v.x.items()})
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        np.savez_compressed(f, meta=json.dumps(dict(meta, token=token)), **arrays)
    Path(f.name).replace(path)
    return v, qc
