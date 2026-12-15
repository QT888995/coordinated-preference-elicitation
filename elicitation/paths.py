import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ELICITATION_DATA", ROOT / "data")).resolve()
PANELS = DATA / "panels"
NETWORKS = DATA / "networks"
OUTPUT = Path(os.environ.get("ELICITATION_OUTPUT", ROOT / "runs")).resolve()


def seed_for(index):
    if not 1 <= index <= 22:
        raise ValueError("Unknown seed index")
    return 20_261_200 + index


def case_file(folder, key):
    return folder / "_".join(key.split("_", 2)[:2]) / (key + ".json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def checked_json(file):
    manifest = load_json(DATA / "checksums.json")
    if sha(file) != manifest[file.relative_to(DATA).as_posix()]:
        raise ValueError(f"Invalid data file {file}")
    return load_json(file)


def verify_data():
    manifest = load_json(DATA / "checksums.json")
    for name, digest in manifest.items():
        path = (DATA / name).resolve()
        if not path.is_relative_to(DATA) or sha(path) != digest:
            raise ValueError(f"Input mismatch: {name}")
    print(json.dumps({"verified": len(manifest)}))
