import json

import numpy as np

from elicitation.paths import DATA, checked_json, load_json, sha

SOURCE = DATA / "alignment"
METHODS = (
    "ordinal_mean_full4",
    "ordinal_median_full4",
    "ordinal_median_ind3",
    "ordinal_median_graph3",
    "ordinal_median_compact3",
)


def read_design(method, seed):
    if method not in METHODS or seed not in (1, 2):
        raise ValueError("Invalid training design")
    path = SOURCE / "designs" / f"{method}_seed{seed}.json"
    digest = sha(path)
    checksums = load_json(DATA / "checksums.json")
    if digest != checksums[path.relative_to(DATA).as_posix()]:
        raise ValueError("Assignment checksum mismatch")
    design = load_json(path)
    assert (
        design["method"] == method and design["seed"] == seed and (design["batch_size"] == 32)
    )
    assert len(design["order"]) == len(set(design["order"])) == len(design["targets"]) == 1024
    assert all((0 <= y <= 1 for y in design["targets"]))
    specs = checked_json(SOURCE / "training.json")
    key = "compact" if method == "ordinal_median_compact3" else "standard"
    assert specs["assignment_protocol_sha256"][key] == design["protocol_sha256"]
    return (design, digest)


def training_inputs(folder, model, method, seed):
    design, digest = read_design(method, seed)
    recipe = checked_json(SOURCE / "inputs.json")
    weights = recipe["model_sha256"]
    if sha(model / "model.safetensors") != weights:
        raise ValueError("Unexpected model weights")
    checks = recipe["files_sha256"]
    for name in [
        "tokens/train.jsonl",
        "tokens/development.jsonl",
        "tokens/manifest.json",
        "features/references.npz",
        "features/reference_receipt.json",
        "REFERENCE_SOURCE_PROTOCOL.md",
    ]:
        if sha(folder / name) != checks[name]:
            raise ValueError(name)
    source = load_json(folder / "tokens/manifest.json")
    receipt = load_json(folder / "features/reference_receipt.json")
    assert (
        receipt["passed"]
        and checks["tokens/manifest.json"]
        == receipt["token_manifest_sha256"]
        == design["token_manifest_sha256"]
    )
    assert checks["REFERENCE_SOURCE_PROTOCOL.md"] == receipt["protocol_sha256"]
    rows = {}
    with np.load(folder / "features/references.npz", allow_pickle=False) as archive:
        reference = {k: archive[k] for k in archive.files}
    for name, count in [("train", 1024), ("development", 256)]:
        assert checks[f"tokens/{name}.jsonl"] == source["files_sha256"][name]
        with (folder / "tokens" / (name + ".jsonl")).open(encoding="utf-8") as stream:
            rows[name] = [json.loads(line) for line in stream]
        assert (
            len(rows[name]) == count
            and [r["id"] for r in rows[name]] == reference[name + "_ids"].tolist()
        )
    assert set(design["order"]) == set(reference["train_ids"].tolist())
    return (source, receipt, rows["train"], rows["development"], reference, design, digest)
