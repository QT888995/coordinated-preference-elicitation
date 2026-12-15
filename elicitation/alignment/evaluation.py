import numpy as np

from elicitation.paths import DATA, OUTPUT, checked_json, load_json, write

from .bootstrap import paired_contrast
from .metrics import losses, transformed

SOURCE = DATA / "alignment"


def evaluate_split(group, split, models, expected):
    summaries = {}
    grouped = {}
    with np.load(
        SOURCE / (group + "_results") / (split + "_losses.npz"), allow_pickle=False
    ) as saved:
        ids, targets = (saved["ids"], saved["targets"])
        assert len(np.unique(ids)) == len(ids) == (505 if split == "multipref" else 176)
        assert np.all((targets >= 0) & (targets <= 1))
        for row in expected["individuals"]:
            if row["split"] != split:
                continue
            name = row["name"]
            cal = row["calibrated"]
            key = f"{name}__cal{cal}"
            reference = tuple((saved[key + "__" + loss] for loss in ("ce", "mse")))
            if name in models:
                folder = (
                    "compact_predictions"
                    if name.startswith("ordinal_median_compact3_")
                    else "evaluation_predictions"
                )
                with np.load(SOURCE / folder / (name + ".npz"), allow_pickle=False) as archive:
                    mask = archive["splits"] == split
                    np.testing.assert_array_equal(archive["ids"][mask], ids)
                    score = archive["scores"][mask].astype(float)
                if cal:
                    score = transformed(score, models[name]["calibration"])
                pair = losses(score, targets)
                np.testing.assert_allclose(pair, reference, atol=1e-12, rtol=0)
            else:
                assert name in {"constant", "base_lm_sum", "base_lm_mean"}
                pair = reference
            if cal:
                grouped.setdefault(row["method"], []).append(pair)
            summary = [float(x.mean()) for x in pair]
            np.testing.assert_allclose(
                summary, [row["soft_consensus_ce"], row["consensus_mse"]], rtol=0, atol=1e-12
            )
            summaries[key] = summary
    averaged = {method: np.mean(pairs, axis=0) for method, pairs in grouped.items()}
    comparisons = []
    for ref in expected["contrasts"]:
        if ref["split"] != split:
            continue
        a, b = (ref["baseline"], ref["candidate"])
        stats = paired_contrast(
            averaged[a], averaged[b], ref["bootstrap_seed"], split, group == "evaluation"
        )
        for k, v in stats.items():
            np.testing.assert_allclose(v, ref[k], rtol=0, atol=1e-12)
        comparisons.append(dict(baseline=a, candidate=b, **stats))
    return {"scores": summaries, "contrasts": comparisons}


def run():
    models = checked_json(SOURCE / "calibration.json")["models"]
    for group in ("evaluation", "compact"):
        expected = load_json(SOURCE / (group + "_results") / "result.json")
        for split in ("multipref", "helpsteer"):
            result = evaluate_split(group, split, models, expected)
            write(OUTPUT / f"{group}_{split}.json", result)
            print(group, split, len(result["scores"]), len(result["contrasts"]))
