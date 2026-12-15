from collections import defaultdict

import numpy as np
import torch

from .logits import pair_logp


def evaluate(model, items, references, pad_id):
    model.eval()
    scores = []
    with torch.no_grad():
        for item, ref in zip(items, references):
            lp = pair_logp(model, item, pad_id)
            scores.append(float(0.1 * (lp[0] - lp[1] - float(ref[0] - ref[1]))))
            if len(scores) % 32 == 0:
                torch.cuda.empty_cache()
    score = np.array(scores)
    target = np.array([r["target_soft"] for r in items])
    probability = torch.sigmoid(torch.tensor(score)).numpy()
    ce = np.logaddexp(0.0, score) - target * score
    brier = (probability - target) ** 2
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item["prompt_hash"]].append(i)
    metrics = {
        "development_soft_ce": float(np.mean([ce[ix].mean() for ix in groups.values()])),
        "development_consensus_mse": float(
            np.mean([brier[ix].mean() for ix in groups.values()])
        ),
        "development_pairs": len(items),
        "development_prompts": len(groups),
    }
    return (metrics, score, probability)
