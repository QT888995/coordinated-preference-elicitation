import gc

import numpy as np
import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from elicitation.paths import seed_for, sha

from .logits import pair_logp
from .model import load_policy
from .text import tokenizer


def predict(model_path, items, seed, adapter=None, reference=None):
    model, _ = load_policy(model_path, seed_for(seed))
    tok = tokenizer(model_path)
    if adapter:
        path, digest = adapter
        if sha(path) != digest:
            raise ValueError("Adapter checksum mismatch")
        set_peft_model_state_dict(model, load_file(str(path)))
        assert reference is not None and reference.shape == (len(items), 2)
    model.eval()
    logps = np.zeros((len(items), 2), dtype=np.float32)
    scores = np.zeros(len(items), dtype=np.float64)
    with torch.no_grad():
        for i, item in enumerate(items):
            lp = pair_logp(model, item, tok.pad_token_id)
            assert torch.isfinite(lp).all()
            logps[i] = lp.cpu().numpy()
            if reference is not None:
                scores[i] = float(
                    0.1 * (lp[0] - lp[1] - float(reference[i, 0] - reference[i, 1]))
                )
            if (i + 1) % 16 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    return (logps, scores)
