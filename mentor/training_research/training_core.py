"""Shared full-answer packing and LoRA log-probabilities for actual preference training."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
from text_inputs import BASE, MODEL, tokenizer, pack

def load_policy(seed, checkpointing=False):
    assert torch.cuda.is_available(), 'CUDA probe required before model training.'
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True,
        torch_dtype=dtype, device_map={'': 'cuda:0'}, low_cpu_mem_usage=True,
        attn_implementation='sdpa', use_safetensors=True)
    model.config.use_cache = False
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0., bias='none',
                        target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM')
    model = get_peft_model(model, config)
    if checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) > 0
    return model, dtype

def batch_inputs(item, pad_id, device):
    length = max(map(len, item['input_ids']))
    ids = torch.full((2, length), pad_id, dtype=torch.long, device=device)
    attention = torch.zeros_like(ids)
    for i, values in enumerate(item['input_ids']):
        ids[i, :len(values)] = torch.tensor(values, device=device)
        attention[i, :len(values)] = 1
    positions = torch.arange(1, length, device=device)
    mask = (positions[None] >= item['prefix_length']) & attention[:, 1:].bool()
    assert mask.sum() == sum(len(v) - item['prefix_length'] for v in item['input_ids'])
    return ids, attention, mask

def _token_logp(values, targets):
    values = values.float()
    return values.gather(-1, targets[:, None]).squeeze(-1) - values.logsumexp(-1)

def _head_token_logp(hidden, weight, targets):
    return _token_logp(F.linear(hidden, weight), targets)

def sum_response_logp(logits, ids, response_mask):
    totals = []
    for i in range(len(ids)):
        total = logits.new_zeros((), dtype=torch.float32)
        for start in range(0, ids.shape[1] - 1, 32):
            stop = min(start + 32, ids.shape[1] - 1)
            values, targets = logits[i, start:stop], ids[i, start+1:stop+1]
            # Recompute only FP32 loss blocks; never retain a full-vocabulary FP32 sequence.
            scores = checkpoint(_token_logp, values, targets, use_reentrant=False) if values.requires_grad else _token_logp(values, targets)
            total = total + (scores * response_mask[i, start:stop]).sum()
        totals.append(total)
    return torch.stack(totals)

def pair_logp(model, item, pad_id):
    ids, attention, mask = batch_inputs(item, pad_id, 'cuda:0')
    base = model.get_base_model()
    assert base.config.model_type == 'qwen2'
    assert not base.lm_head.weight.requires_grad
    hidden = base.model(input_ids=ids, attention_mask=attention, use_cache=False,
                        return_dict=True).last_hidden_state
    totals = []
    for i, values in enumerate(item['input_ids']):
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(item['prefix_length'] - 1, len(values) - 1, 32):
            stop = min(start + 32, len(values) - 1)
            block, targets = hidden[i, start:stop], ids[i, start+1:stop+1]
            # The frozen LM head is recomputed per block, avoiding a full logits-gradient tensor.
            scores = checkpoint(_head_token_logp, block, base.lm_head.weight, targets, use_reentrant=False) if block.requires_grad else _head_token_logp(block, base.lm_head.weight, targets)
            total = total + scores.sum()
        totals.append(total)
    return torch.stack(totals)

def check_packing_math():
    item = {'input_ids': [[1, 2, 0, 1], [1, 2, 2]], 'prefix_length': 2}
    ids, attention, mask = batch_inputs(item, 0, 'cpu')
    logits = torch.zeros(2, 4, 3, requires_grad=True)
    value = sum_response_logp(logits, ids, mask)
    assert torch.allclose(value, -torch.tensor([2., 1.]) * np.log(3))
    value.sum().backward()
    assert torch.all(logits.grad[:, 0] == 0) and torch.all(logits.grad[1, 2:] == 0)
    assert mask.tolist() == [[False, True, True], [False, True, False]]
    assert torch.all(attention[1] == torch.tensor([1, 1, 1, 0]))
    generator = torch.Generator().manual_seed(20261201)
    a = torch.randn(2, 70, 11, generator=generator, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    targets = torch.randint(11, (2, 70), generator=generator)
    keep = torch.arange(69)[None].expand(2, -1) >= 3
    keep[1, 60:] = False
    blocked = sum_response_logp(a, targets, keep)
    explicit = (b[:, :-1].log_softmax(-1).gather(-1, targets[:, 1:, None]).squeeze(-1) * keep).sum(-1)
    assert torch.allclose(blocked, explicit, atol=2e-5)
    blocked.sum().backward(); explicit.sum().backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-6)
    h = torch.randn(70, 4, generator=generator, requires_grad=True)
    h2 = h.detach().clone().requires_grad_()
    weight = torch.randn(11, 4, generator=generator)
    target = torch.randint(11, (70,), generator=generator)
    blocked = torch.cat([checkpoint(_head_token_logp, h[j:j+32], weight, target[j:j+32], use_reentrant=False)
                         for j in range(0, 70, 32)])
    explicit = F.linear(h2, weight).log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)
    assert torch.allclose(blocked, explicit, atol=1e-5)
    blocked.sum().backward(); explicit.sum().backward()
    assert torch.allclose(h.grad, h2.grad, atol=2e-6)
