from transformers import AutoTokenizer


def tokenizer(model_path):
    result = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    assert result.pad_token_id is not None and result.eos_token_id is not None
    return result


def pack(row, tok):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=True, add_generation_prompt=True
    )
    responses = [
        tok.encode(row[k], add_special_tokens=False) + [tok.eos_token_id]
        for k in ["response_a", "response_b"]
    ]
    assert prefix and all((len(r) > 1 for r in responses))
    return {
        "id": row["id"],
        "prompt_hash": row["prompt_hash"],
        "prefix_length": len(prefix),
        "input_ids": [prefix + response for response in responses],
    }
