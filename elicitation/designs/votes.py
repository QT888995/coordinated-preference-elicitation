import hashlib

LEVELS = {
    "B-is-clearly-better": 0.0,
    "B-is-slightly-better": 0.25,
    "Tie": 0.5,
    "A-is-slightly-better": 0.75,
    "A-is-clearly-better": 1.0,
}


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()


def complete_votes(raw, people=None):
    records = [r for role in ["expert", "normal"] for r in raw["groups"][role]]
    if people is None:
        people = [r["evaluator"] for r in records]
    by_id = {r["evaluator"]: r for r in records}
    assert len(by_id) == len(people) == 4 and set(by_id) == set(people)
    return [LEVELS[by_id[p]["overall_pref"]] for p in people]


def select(rows, prefix):
    per_prompt = {}
    for row in rows:
        ph = row["prompt_hash"]
        if ph not in per_prompt or key("T7:pair:" + row["id"]) < key(
            "T7:pair:" + per_prompt[ph]["id"]
        ):
            per_prompt[ph] = row
    return [
        per_prompt[p]
        for p in sorted(per_prompt, key=lambda p: key("T7:" + prefix + ":" + p))[:512]
    ]
