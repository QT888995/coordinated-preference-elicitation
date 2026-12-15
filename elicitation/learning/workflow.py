import numpy as np

from elicitation.paths import DATA, OUTPUT, load_json

from . import logistic, ridge


def run():
    ridge.main()
    logistic.main()
    actual = load_json(OUTPUT / "results/linear_head/ALL_COLLECT_AND_FIT_RUNS.json")
    expected = load_json(DATA / "learning/collections.json")
    assert len(actual) == len(expected) == 200
    for a, b in zip(actual, expected):
        for k in (
            "method",
            "seed",
            "r",
            "query_budget",
            "observed",
            "session_contact_events",
            "sequence_realized_peak",
        ):
            assert a[k] == b[k], k
        for head, metrics in a["fits"].items():
            for split, x in metrics.items():
                np.testing.assert_allclose(x, b["fits"][head][split], atol=1e-12, rtol=0)
    actual = load_json(OUTPUT / "results/LOGISTIC_VALIDATION.json")["rows"]
    expected = load_json(DATA / "learning/logistic_validation.json")["rows"]
    assert len(actual) == len(expected) == 400
    for a, b in zip(actual, expected):
        for k in ("method", "seed", "r", "model"):
            assert a[k] == b[k], k
        for split, metrics in a["losses"].items():
            for key, x in metrics.items():
                np.testing.assert_allclose(x, b["losses"][split][key], atol=1e-10, rtol=0)
    print("Matched 200 collections, 400 linear fits and 400 logistic fits")
