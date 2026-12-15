import hashlib
import json
from fractions import Fraction as F

import numpy as np

from elicitation.paths import OUTPUT as BASE
from elicitation.paths import PANELS, write

from .counts import compositions, states
from .rankings import matched_panels
from .sampling import full_lift


def select_law(m, r, fee="unit", limit="common"):
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (BASE / "results/panel_frontiers").glob(
            f"*/m{m:02d}_r{r}_{fee}_{limit}_b*.json"
        )
    ]
    rows = [row for row in rows if row["status"] == "optimal"]
    assert rows
    return min(rows, key=lambda row: (F(row["value"]), row["capacity_budget"], row["case"]))


def main():
    assert json.loads(
        (BASE / "results/panel_frontier_summary.json").read_text(encoding="utf-8")
    )["passed"]
    complete, audit = matched_panels()
    write(BASE / "results/taste_raw_audit.json", audit)
    reference_path = PANELS / "inputs/all_brief_weight_budget_results.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    lookup = {(r["canonical"], r["weight_id"], r["r"], r["method"]): r for r in reference}
    assert len(reference) == 84090
    records = []
    checks = []
    laws = {}
    for track, briefs in complete.items():
        m = len(briefs[0])
        nums = list(compositions(4, m))
        den = [4] * len(nums)
        if m == 5:
            nums.append((1,) * 5)
            den.append(5)
        nums = np.array(nums, dtype=np.int64)
        den = np.array(den, dtype=np.int64)
        assert len(nums) == (71 if m == 5 else 35)
        for r in range(1, 6):
            law = select_law(m, r)
            laws[f"m{m}_r{r}"] = law["case"]
            routes, exact_ps = full_lift(law)
            ps = np.array(list(map(float, exact_ps)))
            action_list = states(5, m, r)[0]
            incidence = np.array(
                [[int(v in a) for v in range(5)] for a in action_list], dtype=np.int64
            )
            for brief in briefs:
                values = np.array([task["borda3"] for task in brief], dtype=np.int64)
                action_scores = np.einsum("kv,tvd->tkd", incidence, values)
                observations = action_scores[np.arange(m)[None, :], routes]
                sample = np.einsum("ntd,wt->nwd", observations, nums, optimize=True)
                full = nums @ values.sum(1)
                fullmax = full.max(1)
                chosen = np.argmax(sample, axis=2)
                selected = full[np.arange(len(nums))[None, :], chosen]
                regret = (fullmax[None, :] - selected) / (15 * den[None, :])
                is_best = selected == fullmax[None, :]
                centered = values / 3 - values.mean(1)[:, None, :] / 3
                local_cov = np.einsum("tvd,tve->tde", centered, centered) / 5 * F(5 - r, 4 * r)
                local_cov = np.asarray(local_cov, dtype=float)
                risk = (
                    np.einsum(
                        "wt,td->w",
                        (nums / den[:, None]) ** 2,
                        np.diagonal(local_cov, axis1=1, axis2=2),
                    )
                    / 4
                )
                flat = observations.reshape(len(routes), -1) / (3 * r)
                mu = values.mean(1).reshape(-1) / 3
                actual_mu = ps @ flat
                actual_cov = flat.T * ps @ flat - np.outer(actual_mu, actual_mu)
                expected_cov = np.zeros_like(actual_cov)
                for t in range(m):
                    expected_cov[t * 4 : (t + 1) * 4, t * 4 : (t + 1) * 4] = local_cov[t]
                err = max(
                    float(abs(actual_mu - mu).max()),
                    float(abs(actual_cov - expected_cov).max()),
                )
                assert err < 5e-12, (track, r, brief[0]["canonical"], err)
                checks.append(err)
                for wi in range(len(nums)):
                    independent = lookup[brief[0]["canonical"], wi, r, "independent"]
                    assert abs(risk[wi] - independent["linear_score_mse"]) < 5e-12
                    records.append(
                        {
                            "track": track,
                            "canonical": brief[0]["canonical"],
                            "weight_id": wi,
                            "r": r,
                            "query_budget": m * r,
                            "method": "identity_count_lp",
                            "law": law["case"],
                            "expected_regret": float(ps @ regret[:, wi]),
                            "probability_full_panel_optimal": float(ps @ is_best[:, wi]),
                            "linear_score_mse": float(risk[wi]),
                            "expected_active": law["expected_active"],
                            "hard_capacity": law["hard_capacity"],
                        }
                    )
            print(
                json.dumps(
                    {
                        "track": track,
                        "r": r,
                        "outcome_rows": len(records),
                        "exact_lift_routes": len(routes),
                    }
                ),
                flush=True,
            )
    assert len(records) == 42045
    write(BASE / "results/public_panel_outcomes.json", records)
    summary = []
    for track in complete:
        for r in range(1, 6):
            new = [row for row in records if row["track"] == track and row["r"] == r]
            for method, rr in [("identity_count_lp", new)]:
                delta = [
                    row["expected_regret"]
                    - lookup[row["canonical"], row["weight_id"], r, "independent"][
                        "expected_regret"
                    ]
                    for row in rr
                ]
                summary.append(
                    {
                        "track": track,
                        "r": r,
                        "method": method,
                        "panels": len(complete[track]),
                        "weights": 71 if track == "aesthetics" else 35,
                        "mean_regret": float(np.mean([row["expected_regret"] for row in rr])),
                        "mean_score_mse": float(
                            np.mean([row["linear_score_mse"] for row in rr])
                        ),
                        "regret_lower_equal_higher": [
                            sum((d < -1e-12 for d in delta)),
                            sum((abs(d) <= 1e-12 for d in delta)),
                            sum((d > 1e-12 for d in delta)),
                        ],
                    }
                )
    write(
        BASE / "results/public_panel_replay_check.json",
        {
            "passed": True,
            "outcomes": len(records),
            "baseline_outcomes": len(reference),
            "full_covariance_checks": len(checks),
            "maximum_covariance_error": max(checks),
            "representative_laws_fixed_before_scores": laws,
            "all_panels_weights_and_query_budgets_retained": True,
            "summary": summary,
            "baseline_outcome_source_sha256": hashlib.sha256(
                reference_path.read_bytes()
            ).hexdigest(),
        },
    )
