import json
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from elicitation.paths import OUTPUT as BASE


def run(c, ae, b, au=None, bu=None):
    ae = np.array(ae, dtype=float)
    bb = np.array(b, dtype=float)
    se = np.maximum(1, np.maximum(np.max(abs(ae), axis=1), abs(bb)))
    if au is not None:
        au = np.array(au, dtype=float)
        ub = np.array(bu, dtype=float)
        su = np.maximum(1, np.maximum(np.max(abs(au), axis=1), abs(ub)))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options.*", category=OptimizeWarning
        )
        args = dict(
            c=np.array(c, dtype=float),
            A_eq=ae / se[:, None],
            b_eq=bb / se,
            A_ub=None if au is None else au / su[:, None],
            b_ub=None if au is None else ub / su,
            bounds=(0, None),
            method="highs",
            options={
                "time_limit": 60,
                "threads": 1,
                "primal_feasibility_tolerance": 1e-09,
                "dual_feasibility_tolerance": 1e-09,
            },
        )
        result = linprog(**args)
        if result.status == 4:
            original = result.message
            args["options"]["presolve"] = False
            result = linprog(**args)
            (BASE / "logs").mkdir(exist_ok=True, parents=True)
            path = BASE / "logs/SOLVER_RETRIES.json"
            history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            history.append(
                {
                    "columns": len(c),
                    "initial_message": original,
                    "retry_status": result.status,
                    "retry_message": result.message,
                    "change": "same scaled model without presolve; tolerances unchanged",
                }
            )
            path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    if result.success:
        result.eqlin.marginals /= se
        if au is not None:
            result.ineqlin.marginals /= su
    return result
