# Exact certificate units

`panel_design.optimize` uses four integer subunits per normal activation-cost unit. Its equality/inequality dual vectors and raw dual slacks certify four times the displayed `value`; `value`, `expected_fee` and premium scenario outputs are converted back to normal units. Probabilities, count moments and Farkas infeasibility certificates are exact fractions. `symmetric_workload_baseline` passes rational normal-unit costs directly, so that baseline's dual vectors certify its displayed value without the factor four. This convention changes no objective or comparison and is used by the independent checker.

Time values returned internally by the reused numerical helper are removed from new result records. They are not a measured performance experiment. The full resource certificate grid is independently reconstructed in `independent_checks/EJOR_CERTIFICATES_INDEPENDENT_CHECK.json`.
