# First-round implementation choices

Written before the p=5 application-grid outcomes. The p=3 sampler smoke check has already run. It tests code and is not a selected application result.

The public model-choice replay uses one preselected new law for each (m,r)=(4/5,1,...,5): unit fees, the common tight personal limit defined in the protocol, minimum feasible expected fee across B, then the smaller hard budget, then the deterministic LP output under lexicographic state enumeration. It is not selected using ranking scores, regret or observed collection realizations. All heterogeneous-fee/personal-limit resource cells are still run and retained; their score covariance follows the same exact count conditions. Full nonlinear regret enumeration is confined to these ten fixed representative laws, with all original panels and weights retained.

The first resource registry has 630 noncensus cells and 180 census reference cells (three fee vectors, three limit vectors and five capacities). Both fee orderings and all infeasible cells remain. The five-person task-level choices form an action alphabet; task-only permutation does not relabel workers. General r uses all subset-type counts. The bound of 200,000 enumerated count states is an engineering guard outside the registered grid, not a claim that larger panel designs are impossible.

LP wall clock is not reported as performance evidence. Incidental solver time-limit protection is retained. Source and helper failures, if any, are kept in logs; an engineering failure does not become a scientific infeasibility conclusion.
