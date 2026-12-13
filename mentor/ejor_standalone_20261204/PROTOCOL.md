# EJOR standalone panel-design protocol — first round

Registered before the new LP and public-panel outcomes. Earlier public-panel and graph outcomes have already been observed. This is a transparent development study and fixed public-data replay, not a new sealed confirmation. No performance measurements are authorized in this round.

## Decision and quality target

A fixed professional cohort has p=5 named reviewers and m eligible tasks. One paid response is a complete four-model ranking bundle. Each task queries a uniform r-subset of this cohort. Fixed criterion weights and the complete-cohort Borda vectors define the score target. Query collection is designed before reading responses. Activation fees and individual workload limits are scenario inputs attached to named reviewers, never learned from opinions.

The reference independently chooses one of K=choose(p,r) subsets per task. The design keeps the complete one-task subset distribution and every two-task subset distribution equal to this reference. Thus it preserves the mean and covariance of any fixed local collection statistic. The Borda sample average is unbiased for the full-cohort score; nonlinear model selection regret is evaluated separately.

## New method and theorem to validate

For each possible queried subset a, let n_a count the tasks assigned that subset. Enumerate nonnegative integer vectors summing to m, retaining reviewer identities through workload W_v=sum_{a containing v} n_a. Impose E[n_a]=m/K, E[n_a(n_a-1)]=m(m-1)/K^2, and E[n_a n_b]=m(m-1)/K^2 for a!=b. Given n, uniformly permute its multiset of subset types across the tasks. Prove that these conditions are equivalent to task-symmetric reference margins, and that task symmetrization loses no optimum for costs and constraints depending on the workload/count state. Do not permute heterogeneous reviewer labels. For r=1 this is the labeled workload-count LP; for r=p-1 it is the omission-count LP. For other r the complete subset counts, not W alone, carry the required overlap information. This uses standard finite-exchangeability/symmetric-LP reasoning; no priority claim is assumed.

## Fixed resource registry

Use p=5. For r=1: m in {4,5,6,8,10,16,32}. For r=4: m in {5,10,32}. For r=2,3: m in {4,5}. Include r=5 census references for m in {4,5,10,32}. Do not enlarge this grid after seeing outcomes.

Reviewer order is the sorted public evaluator ID in each TASTE cohort. Three activation-fee vectors in that order are (1,1,1,1,1), (1/2,1,1,2,4), and (4,2,1,1,1/2). They are scenarios in regular activation-cost units. Three personal-limit vectors are: unrestricted (m,...,m); common tight limit L0=ceil(m*r/p+1-r/p); and identity-specific (L0,L0,m,m,m). Hard participation budgets B=1,...,5. These are all settings, including infeasible cells, unchanged/tied cells and unfavorable comparisons. LP inputs use exact integer moment columns and rational right-hand sides. Recover rational primal/dual or infeasibility certificates where supported by the existing exactifier; retain any numerical-only cell explicitly instead of inventing an exact certificate.

Baselines: independent uniform-subset selection, the previous fixed subset laws for m=4/5, and the strongest reviewer-permutation-symmetric workload-count law for r=1/4 under min_v L_v and the same B. A baseline violating B or an individual limit is labeled infeasible for that decision, not silently compared as a feasible alternative. General graph comparisons reuse all frozen independent, random, degree-greedy, fee-greedy, graph-aware and XOR records; no new search or timing is run.

## Minimal checks

For p=2/3 and m=2/3/4, compare the compressed LP with independently enumerated full-route LPs at fixed fees, capacities and individual limits. For attainable laws verify all count moments exactly, and enumerate the full lift on small m to check every one-task and two-task table. Test heterogeneous fees and limits that are not invariant to reviewer permutations. Retain an explicit example showing that loads alone do not encode the whole multi-person subset structure. Test sampled multiset permutations with seeds 20261204 and 20261205 (200 routes each); these are implementation checks, not inference or timing experiments.

## Public-panel experiment

Audit the pinned TASTE rank/asset/prompt files against the frozen 719 valid criterion tasks and the excluded 213/217 records. Exact asset-set and prompt-text matching defines 79 five-criterion aesthetics panels and 80 four-criterion descriptions panels. Keep the two native five-person cohorts distinct. All public outcomes are previously observed replay data.

On every complete panel and every original fixed weight (71 aesthetics, 35 descriptions), evaluate r=1,...,5 using independent collection, the old registered coordinated law, and the new labeled LP law where feasible. Primary score-risk results use exact finite-population formulas and full covariance identities. Compute the nonlinear full-panel selection regret by the actual finite law for the fixed m=4/5 designs; report all fixed weight/panel cells, with deterministic lexicographic ties as in the frozen analysis. Census is a separate 5*m-query zero-score-error reference. Ranking bundles, rank entries and the six original pair judgments are distinct units.

For longer cohort sessions, use all 399 aesthetics and 320 descriptions criterion tasks, fixed dimension/prompt order and SHA256 orders seeded 20261204/20261205, grouped into m=5/10/32 with the final short group recorded separately. Expected session participation is additive over these sessions; distinct people across the entire stream remain at most five per cohort. There is no claim of new recruitment, availability, response time or measured deployment savings.

## Staffing and quotation decisions

Use new feasible count-state laws on (m,r)=(5,2) and (10,1), unit and forward heterogeneous fees, unrestricted and identity-specific limits. For each staffing reserve b=1,...,5, additional activation premium lambda in {0,1/4,1,2,5}, and SLA violation limit alpha in {0,1/100,1/20}, solve the same LP with cost sum_v c_v 1{W_v>0}+lambda*(A-b)_+ and P(A>b)<=alpha. Reservation charge rho in {0,1/4,1} per reserved place is added outside the LP when choosing b. Report all scenarios, including infeasibility. Premium is additional to normal activation fees; quotations are scenarios, not market data.

For uncertain premium intervals [0,1/4], [1/4,1], [1,5], [0,5], form the lower cost envelope of the feasible real-panel candidates generated above and solve the two-endpoint minimax-regret mixture over that finite candidate set. State that scope exactly; the shared-reviewer toy frontier and its formulas belong to the OR paper and are not reused here. Any mixture's hard capacity is the maximum of its positive-weight components.

## Outputs and preservation

Write all new files only below mentor/ejor_standalone_20261204. Preserve the 100-page mother release and all earlier releases, the OR directory, root CURRENT_STATE and common reading entry. Deliver first-round claims/evidence and complete content allocation, code, exact/finite checks, full records, original/new figure mapping, a self-contained English single-file TeX/PDF and synchronized Chinese text, plus ROUND_REPORT. This is an internal review draft, not a final release. No new model training, confirmation evaluation, parameter search, human study, upload or package installation is part of this protocol.
