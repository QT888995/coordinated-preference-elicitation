# Independently usable panel results

## 1. What is inherited and what is developed here

The task-count/urn representation is standard finite exchangeability: Friesecke–Vögler (2018), Proposition 3.1/Theorem 3.1 and §4; Carlier–Friesecke–Vögler (2021), introduction and the urn representation. It is not claimed as a new representation theorem. The application program attaches fees and limits to fixed named people, retains the full query-subset action type when several people answer a task, and adds participation/overflow decisions. Existing project code only optimizes unlabelled occupancy templates and then averages over all reviewer permutations.

The resource grid now has 855 exact optimal/infeasible cells (the missing four-task omission block was documented and repaired). The minimal check independently enumerates full routes in 48 small cases. Exactification failures were implementation failures: a normalization-row shift repaired approximate Farkas vectors, and row scaling removed a HiGHS unknown numerical status. Every reported certificate is still checked on the original integer matrix and rational right-hand side; no tolerance or scientific constraint was weakened.

## 2. Task-count equivalence with identities fixed

Let a in A index the K uniform r-subsets of the fixed cohort. For a law on n with sum n_a=m, draw a state then uniformly permute its multiset of types over tasks. Conditional probabilities are n_a/m and n_a(n_b−1{a=b})/[m(m−1)]. The protocol's count moments therefore imply the entire independent one-task and two-task subset tables. Conversely, symmetrize any lawful collection distribution over task permutations only. All costs, activation capacities and named workload limits are invariant to this operation; the count distribution satisfies these moment constraints. Consequently the count LP is exact for this stated complete-cohort contract. Reviewer permutations are not used to remove labels or heterogeneous conditions.

This proof also explains the general-r scope. If r=1, n is the named workload vector. If r=p−1, n counts omissions. For intermediate r, W alone loses subset overlap information: (01,23) and (02,13) have the same worker totals but different subset multisets. The action-count formulation retains that information.

## 3. Exact four-task panel tradeoff

There are four tasks and five people. Let every task query a uniform r-subset and every task pair have the full product subset distribution. For r=2 the minimum mean participation is 56/15, jointly attained with capacity 4 and maximum personal load 3. For r=3 the unrestricted minimum mean is 177/40; imposing the smallest feasible personal cap 3 raises it to 23/5. Both r=3 laws have capacity 5. Thus the exact personal-load cost is 7/40 expected activations in this native four-criterion setting.

Represent the four selected pairs (r=2), or the four omitted pairs (r=3), by a four-edge multigraph on five named people. Let D count identical pairs among the six pairs of tasks; let I count distinct pairs sharing one person. Full subset-pair independence fixes E[D]=3/5 and E[I]=18/5. Uniformly permuting people and tasks in the explicit common-fee/common-limit templates below gives the complete required subset tables because the pair orbits are identical, one-intersection and disjoint. This reviewer symmetry is used only to give common-condition witnesses, not to solve heterogeneous cases.

For r=2, the integer second-moment bound gives A >= 16/3 − 2D/3 − I/3. A mixture of the following queried-pair templates attains its expectation 56/15:

* Probability 4/15: (01),(02),(12),(12); A=3,D=1,I=5.
* Probability 1/6: (01),(01),(23),(23); A=4,D=2,I=0.
* Probability 17/30: (01),(12),(23),(30); A=4,D=0,I=4.

Every active reviewer has at most three tasks. The mean exceeds three, so capacity four is necessary. The individual workload ratio E[W²]/E[W]=11/5 makes a hard limit below three impossible.

For r=3 write pairs as omissions. Every route satisfies 24A+11D+7I >= 138. If A=3, all four omitted pairs are identical, giving equality. If A=4, the four omitted pairs share a person, D+I=6, and the left side is 138+4D. If A=5 and D>=2, the inequality is immediate; if D=1, at least one other pair intersects, so I>=1; if D=0, four distinct pairs on five people have I>=3. Taking expectations yields E[A]>=177/40. The attaining omitted-pair templates are:

* Probability 1/40: (01),(01),(01),(01); A=3,D=6,I=0.
* Probability 21/40: (01),(02),(03),(04); A=4,D=0,I=6.
* Probability 9/20: (12),(12),(03),(04); A=5,D=1,I=1.

With queried personal load at most three, every person must appear in an omitted pair. The preceding A=3 template is excluded. A route with A=4 must be a four-distinct-edge star, hence D=0. With A=5 at most one duplicated pair is possible while covering all five vertices, so A>=4+D. Taking expectations gives 23/5. Mix the omitted-pair star (01),(02),(03),(04) with probability 2/5 and (01),(01),(12),(34) with probability 3/5. They have (A,D,I)=(4,0,6) and (5,1,2), attain the moment constraints and obey the cap. All constructions and all original count columns are independently checked in FOUR_TASK_SHORT_CERTIFICATES.json; no old OR nineteen-graph benchmark is used.

## 4. Strict identity value

At m=10,r=1, fees (1/2,1,1,2,4), limits (3,3,10,10,10), hard capacity four, the labeled program has exact fee 19/3. The optimal reviewer-permutation-invariant comparator, which must obey the same identity limits on every permutation, costs 34/5. Both satisfy the same complete task-pair contract. The difference is 7/15 activation-cost units per session, or 6.8627% of the symmetric comparator. The complete 855-cell grid also retains ties and infeasibility; this is not claimed to occur under all costs or limits.
