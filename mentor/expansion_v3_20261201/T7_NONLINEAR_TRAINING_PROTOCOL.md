# T7: fixed nonlinear-consensus training and broader validation

Register before preparing targets or fitting models. All work is on D:, within this new stage; preserve R1-R15, T0-T6 and the second-stage 79-file release. No paid service, private upload, dependency installation or author contact.

## Fixed experiment

Use Qwen2.5-0.5B-Instruct, the identical pinned weights and complete input packing, original 1024 MultiPref training comparisons, 256 development comparisons and original 32-question batches. Original five-level overall preferences map A-clear,A-slight,tie,B-slight,B-clear to 1,.75,.5,.25,0. Four eligible identities must be distinct.

Four methods, each seeds 20261201 and 20261202, give eight new LoRA fits:

1. ordinal_mean_full4: full four-person arithmetic ordinal target.
2. ordinal_median_full4: midpoint median of all four ordinal opinions.
3. ordinal_median_ind3: independent uniform omission of one person per question; return the queried three-person median.
4. ordinal_median_graph3: the already frozen graph-aware GF(4) omission law from deeper_20261201, one uniform seed state per batch, return the queried three-person median.

All methods use the same batches/order, backbone, 540672 LoRA q/v parameters, r8 alpha16 dropout0, BF16 backbone/FP32 loss, beta=.1, AdamW learning rate1e-4/weight decay0, norm-one clipping after complete 32-comparison gradient accumulation, one epoch, 32 updates, three warmup updates and cosine decay. Checkpoints 0/8/16/24/32. Every fit selects the lowest prompt-equal development **four-person median** soft cross-entropy, ties <=1e-10 toward earlier checkpoints. Development calibration for every method fits this same target with the existing standardized-logit/free-intercept/slope-penalty .0005 procedure. The mean-target baseline does not receive a different development selection target.

Independent omission RNG is SeedSequence([seed,batch_index,20261208]), 32 integers in 0..3. Graph omission uses SeedSequence([seed,batch_index,20261209]), one integer in 0..255 selecting the complete frozen 256-state law. All draws, queried people, targets, realized contacts and support capacities are saved and independently replayed before training. Four-vote budgets are4096; three-vote budgets3072, with the shared1024 development opinions. Input compute remains the same; label savings are not called GPU savings.

## Fixed input-only evaluation selection

Primary evaluation: the original MultiPref development pool outside every original training/development prompt. Apply full sequence <=512, no truncation. Choose at most512 remaining unique prompt hashes by SHA256('T7:mp:'+prompt_hash), one comparison per prompt by SHA256('T7:pair:'+id). Use every candidate if fewer than512. Full-panel ordinal midpoint median is the target. These public labels were included in earlier descriptive audits; they are not claimed to be never inspected. They do not enter training, checkpoint choice or calibration, and model prediction outcomes on this new panel are not consulted before freezing the recipe.

Secondary external evaluation: from the original isolated HelpSteer2-Preference input pool, exclude every prompt used by the two old external waves or any training/development input. Retain complete four-vote panels and full inputs <=512. Choose at most512 unique prompts with SHA256('T7:hs:'+prompt_hash), one comparison with the same input-only pair rule. Preserve all eligible candidates if fewer. The dataset's strength has opposite orientation: negative supports A. Normalize each strength s in {-3,...,3} to (3-s)/6, then take the four-vote midpoint median. This is a separately defined ordinal-consensus transfer target, not a claim that the two datasets share a calibrated preference scale. No confidence/power gate based on result values.

Store evaluation inputs without labels; store selected complete panels in a separate sealed directory. Evaluation target statistics are not reported until all eight adapters and development calibration states are frozen. No re-use of the old two confirmation waves as a new test.

## Analysis fixed before outcome comparison

Primary metric: prompt-equal soft consensus cross-entropy log(1+exp(z))-T*z. Secondary: squared consensus error (sigmoid(z)-T)^2, explicitly not ground-truth accuracy or the old per-vote Brier score. Retain raw and development-calibrated results for each seed and every method, plus development-fitted constant, frozen base-LM full-response sum and per-token mean references.

Three primary calibrated CE contrasts on the primary panel: graph3 against independent3, full4 median and full4 mean. Report baseline minus candidate, average the two fixed-fit losses within each prompt, 10000 paired-prompt bootstrap draws, seed20261210, tails .05/(2*3). These give nominal simultaneous95% intervals within this family. Squared-error intervals and all external contrasts are descriptive95%, with external bootstrap seed20261211. No noninferiority/equivalence claim, no checkpoint/seed/calibration choice from evaluation outcomes. Finite-fit bootstrap intervals do not capture the complete training randomization distribution.

## Other stage work

The separate existing research chat handles bounded primary priority review, center workload/fee frontier and Community four-person structural replication in its own subdirectory. The parent independently checks artifacts, investigates remaining general-graph gaps, redesigns figures with black Times New Roman text and short captions, and integrates completed evidence into a new manuscript version. Negative or unfinished subproblems are retained explicitly. Never grow the experiment grid merely to chase a favorable effect.
