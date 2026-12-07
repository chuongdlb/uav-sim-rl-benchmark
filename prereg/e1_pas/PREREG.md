# pas E1 and nulls: eval-seed redraw of the 80 pas finals, and the trivial-policy floors (pre-registration)

Status: DRAFT for 1a's audit, written 2026-10-21 22:34 +0700 by v6-airsim, before any payload of either job exists or has been read. Nothing is launched. Code: `pas_e1_eval_queue.sh`, `queue.tsv`, `e1_compare.py` (all with a self-test), in the scripts directory. Pairs with the four-stack E1.

## 1. Question
(a) Does re-drawing the evaluation episodes move a pas headline, a cell mean or a PPO/TD3 order (Table S19 / E1)? Seeds 901 and 902 against seed 900; spawn jitter stays 0.1, so this is sampling noise, not a distribution shift.
(b) What do the trivial policies score under each scenario's matrix-row objective (Section S8 nulls)? 16 floors: zero-action x 8 scenarios, seeded uniform-random x 8.

## 2. Inputs (fixed before the run)
- 80 final checkpoints (`final_model.zip` only): pas_ppo and pas_td3 harmonized S1, S2, S3, S5, S8 x 5 seeds (50) + pas_course_f800_ppo and pas_course_f800_td3 S4, S6, S7 x 5 seeds (30). Paths from each folded row's source payload; their sha256 are printed by the dry and diffed against the Mac records (55 of 80 covered, 0 mismatches; the 25 harmonized PPO finals are not in those files).
- Per scenario: dnorm S1 S2 S5; absclip S3 S8; course (K_P 80, G 200, C 500, c_rem 1.0, F 800) S4 S6 S7. Headline = the row's own metric: reach_success_rate S1 S2 S5; track_success_rate_gated S3; catch_success_rate S8; completion_rate S4 S6; completion_rate_nocontact S7.
- Evaluator `ablation_eval.py` sha256 1996e23095d410bd...; hub `ablation_train.py` 57da71d210e33fe8...; pas_servers 22ffdc19...; Blocks binary 0f68a06b...; plant (contract) hashes S1 d01e9841, S2 5623a3b9, S3 87857e04, S4 be383a5f, S5 67a6a986, S6 a6baa815, S7 6d59fb67, S8 d9612032.
- Policies: ckpt (deterministic predict), `--baseline zero` (action 0 = hover), `--baseline random` (env.action_space seeded with the eval seed 900, uniform sample per step; payload records random_action_seed 900). Nulls use --algo ppo, as the existing S4-S8 zero-action payloads (`~/pas_admit_de/S5_S4_S6_S7_S8/null_S4..S8.json`) did; those S4, S6, S7 nulls are dnorm and are NOT the matrix objective, so S4, S6, S7 zero-action is re-run under course F800 and S5, S8 zero re-run here, so all 16 floors share one tree and one verify.

## 3. Procedure and run-time guards
100 episodes, jitter 0.1, eval seed 900 / 901 / 902, one fresh single Blocks server per evaluation; 2 workers on CPUs 8-10 and 11-13 (the PI, 10-21: lower the CPU job; CPUs 14-19 are reserved for peer session's GPU tasks and both GPUs are left free; nothing on 0-7); CPU-only (CUDA hidden). A payload is GOOD only if every field passes `pas_e1_check.py` (seed, episodes, jitter, reward mode, algo, scenario, baseline, ckpt, course params, contract hash, scorer sha, random seed, non-null headline, no error key, side record with Blocks, hub and evaluator shas); anything else is hollow, moved aside, retried once. After the first 4 payloads an early check validates them and touches STOPNEW if any fails. A thermal guard touches STOPNEW if the package stays at or above 100 C for 600 s. Output only under pas_nulls_v2 and pas_redraw_e1; no folded tree is touched.

## 4. Deviations from the folded scoring (named so the seed-900 check tests them)
(1) 3-CPU slice per server+evaluator pair, two pairs at once (folded scoring: one evaluator at a time on CPUs 20-21 or 8-19); (2) OPENBLAS_NUM_THREADS=1 and OMP_PROC_BIND=false for the evaluator; (3) PYTHONDONTWRITEBYTECODE=1 and a private empty PYTHONPYCACHEPREFIX; (4) `timeout --foreground`. None changes the algorithm; the seed-900 reproduction is the test.

## 5. Gate rule (seed 900)
Each of the 80 seed-900 payloads is compared with its folded source payload over every key except wall_s and train_* fields. EXACT class: the headline, every rate, every count (n, episodes, eval_seed, termination_reasons, track_horizon_steps), every string, dict, bool and None/number change. Any difference = FAIL. CONTINUOUS class (mean_reward, mean_ep_len, mean_min_dist and all other means/medians): reported with the largest |delta| and not a FAIL (pas is not bit-reproducible on continuous measures; eval-repeat-race). Verdicts per row: IDENTICAL, CONT_ONLY, FAIL. If any row FAILs, the redraw is still reported, but the failing rows are listed first and seed 901/902 are read only as noise estimates for those rows. Cross-host rows: pas_S3_td3_s1 (scored on host_C) and pas_S5_td3_s1 (scoring host unknown) are not judged against the folded payload; their redraw is measured against the new host_A seed-900 value, like every other row.

## 6. Analysis (fixed now)
Per algorithm and pooled: |headline(901)-headline(900)| and |headline(902)-headline(900)| over the 80 runs: n, mean, median, p90 (linear interpolation, numpy default), max, count > 10 points, count identical. Five-seed cell-mean change over the 16 scenario x algorithm cells: mean, median, p90, max, count > 5, the five largest. Leaders: per scenario the algorithm with the higher five-seed cell mean at each eval seed; changes of leader are listed. Nulls are listed beside the learned cells, no test.

## 7. Reading rules
Nothing goes into resultsV3 or the manuscript without the PI's word. No result rule above is changed after any payload is read; any post-run amendment is dated, signed and listed here.

## 8. Scope addendum (1a, 2026-10-21 22:50 +0700, after audit GO and before `run`; no payload exists)
Audit: independent GO-with-fixes (22:1x), all fixes applied, re-audit GO (22:4x); the dry of `pas_e1_eval_queue.sh` sha256 f216ea16... on host_A at 22:44 is `dry_f216ea16.out` (selftest PASS, proofs OK, 80 checkpoint sha256 identical to `ckpt80_sha_dry.txt`).
Cross-stack items: the supplement's redraw table also reports relations lost or gained, aggregation leaders and pair sets across stacks (Table S19). Those are NOT computed by `e1_compare.py`. After this package's own report (Sections 5-6), the four-stack E1 analysis is re-run with pas included, at the same eval seeds and with the same rules as the four-stack E1, as a separate step. Its result goes to the PI before any change to the paper; whether pas enters the paper's aggregation rules is the PI's decision.
