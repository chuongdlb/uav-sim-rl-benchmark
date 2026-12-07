# E1: eval-seed redraw of the 320 reported final checkpoints (pre-registration)

Status: DRAFT for the auditor's audit, written 2026-10-09 before any run. Nothing has been launched. Design: spec
`docs/specs/2026-10-09-simulator-scoring-design.md` section 5.5; evaluator recipes and the checkpoint list from
The auditor's E1 answers of the same day. Code: `e1_run.py`, `compare_e1.py`, `e1_analyze.py` with 53 tests in this directory.

## 1. Question

Does re-drawing the evaluation episodes move the headline of a cell, a per-scenario order of Table 5a, or an invariant relation of
Table S19? Each reported number is one 100-episode rollout at eval seed 900. E1 re-scores the same final checkpoints at seed 901.
It measures sampling noise per stack; it is NOT a distribution shift (spawn jitter stays 0.1). A by-product is a reproduction test
of the stored payloads on host_A (gate900).

## 2. Inputs

- 320 final checkpoints: 200 harmonized (S1, S2, S3, S5, S8) and 120 course arm (S4, S6, S7), `e1_final_manifest.csv` (the auditor).
  278 are read in place on host_A (mode 0444, sha256 equal to the local mirror, `host_A_ckpt_check.txt`). 42 live on other hosts
  (host_F 31, host_C 11): they are copied from the local mirror `v6_runs_bestfinal/` to
  `~/uav_e1/ckpt/<host>/<path>` with `meta.json` (183 MB for the 42 finals), each file checked against that host's own
  `MANIFEST*.sha256` (`e1_run.py stage` on the Mac, `verify-stage` on host_A).
- 320 stored payloads, staged to `~/uav_e1/stored/<run>.json`. Correction to the manifest: for the 30 CPU course S7 rows the
  manifest's `stored_payload` points at the older course-arm payload, which lacks the contact fields and the s7nc scorer; the
  gate compares with the Stage 12 contact-free re-score payloads `probes/course_arm/rescore_s7/data/final/` instead
  (`stored_path()`; the analysis test shows all 320 stored headlines equal the paper's matrix to 1e-6).

## 3. Evaluators (one per row group; the stored payload's own flags, only the eval seed changes)

| group | rows | evaluator (sha256 prefix pinned) | interpreter |
|---|---|---|---|
| cpu_harm (gpb, cf, fm; S1, S2, S3, S5, S8) | 150 | `~/uav/experiments/multiseed_campaign/ablation_eval.py` (4209f20e1cb174ba), the 09-28 reproduction | gpb `~/uav_v6/DRL-Drones/.venv`, cf `~/uav/cf032-venv`, fm `~/uav/fm-venv` |
| course_ppo / course_td3 (S4, S6) | 30 + 30 | `~/course_arm/harness_f800/` (c646959e53a4b3cb), `harness_td3/` (e2851029c19245fa) | as above |
| course_*_s7nc (S7, contact-free) | 15 + 15 | `harness_f800_s7nc/` (8a8f34dc2cc7e506), `harness_td3_s7nc/` (87b0b427f9a6c337) | as above |
| il_harm (S1, S2, S3, S5) | 40 | `~/rescore_il/eval_v6_isaac_sb3.py` (2e129e3fbaf98960) | `~/source/il6-venv` |
| il_harm_s8 | 10 | `~/uav_v6/eval_v6_isaac_sb3.py` (226c9a1abcbb73b9) | il6-venv |
| il_course (S4, S6, S7) | 30 | `~/course_arm/il_f800/eval_v6_isaac_sb3.py` (8d2cfff8b373921f) | il6-venv |

Command (CPU): `ablation_eval.py --sim S --scenario SC --algo A --ckpt CK --reward_mode RM --episodes 100 --seed N --spawn_jitter 0.1 --out O`,
RM from the manifest (`course` on the course arm), `nice -n 10`. Command (IsaacLab): `eval_v6_isaac_sb3.py --task T --algo A --ckpt CK
--episodes 100 --seed N --spawn_jitter 0.1 --out O`; no plant flag (`--moment_scale` and the like) is ever passed.
Environment: `UAV_ROOT=~/uav_v6`; CPU rows OMP/MKL threads 1, SCIPY_ARRAY_API=1, JAX_PLATFORMS=cpu, XLA preallocate off,
LD_LIBRARY_PATH with `~/uav_v6/deps/lib`; IsaacLab rows OMNI_KIT_ACCEPT_EULA=YES, `CUDA_VISIBLE_DEVICES=1`, and for harmonized TD3
also the CPU thread variables (as `v6_stage11_score.sh`). `OPENBLAS_CORETYPE` must be unset (guard). Launcher pre-flight pins every
evaluator's full sha256 in `pins.json` (`pin`), audited before launch, and refuses on any change.

Deviation to audit: CPU rows run with `CUDA_VISIBLE_DEVICES=""` (the original scorers left it unset). This keeps GPU 0 (peer session)
untouched. If the evaluators never use CUDA the numbers are unchanged; the gate decides.

## 4. Resources and coordination

CPUs 20-27 (the E-cores), nice 10, `PAR` 8 for CPU rows, IsaacLab one process at a time on GPU 1 only; never GPU 0 or CPUs 0-7; RAM
under 12 GB. The pas pilot currently holds CPUs 8-27: before launch v6-airsim gets 60 minutes' notice and runs `repin_819`
(twice, a minute apart) so everything of theirs sits on CPUs 8-19; `run` refuses while any Blocks or `--sim pas` process still has
a CPU in my set. Output only under `~/uav_e1/`; never under `~/v6_*`, `~/course_arm`, `~/rescore_il`, `~/uav_v6`, `~/uav_pas`,
`~/pas`, `~/uav` (guard). `stop` signals only the process group recorded in `launcher.pgid`. Estimate 2 to 3 hours for both
conditions (the pilot measures it).

Added after the auditor's audit (2026-10-09): (F1) before EVERY IsaacLab eval the launcher waits until GPU 1 (bus id 06:00.0) has no
compute process, polls every 30 s, never shares the card, and gives up after 6 hours; the verdict records `gpu_idle` and the
seconds waited. (F2) `stop` sends SIGTERM to the recorded process group, waits 10 s, sends SIGKILL if members remain (Kit catches
SIGTERM), and verifies the group is empty. (F3) after an IsaacLab eval that exits non-zero or times out (a timeout kills only the
direct child), a process of our own group on GPU 1 stops the phase before the next eval. A test starts a SIGTERM-ignoring child in
its own group and checks that `stop` removes it.

## 5. Procedure

0. `pin` on host_A; the auditor reads `pins.json` (full hashes, interpreters, the two tools' hashes).
1. `stage` on the Mac, rsync `<dest>/` to `~/uav_e1/`, `verify-stage` on host_A must print OK.
2. Pilot, `gate900 --only` six rows, one per evaluator group: `gpb_S1_ppo_s1`, `cf_S4_td3_s1`, `gpb_S7_ppo_s1`, `il_S1_td3_s1` (a staged
   copy from host_F), `il_S8_ppo_s1`, `il_S4_ppo_s1` (staged). STOP and report to the auditor if any CPU pilot row fails.
3. Full `gate900`, then `seed901`, then `e1_analyze.py` (on the Mac, after copying `~/uav_e1/{gate900,seed901}` back).

## 6. Gate (compare_e1.gate): every stored field reproduced

Every key of the stored payload must be present and exactly equal, numbers bit-equal, nested dicts and lists equal, after
normalising host paths (`/<home-B>/`, `/<home-A>/` to `~/`, `~/uav_e1/ckpt/<host>/` to `~/`). Not compared: `wall_s`,
`train_meta_restamp`; `scorer` is checked by sha256 (the stored one, and the pinned one). New keys are allowed. IsaacLab rows
differ in one respect only: a float whose key is not a rate, count or flag may differ by 1e-6 relative (S8 return differs at 1e-7).
Diagnosability (the auditor's heads-up): every verdict records the CPU set and its core type (P or E); `cpuset.json` is written
on the first run and the later phases refuse a different set. Hypothesis to test if CPU rows fail at the ULP level: MKL picks a
different kernel path on E-cores than on P-cores. That is diagnosed by the auditor, not worked around (no MKL_CBWR is set).

## 7. IsaacLab card problem (pre-registered)

The stored IsaacLab payloads were made on GPU 0 (PPO S1, S3, S5 and all TD3), GPU 1 (PPO S2) and an RTX 3090 (course PPO); this lane
has GPU 1 only. Cross-card bit reproduction has never been measured. Rule: gate900 runs for every IsaacLab row on GPU 1. Rows that
reproduce are standard. For rows that do not, seed901 still runs, and the report gives two separate numbers per row: the
stored-versus-GPU-1 headline difference, and the seed effect measured paired on the same card (GPU-1 seed 901 minus GPU-1 seed 900).
A GPU 0 window would be the PI's decision. CPU rows that fail gate900 are excluded from seed901 and reported.

## 8. Analysis (fixed before running; `e1_analyze.py`)

For every row with a usable seed-901 payload the redrawn headline replaces its seed-900 value in the final-checkpoint cells (rows
without one keep the stored value; the number substituted is reported); the best checkpoint is not re-scored and stays as stored.
Reported, and nothing else:
1. the distribution of |headline(901) - headline(900)| per seed (n, mean, median, 90th percentile, max, count above 10 points, count zero);
2. how many of the 16 per-scenario orders of Table 5a change;
3. which invariant relations of Table S19 are lost or gained;
4. the leaders of the five aggregation rules and the profile counts (attained, reliable, final versus best) under the substitution;
5. the IsaacLab gate failures as in section 7.
Validity check built in: with the redraw set equal to the stored values the pipeline reproduces the current orders and invariants
exactly (test `test_the_stored_headlines_are_the_paper_matrix...`).

Decision rule: seed 902 runs only if an order or an invariant changes under 901, to tell noise from a real flip. Episode-level noise
is about +-5 points per cell at 100 episodes, small next to the seed spread. No manuscript number changes because of E1; E1 adds a
robustness paragraph and a supplement table only if the PI approves them after reading the report.

## 9. Out of scope

Spawn jitter other than 0.1 (Flightmare's jitter is hard-coded in its contract-hashed C++ library, so the flag would record a value it
did not fly); observation noise; the IsaacLab plant flags; the best checkpoint rule; any new training.

## 10. Amendments (made after the six-row pilot; each is visible here because the data had been seen)

Pilot, Fri 2026-10-09 23:40 +0700: six rows (one per evaluator group) at seed 900 on CPUs 20-27 (E-cores). Three reproduced bit for bit, `cf_S4_td3_s1`
failed on one provenance path, and the two IsaacLab rows stored on other cards failed only the 1e-6 float tolerance with every rate,
count and flag equal. The CPU rows reproduce on E-cores. Verdicts as run are kept in `~/uav_e1/gate900/verdicts.pilot1_asrun.jsonl`.

- (A) Path normalisation (`compare_e1.norm`): `~/source/uav/` is also read as `~/uav/`. Motivation: on host_A `~/uav` is a symlink to
  `~/source/uav` (since 2026-08-25), so the library provenance field `plant_library.library.loaded_from` read
  `/<home-A>/source/uav/cf032-venv/...` against the stored `/<home-B>/uav/cf032-venv/...`. It normalises a provenance string only;
  a different venv directory still fails (test). It changes no result rule.
- (B) `il_report` in IsaacLab gate verdicts: whether all rate, count and flag fields are exactly equal, how many floats differ, and the
  largest relative difference. Motivation: the pilot showed the card effect at 1e-7 to 1.5e-2 on floats with rates equal, which the
  report must separate from a rate change. It adds a field to the verdict; it changes no verdict and no result rule.
Neither amendment changes what counts as a pass, which rows run seed 901, or the analysis. Commit 0c7b8f2; the tools were re-pinned
(compare_e1.py f8655248ccd9f172, e1_run.py 0d01e9b491f82c53; the first pins are in `pins.pilot1.json`).

### Amendment C (Sat 2026-10-10 01:04 +0700; approved by the auditor the same day)

Found by the full gate900, not by the pilot. Of the 240 CPU rows, 181 reproduced outright (all 90 course-arm rows, both contact-free S7
groups, 91 of 150 harmonized rows). The other 59 harmonized rows failed on ONE defect kind, `contract`, with every result number and the
headline bit-equal: cf S1, S2, S3 PPO (3 of 5 seeds each), fm S1, S2, S3 PPO and TD3, fm S5 PPO and TD3 (5 seeds each), gpb S5 PPO and
gpb S8 PPO (5 each). The contract stamp hashes every scenario module, including ones a row never runs, so a fix made after the stored
payload was written (fm S8 seeding 09-28 and the cf and gpb fixes) changes `contract_hash` and the per-module sha256s without touching the
rollout. This is the known 09-28 state: every row reproduces on the final code, with per-cell hash sets. Offline, `fold_v3._hash_ok`
accepts BOTH the stored and the new hash for 59 of 59.

Rule (`compare_e1.provenance_only`): a gate failure is `provenance_only` iff (1) every defect is in `contract`, (2) the module SET is
equal, and (3) every contract field other than `contract_hash` and the module sha256s is equal: `protocol`, `uav_root`, `band`,
`data_files` (the sha256 of every data file) and their count, `runtime_overrides`. A difference in any data file, any runtime override,
the band, the protocol or the module set, or in any result number, is NOT provenance only (tests). Consequences: the verdict carries
`provenance_only` plus `provenance` (stored hash, new hash, modules whose sha256 differs); seed 901 runs for rows with `ok` or
`provenance_only` (and every IsaacLab row, as before); the report prints one table, cell -> stored hash -> new hash -> changed modules,
with the offline `fold_v3._hash_ok` count; and `gpb_S5_ppo` is listed on its own line, because the module that row runs
(ObstacleNavigationV5_env) changed after training while all 5 seeds are bit-equal over 100 episodes. Amendment C changes no result rule:
a row passes the gate by reproducing every number, as before.

### Addition D: GPU-1 self-repeat (the auditor, Sat 2026-10-10 01:29 +0700; before any seed-901 row ran)

Gate900 finished with the readings above (CPU 181 ok + 59 provenance-only; IsaacLab 29 ok, 51 failed on floats or rates, headline unchanged
on 78 of 80 rows and by at most 2 points on the other 2). The paired IsaacLab seed effect (GPU-1 seed 901 minus GPU-1 seed 900) is clean
only if GPU 1 reproduces itself, which was measured for S2 PPO on 2026-10-04 but not for TD3, S3, S8 or the course arm.
Phase `repeat900`: re-run seed 900 on GPU 1 for six IsaacLab rows into `~/uav_e1/repeat900/`: il_S1_ppo_s1, il_S3_td3_s4 (a headline
mover), il_S8_td3_s1, il_S4_ppo_s1, il_S6_td3_s2, il_S7_ppo_s3; compare each EXACTLY with its gate900 output (compare_e1 with il=False, no
float tolerance); the same idle wait before each. Rule fixed now: if all six are identical, the paired effect is clean; otherwise the
largest same-card |change of headline| is reported as a noise floor next to every IsaacLab seed effect, as IsaacLab's 3-point floor is
reported elsewhere. The report also states, as its own line, the cross-card headline table (stored against GPU-1 seed 900 for the 80
IsaacLab rows); whether it enters the manuscript is the PI's decision. Seed 901 then runs for all 320 rows (CPU 240 including the 59
provenance-only rows; IsaacLab 80), as pre-registered. Addition D changes no result rule.

### Post-run analysis amendments E, F and G (Sat 2026-10-10 02:41 +0700; the auditor approved; no evaluator re-run, no result rule relaxed)

Made after seed 901 had run and the first report was written; each is visible here for that reason. They change how the data are read, not what ran.
- E: in the redraw sanity check (`compare_seed`) a dict of counts, `termination_reasons` (episode endings such as crash, timeout, caught), is an outcome that changes
  with the eval seed, not provenance. The as-run check had flagged 40 Flightmare rows for it; all 320 outputs were re-judged offline, 320 ok.
- F: the analysis substitutes the redraw for every row that went to it under amendment C (gate ok or provenance-only), not only for gate-ok rows; the first version dropped the
  provenance-only rows from the substitution by mistake.
- G: the IsaacLab seed effect is measured against the GPU-1 seed-900 value (gate900), as section 7 says, not against the stored value from another card. The auditor found
  `il_S3_td3_s4` reading -3 (93 against stored 96) where the paired figure is -2 (93 against 95). CPU rows are unchanged: their gate900 equals the stored value apart from the
  contract stamp.

### Seed 902 (decision rule triggered; the auditor approved Sat 2026-10-10 )

Section 8's rule, "seed 902 runs only if an order or an invariant changes under 901", triggered on PPO S1 (`none detected` became `G ≈ F ≈ C > I`; no invariant changed).
Phase `seed902` is phase `seed901` with eval seed 902 and the same guards, selection and checks; `compare_seed` takes any eval seed other than 900 (tests first). The analysis reports the
PPO S1 order under 900, 901 and 902 side by side with the exact p of gym-pybullet against IsaacLab. Whatever seed 902 shows, the report keeps calling PPO S1 a detection-boundary case
(one tie-breaking seed moves p from 0.167 to 0.048), not a finding.

## 11. Checkpoints during the run (the auditor, 2026-10-09)

After the full gate900 the summary goes to the auditor before seed901 starts: counts by evaluator group, every CPU failure with its defect
lines, every IsaacLab failure with its `il_report`. If ANY CPU row fails on a numeric field rather than a provenance path, the run
stops there and is reported. Seed 901 starts only after the auditor's reply. No manuscript number changes because of E1 without the PI's
approval.
