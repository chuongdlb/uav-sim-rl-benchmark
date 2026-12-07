# Seeds 6-10 on the CPU-stack PPO cells: pre-registration (r71 item C)

**Written 2026-11-06 by runner on branch `r71-runner`, before any seed 6-10 run, gate run or score exists.** Requested by maintainer, answering both blind reviews' statistical-power concern (five seeds, near-binary
cells, a detection floor of four seeds of difference). Append-only once its commit lands. Nothing here changes a matrix cell. Writing anything
into `resultsV3/` needs the PI's own confirmation (the maintainer says he will give it); until then the fold is staged on a scratch copy.

## 1. Question

Does adding seeds 6-10 (PPO only) to the CPU-stack cells whose five-seed reading is least settled change what the matrix reports there: the cell's
mean, the number of seeds at 50 or more (attained, reliable), and the detected pairs of its row?

## 2. Cell selection (deterministic; `select_cells.py`, output `data/selection_20261106.json`, inputs pinned)

Cells: gym-pybullet, CrazyFlow, Flightmare x S1-S8, PPO, 24 cells; each cell's final-checkpoint per-seed headline as the paper's matrix reads it
(`emit_v6_tables.load()` / `cells()`; S4, S6, S7 under the course reward K_P 80, F 800; S7 contact-free). The five-stack detected pairs of a row use
the paper's screen (exact permutation test of the five per-seed scores, p < 0.05 and means at least 10 points apart, any ordered pair among gym-pybullet,
CrazyFlow, Flightmare, IsaacLab, ProjectAirSim).

- **Priority 1**: some seed >= 50 and some seed < 50 (the five seeds split across 50; includes a cell attained by one seed).
- **Priority 2**: not priority 1, and its scenario row has at least one detected pair among the five stacks (a Table 3 row with a detected pair).
- **Priority 3**: the rest.
Order inside a priority: scenario S1..S8, then gym-pybullet, CrazyFlow, Flightmare. Estimated cost of a cell = 5 x the median `wall_clock_h` of its five
matrix runs (`data/matrix_cpu_ppo_meta_20261106.json`, the runs' own meta.json). **Launch set**: every priority-1 and priority-2 cell in that order while the
running total of estimated run-hours stays within 288 (8 CPUs x 36 h). Priority 3 is listed and not launched.

| cell | priority | final seeds 1-5 | k >= 50 | detected pairs in the row | median run h | est. run-h, 5 seeds | launch |
|---|---|---|---|---|---|---|---|
| cf S1 | 1 | 100 0 100 100 100 | 4 | 0 | 3.52 | 17.6 | yes |
| gpb S3 | 1 | 0 0 0 0 100 | 1 | 6 | 1.54 | 7.7 | yes |
| gpb S4 | 1 | 0 100 0 100 100 | 3 | 3 | 1.39 | 7.0 | yes |
| cf S4 | 1 | 90 100 20 100 100 | 4 | 3 | 4.05 | 20.3 | yes |
| gpb S6 | 1 | 7 61 62 65 64 | 4 | 4 | 1.93 | 9.6 | yes |
| cf S6 | 1 | 48 45 41 52 47 | 1 | 4 | 4.36 | 21.8 | yes |
| fm S6 | 1 | 50 44 40 48 39 | 1 | 4 | 0.62 | 3.1 | yes |
| gpb S7 | 1 | 0 0 0 72 54 | 2 | 0 | 2.56 | 12.8 | yes |
| cf S3 | 2 | 100 100 100 100 100 | 5 | 6 | 3.42 | 17.1 | yes |
| fm S3 | 2 | 0 0 0 0 0 | 0 | 6 | 0.51 | 2.5 | yes |
| fm S4 | 2 | 100 100 100 100 100 | 5 | 3 | 0.46 | 2.3 | yes |
| gpb S5 | 2 | 75 68 67 65 71 | 5 | 4 | 3.25 | 16.2 | yes |
| cf S5 | 2 | 0 0 0 0 0 | 0 | 4 | 4.23 | 21.2 | yes |
| fm S5 | 2 | 0 0 0 0 0 | 0 | 4 | 1.43 | 7.2 | yes |
| gpb S8 | 2 | 47 47 38 36 18 | 0 | 8 | 2.21 | 11.1 | yes |
| cf S8 | 2 | 77 81 76 72 70 | 5 | 8 | 4.28 | 21.4 | yes |
| fm S8 | 2 | 3 2 4 4 3 | 0 | 8 | 1.60 | 8.0 | yes |
| gpb S1 | 3 | 100 100 100 100 100 | 5 | 0 | 1.25 | 6.2 | no |
| fm S1 | 3 | 100 100 100 100 100 | 5 | 0 | 0.75 | 3.8 | no |
| gpb S2 | 3 | 100 99 99 99 98 | 5 | 0 | 1.32 | 6.6 | no |
| cf S2 | 3 | 100 100 99 100 100 | 5 | 0 | 3.05 | 15.2 | no |
| fm S2 | 3 | 100 100 100 100 100 | 5 | 0 | 0.57 | 2.9 | no |
| cf S7 | 3 | 0 31 16 0 0 | 0 | 0 | 5.08 | 25.4 | no |
| fm S7 | 3 | 0 0 0 5 0 | 0 | 0 | 0.86 | 4.3 | no |

Launch set: 17 cells, 85 runs, 206.9 estimated run-hours (matrix speeds on the matrix's cores).

## 3. Design: the matrix recipe, per cell, with three gates before any new seed

`python ablation_train.py --sim S --scenario SC --algo ppo --seed N --timesteps 5000000 --reward_mode <the cell's> [--course_K_P 80 --course_F 800] --device cpu
--spawn_jitter 0.1`, four environments x 2,048 steps (the matrix cells' meta.json: n_envs 4, n_steps 2048, constant learning rate 3e-4, evaluation callback
every 15,000 steps), the cell's own interpreter (gym-pybullet 2.0.0, CrazyFlow 0.3.2, Flightmare 0.1.0), plant `~/uav_v6`, one CPU per run (taskset, nice 10).
Seeds 6, 7, 8, 9, 10. Course reward on S4, S6, S7 as the matrix. **Three gates per cell** (`c71_run.py gate`); a cell that fails any is **not launched** and is reported:
1. **hash**: the plant's contract hash, built by the harness as the trainer builds it, equals that of at least one matrix run of the cell (a cell trained on a
   plant the tree no longer has, e.g. Flightmare S3/S8 before the E1 fix, cannot be an exact repeat);
2. **replay**: the first matrix seed with that hash, retrained for 150,000 steps, has the first ten evaluations (`timesteps`, `results` of `evaluations.npz`) equal bit
   for bit to the matrix run's; the training harness is the first of `~/course_arm/harness_f800` (ablation_train e3093a9f) and `~/uav/experiments/multiseed_campaign`
   (edc70c6e) that does so, and is the one used for the cell;
3. **score**: the matrix final model of that hash with the highest headline, re-scored by that harness's evaluator, gives the paper's headline exactly.
CPU training is byte-reproducible (the course arm's trial 2 equals seed 1 bit for bit), so IDENTICAL says this tree, plant and harness are the matrix cell's.

## 4. Scoring

As the matrix, both checkpoint rules: final = `final_model.zip`; best = the evaluation callback's `best_eval_model/best_model.zip`; 100 episodes, eval seed 900, spawn jitter 0.1,
the cell's reward mode, the gate-approved harness's evaluator (S7: `harness_f800_s7nc`, the same evaluator plus the contact-free completion fields, as the matrix's S7 rows). The
headline is the cell's matrix metric (Reach on S1, S2, S5; gated track success on S3; course completion on S4, S6; contact-free course completion on S7; catch on S8).
A run counts only when its meta.json (recipe, contract hash, no resume) and both payloads (recipe fields, checkpoint, contract hash) pass `c71_run.check_meta` and
`check_payload`; a run that fails is re-run once from step 0, then marked FAILED; the pool goes on.

## 5. Execution

host_A, through runner. CPUs 20-27 first (CPUs 8-19 are pinned by item B's lanes and its guard waits on foreign load there; they join the same queue when B ends); CPUs 0-7 never.
Claims-based queue (priority, then longest first), `c71_run.py pool`; every job in its own session with its pgid and a command-line token recorded; `c71_run.py stop` TERMs recorded
groups whose leader still names the token. Work dir `~/seeds_c71`; nothing under `~/refctrl`, `~/uav_pas/runs/pas_*` or any matrix run directory is written.

## 6. Reading (descriptive; fixed now)

Per launched cell: seeds 6-10 headlines at both rules; the ten-seed mean and sample SD; k of 10 at 50 or more with the exact 95% Clopper-Pearson interval; attained (some seed >= 50)
and reliable (every seed >= 50) at five and at ten seeds. Per scenario row: the paper's detected-pair screen repeated with ten seeds per side where both cells have ten (exact permutation
over all splits, p < 0.05 and means >= 10 points apart), listing every pair that appears or disappears against the five-seed screen. Cells and rows not launched keep their five-seed values and are marked so.
No pooled significance claim and no multiplicity correction: as the matrix, a screen. Cells that failed a gate are listed with the gate. IsaacLab seeds 6-10 are out of scope here.

## 7. What this cannot show

It repeats a recipe on ten seeds of 17 cells; it does not repeat the five-seed runs' hosts or cores (matrix runs trained on host_A cores of any type; these on 8 E-cores first, then P-cores), and CPU training is
byte-reproducible only for the same plant, interpreter and thread counts (the replay gate checks it). Seeds 6-10 are not a pre-registered new sample of a fixed population: the cells were chosen because their five seeds were uncertain.

## 8. Fold (scratch until the PI's word)

An arm `cpu_ppo_seeds6_10` beside the matrix (never merged into it): `per_seed.csv` (final), `v5rule/per_seed.csv` (best), `measures.csv`, in the matrix's `fold_v3.FIELDS`, staged on a scratch copy by
a stage script after the runs; the write into `resultsV3/arms/` only after the PI confirms it.
