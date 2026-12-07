#!/usr/bin/env python3
"""The cells of the S1/S2 collapse grid (IL_S6_DEPTH_PLAN.md section 31.3), the ONE table the launcher, the checker and the tests read. Standard library only (grid_recipe.py beside it).

  grid_cells.py args CELL SEED      the trainer's arguments for one unit, one line (the launcher passes them to run_job.sh grid_train)
  grid_cells.py seeds CELL          the seeds of the cell, space separated (a lane runs the units it claims, grid_series.sh; there is no fixed split of seeds to lanes)
  grid_cells.py order STAGE         the cells of stage 1 (C0 R1), stage 2 (C1 .. S6A), stage 3 (R1c), stage 4 (RA6 .. RB4) or stage 6 (RBA0 XE), in the plan's order
  grid_cells.py unit CELL SEED      the unit name grid_<cell>_s<seed>
  grid_cells.py extseeds CELL       the seeds the seed rule may add to the cell (stage 5), space separated (empty for a cell the rule does not cover)
  grid_cells.py needs CELL SEED     the unit an eval-only unit scores a checkpoint of and must wait for (empty if none)
  grid_cells.py kind CELL           train | eval (RB3 RB4 RBA0 XE are scored from existing checkpoints and train nothing)
  grid_cells.py task CELL           the gym id of the cell
  grid_cells.py evalpolicy CELL     survivor (the final model is scored for a survivor only) | always (RBA1 RBA3-RBA6 RBAB RB1 RB2: the final model is scored whatever the class)
  grid_cells.py evalargs CELL SEED JOBS   the evaluator's arguments for an eval-only unit (RB3 RB4 RBA0 XE), JOBS being the jobs directory
Stage 1 is C0 and R1, the two controls (GATE 0, 31.6); nothing of stage 2 starts without the gate's record. Plan 32 (the reverse grid and the course-reward check) adds stage 3 = R1c alone
(the control of the changed trainer; GATE 1C, 32.5) and stage 4 = RA6 RA5 RAB RA1 RA2 RA3 RA3a RA3b RA4 RA7 RBAB RBA6 RBA5 RBA1 RBA3 RBA4 RB1 RB2 RB3 RB4, which starts only with GATE 1C's PASS record.
Stage 5 (the seed rule) is not a list of cells: grid_series.sh asks grid_readout.py extend which cells of EXT_CELLS ended with 1 or 2 survivors of seeds 1-3 and runs seeds 4 and 5 of those.
"""
import math
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # the series runs this under `python3 -I -B`, which puts no directory on the path
import grid_recipe as gr  # noqa: E402

S1_TASK = "Isaac-Uav-S1-Waypoint-v0"
S4_TASK = "Isaac-Uav-S4-GateRacing-v0"
S6_TASK = "Isaac-Uav-S6-ObstacleGateRacing-v0"
COURSE_FLAGS = ["--reward_mode", "course", "--course_K_P", "80", "--course_F", "800"]
M = 1_000_000

# cell -> (recipe, flags, seeds, budget, task, reward)   flags use grid_recipe.resolve()'s keyword names
CELLS = OrderedDict([
    ("C0", ("p1", {}, (1, 2), 10 * M, S1_TASK, "dnorm")),
    ("R1", ("r256", {}, (1, 2), 5 * M, S1_TASK, "dnorm")),
    ("C1", ("p1", {"reward_norm": "off"}, (1, 2, 3, 4, 5), 10 * M, S1_TASK, "dnorm")),
    ("R2", ("r256", {"reward_norm": "on"}, (1, 2, 3, 4, 5), 5 * M, S1_TASK, "dnorm")),
    ("C2", ("p1", {"reward_norm": "off", "n_steps": 16}, (1, 2, 3, 4, 5), 10 * M, S1_TASK, "dnorm")),
    ("C3", ("p1", {"n_steps": 16}, (1, 2, 3, 4, 5), 10 * M, S1_TASK, "dnorm")),
    ("C4", ("p1", {"ent_coef": 0.01}, (1, 2, 3), 10 * M, S1_TASK, "dnorm")),
    ("C5", ("p1", {"vf_coef": 0.5, "max_grad_norm": 0.5}, (1, 2, 3), 10 * M, S1_TASK, "dnorm")),
    ("C6", ("p1", {"activation": "tanh", "ortho": "off"}, (1, 2, 3), 10 * M, S1_TASK, "dnorm")),
    ("C7", ("p1", {"num_envs": 256}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("S6A", ("p1", {"reward_norm": "off"}, (1, 2), 20 * M, S6_TASK, "course")),
    # plan 32: the reverse grid (S1, r256 with ONE setting changed to its P1 value) and the course-reward check (S4)
    ("R1c", ("r256", {}, (3,), 5 * M, S1_TASK, "dnorm")),
    ("RA1", ("r256", {"ent_coef": 0.0}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA2", ("r256", {"vf_coef": 1.0, "max_grad_norm": 1.0}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA3", ("r256", {"activation": "elu", "ortho": "on"}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA4", ("r256", {"n_steps": 24}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA5", ("r256", {"num_envs": 2048}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA6", ("r256", {"n_epochs": 5, "minibatches": 4}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    # the reviewer's additions (reviewer A, 10-14; the auditor's ruling): RA3's two factors apart, a long rollout, and ONE two-factor cell on S1 (RAB) and S4 (RBAB)
    ("RA3a", ("r256", {"activation": "elu"}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA3b", ("r256", {"ortho": "on"}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RA7", ("r256", {"n_steps": 64}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    ("RAB", ("r256", {"num_envs": 2048, "reward_norm": "on"}, (1, 2, 3), 5 * M, S1_TASK, "dnorm")),
    # part B: the same single changes on S4 with the course reward (RBA1-RBA6, the auditor's extension of plan 32), then the reward-norm and 4x-budget cells
    ("RBA1", ("r256", {"ent_coef": 0.0}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RBA3", ("r256", {"activation": "elu", "ortho": "on"}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RBA4", ("r256", {"n_steps": 24}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RBA5", ("r256", {"num_envs": 2048}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RBA6", ("r256", {"n_epochs": 5, "minibatches": 4}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RBAB", ("r256", {"num_envs": 2048, "reward_norm": "on"}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RB1", ("r256", {"reward_norm": "on"}, (1, 2, 3), 5 * M, S4_TASK, "course")),
    ("RB2", ("r256", {}, (1, 2, 3), 20 * M, S4_TASK, "course")),
])
# the periodic checkpoint of RB2 (256 environments, 20M transitions, 20 checkpoints) nearest 5M: save_freq = 20_000_000 // (256 * 20) = 3906 per-env steps = 999,936 transitions; the 5th is 4,999,680
RB2_5M = 5 * ((20 * M // (256 * 20)) * 256)
# RB3 trains nothing: it scores the checkpoint nearest 5 M of each retrain unit nat_S4_s1 .. s5 with eval_vision (kind `eval` of run_job.sh), 100 episodes, seed 900, jitter 0.1
EVAL_CELLS = OrderedDict([
    ("RB3", {"task": S4_TASK, "seeds": (1, 2, 3, 4, 5), "ckpt": "{jobs}/nat_S4_s{seed}/ckpt/ppo_4915200_steps.zip", "reward": "course"}),
    # RB4: the same for P1's S6 phase-1 units (nat_S_s1 .. s5)
    ("RB4", {"task": S6_TASK, "seeds": (1, 2, 3, 4, 5), "ckpt": "{jobs}/nat_S_s{seed}/ckpt/ppo_4915200_steps.zip", "reward": "course"}),
    # RBA0 (the auditor's C2): RB2's own periodic checkpoint nearest 5M, scored by the same evaluator, is an r256 S4-course 5M run made by THIS trainer (constant learning rate, clip, entropy: no schedule
    # depends on the total, so a 5M checkpoint of a 20M run is a 5M r256 run). The RBA cells are read against it. Needs RB2's unit done (stage 6).
    ("RBA0", {"task": S4_TASK, "seeds": (1, 2, 3), "ckpt": "{jobs}/grid_RB2_s{seed}/ckpt/ppo_" + str(RB2_5M) + "_steps.zip", "reward": "course", "needs": "grid_RB2_s{seed}"}),
    # XE: the final models of plan 30's c256_S4_s1..s3 (another trainer file, the nc evaluator) re-scored by this series' evaluator: an evaluator cross-check, information only
    ("XE", {"task": S4_TASK, "seeds": (1, 2, 3), "ckpt": "{jobs}/c256_S4_s{seed}/final_model.zip", "reward": "course", "needs": "c256_S4_s{seed}"}),
])
STAGE1 = ("C0", "R1")
STAGE2 = ("C1", "R2", "C2", "C3", "C4", "C5", "C6", "C7", "S6A")
STAGE3 = ("R1c",)
STAGE4 = ("RA6", "RA5", "RAB", "RA1", "RA2", "RA3", "RA3a", "RA3b", "RA4", "RA7", "RBAB", "RBA6", "RBA5", "RBA1", "RBA3", "RBA4", "RB1", "RB2", "RB3", "RB4")
STAGE6 = ("RBA0", "XE")          # eval-only, after RB2 has finished (each unit needs its source unit done)
STAGES = {"1": STAGE1, "2": STAGE2, "3": STAGE3, "4": STAGE4, "6": STAGE6}
ALWAYS_EVAL = ("RBA1", "RBA3", "RBA4", "RBA5", "RBA6", "RBAB", "RB1", "RB2")         # plan 32 part B: descriptive, the final model is scored whatever the wave class
# the seed rule of plan 32 (pre-registered): an S1 cell of the reverse grid that ends with 1 or 2 survivors of its 3 seeds gets seeds 4 and 5 added to the SAME cell (stage 5 runs them, grid_readout.py extend)
EXT_SEEDS = (4, 5)
EXT_CELLS = ("RA1", "RA2", "RA3", "RA3a", "RA3b", "RA4", "RA5", "RA6", "RA7", "RAB")


def _row(cell):
    if cell not in CELLS:
        raise ValueError(f"unknown cell {cell!r}; cells: {', '.join(CELLS)}")
    return CELLS[cell]


def kind(cell):
    """train | eval."""
    if cell in EVAL_CELLS:
        return "eval"
    _row(cell)
    return "train"


def task(cell):
    """The gym id the cell trains on (or, for an eval-only cell, scores)."""
    if cell in EVAL_CELLS:
        return EVAL_CELLS[cell]["task"]
    return _row(cell)[4]


def headline(cell):
    """The headline metric of a final-model payload: completion_rate for the course cells (S4, S6), reach_success_rate for the S1 cells."""
    if cell in EVAL_CELLS:
        return "completion_rate"
    return "completion_rate" if _row(cell)[5] == "course" else "reach_success_rate"


def final_eval(cell):
    """survivor | always: when the final model of a trained cell is scored (RB1, RB2: always; an eval-only cell is scored by definition)."""
    if kind(cell) != "train":
        raise ValueError(f"{cell} trains nothing")
    return "always" if cell in ALWAYS_EVAL else "survivor"


def eval_ckpt(cell, seed, jobs):
    """The checkpoint an eval-only unit scores."""
    if cell not in EVAL_CELLS:
        raise ValueError(f"{cell} is not an eval-only cell")
    if seed not in EVAL_CELLS[cell]["seeds"]:
        raise ValueError(f"seed {seed} is not a seed of cell {cell} {EVAL_CELLS[cell]['seeds']}")
    return EVAL_CELLS[cell]["ckpt"].format(jobs=jobs, seed=seed)


def needs(cell, seed):
    """The unit an eval-only unit scores a checkpoint of, which must be DONE first (series_<unit>.done); '' if it needs none (the existing nat_* units of RB3 and RB4)."""
    if cell not in EVAL_CELLS:
        raise ValueError(f"{cell} is not an eval-only cell")
    if seed not in EVAL_CELLS[cell]["seeds"]:
        raise ValueError(f"seed {seed} is not a seed of cell {cell} {EVAL_CELLS[cell]['seeds']}")
    return EVAL_CELLS[cell].get("needs", "").format(seed=seed)


def eval_args(cell, seed, jobs):
    """run_job.sh's `eval` arguments of an eval-only unit: the same scoring as the retrain's evalF (eval_vision.py, 100 episodes, seed 900, jitter 0.1)."""
    if cell not in EVAL_CELLS:
        raise ValueError(f"{cell} is not an eval-only cell")
    return ["--task", EVAL_CELLS[cell]["task"], "--algo", "ppo", "--episodes", "100", "--seed", "900", "--spawn_jitter", "0.1", "--ckpt", eval_ckpt(cell, seed, jobs)]


def unit_name(cell, seed):
    if cell not in EVAL_CELLS:
        _row(cell)
    if not (isinstance(seed, int) and not isinstance(seed, bool) and seed >= 1):
        raise ValueError(f"seed must be a positive integer, got {seed!r}")
    return f"grid_{cell}_s{seed}"


def cell_seeds(cell):
    if cell in EVAL_CELLS:
        return tuple(EVAL_CELLS[cell]["seeds"])
    return tuple(_row(cell)[2])


def ext_seeds(cell):
    """The seeds the seed rule may add to the cell (4 and 5 for the S1 cells of the reverse grid, none for any other cell)."""
    _row(cell) if cell not in EVAL_CELLS else None
    return EXT_SEEDS if cell in EXT_CELLS else ()


def flag_args(flags):
    """The command-line form of a cell's flags, in grid_recipe.FLAGS order."""
    out = []
    for name in gr.FLAGS:
        if name in flags:
            out += [f"--{name}", str(flags[name])]
    return out


def train_args(cell, seed):
    if cell in EVAL_CELLS:
        raise ValueError(f"{cell} trains nothing (it is scored from existing checkpoints)")
    recipe, flags, seeds, budget, task, reward = _row(cell)
    if seed not in tuple(seeds) + ext_seeds(cell):
        raise ValueError(f"seed {seed} is not a seed of cell {cell} {seeds}")
    args = ["--task", task, "--algo", "ppo", "--seed", str(seed), "--recipe", recipe] + flag_args(flags) + ["--timesteps", str(budget)]
    args += (COURSE_FLAGS if reward == "course" else ["--reward_mode", reward]) + ["--spawn_jitter", "0.1"]
    return args


def resolved(cell):
    recipe, flags, *_ = _row(cell)
    return gr.resolve(recipe, **flags)


def final_transitions(cell):
    """Where the training log must end: whole rollouts, rounded up from the budget."""
    r, budget = resolved(cell), _row(cell)[3]
    return math.ceil(budget / r["rollout"]) * r["rollout"]


def expected_meta(cell, seed):
    """The meta.json fields a finished unit of the cell must carry (the checker compares exactly these)."""
    recipe, flags, seeds, budget, task, reward = _row(cell)
    r = resolved(cell)
    return {"task": task, "algo": "ppo", "framework": "sb3", "seed": seed, "num_envs": r["num_envs"], "reward_mode": reward, "timesteps": budget, "recipe": recipe,
            "overrides": r["overrides"], "n_steps": r["n_steps"], "batch_size": r["batch_size"], "minibatches": r["minibatches"], "n_epochs": r["n_epochs"],
            "grad_steps_per_iteration": r["grad_steps_per_iteration"], "net_arch": r["net_arch"], "activation": {"tanh": "Tanh", "elu": "ELU"}[r["activation"]],
            "ortho_init": r["ortho_init"], "log_std_init": r["log_std_init"], "learning_rate": r["learning_rate"], "gamma": r["gamma"], "gae_lambda": r["gae_lambda"],
            "clip_range": r["clip_range"], "ent_coef": r["ent_coef"], "vf_coef": r["vf_coef"], "max_grad_norm": r["max_grad_norm"], "target_kl": r["target_kl"],
            "reward_norm": r["reward_norm"]}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        cmd = argv[0]
        if cmd == "args" and len(argv) == 3:
            print(" ".join(train_args(argv[1], int(argv[2]))))
        elif cmd == "seeds" and len(argv) == 2:
            print(" ".join(str(s) for s in cell_seeds(argv[1])))
        elif cmd == "order" and len(argv) == 2 and argv[1] in STAGES:
            print(" ".join(STAGES[argv[1]]))
        elif cmd == "extseeds" and len(argv) == 2:
            print(" ".join(str(x) for x in ext_seeds(argv[1])))
        elif cmd == "needs" and len(argv) == 3:
            print(needs(argv[1], int(argv[2])))
        elif cmd == "kind" and len(argv) == 2:
            print(kind(argv[1]))
        elif cmd == "task" and len(argv) == 2:
            print(task(argv[1]))
        elif cmd == "evalpolicy" and len(argv) == 2:
            print(final_eval(argv[1]))
        elif cmd == "evalargs" and len(argv) == 4:
            print(" ".join(eval_args(argv[1], int(argv[2]), argv[3])))
        elif cmd == "unit" and len(argv) == 3:
            print(unit_name(argv[1], int(argv[2])))
        else:
            print(__doc__)
            return 2
    except (ValueError, IndexError) as e:
        print(f"REFUSE: {e}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
