#!/usr/bin/env python3
"""Make the course-arm launcher and scorer from the deployed pas ones, by a listed set of substitutions, and check them.

    python3 training/pas/make_course_scripts.py write      # (re)write pas_pilot_course.sh and pas_score_course.sh
    python3 training/pas/make_course_scripts.py check      # exit 0 iff both committed files equal original + the hunks below

the auditor's ruling (2026-10-10): the course launcher and scorer are minimal-delta COPIES of pas_pilot.sh and pas_score.sh, and the
delta is pinned: a later fix to one that misses the other must fail the gate. So the copies are never edited by hand: they are
what this file makes from the originals. Every substitution below must match its anchor EXACTLY ONCE or the make fails, which is
the point -- an edit to an original that touches an anchor is a decision someone has to take for the course copy too.
test_pas_course_scripts.py runs `check` and pins the hunk list.

Reward: --reward_mode course --course_K_P 80 --course_F 800 (G 200, C 500, c_rem 1 are the COURSE_DEFAULTS, analysis/inputs/
course-reward-arm.md); the trainer records reward_mode and course_params in meta.json, the scorer reads them back.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _repo_root():   # walk up to the repo marker, never count directories (the project notes invariant)
    d = HERE
    while True:
        if os.path.exists(os.path.join(d, ".git")) or (
                os.path.isdir(os.path.join(d, "projectairsim_envs")) and os.path.isdir(os.path.join(d, "harness", "cpu"))):
            return d
        if os.path.dirname(d) == d:
            raise SystemExit("REFUSE: repo root not found above " + HERE)
        d = os.path.dirname(d)


COURSE_SCENARIOS = ("S4", "S6", "S7")
VALIDATOR = os.path.join(_repo_root(), "analysis", "inputs", "probes", "check_stage11_run.py")


def admitted_hashes(validator=VALIDATOR):
    """{scenario: [contract hashes]} for the course scenarios, read from check_stage11_run.HASH[("pas", sc, "ppo")] -- the table the
    validator and the fold check a finished run against. PER SCENARIO, never a union, so S4's hash can never pass for S6. The deployed
    launcher cannot import the validator (it stays a scratch copy on host_A), so the table is written into the course pre-flight as a
    literal at MAKE time; a test pins the literal to the table, so a HASH change without a re-make fails the gate (the auditor, 2026-10-11)."""
    spec = importlib.util.spec_from_file_location("check_stage11_run_for_course_scripts", validator)
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    out = {}
    for sc in COURSE_SCENARIOS:
        hs = C.HASH.get(("pas", sc, "ppo"))
        if not hs or not all(isinstance(h, str) and len(h) == 16 for h in hs):
            raise SystemExit("REFUSE: check_stage11_run.HASH has no full 16-character entry for (pas, %s, ppo): the course pre-flight "
                             "cannot be made before the on-host pre-flight has printed that hash" % sc)
        out[sc] = sorted(hs)
    return out

# ---------------------------------------------------------------- launcher
LAUNCHER_SUBS = [
    # 1. say what this file is
    ("#!/bin/bash\n# ProjectAirSim (pas) pilot launcher",
     "#!/bin/bash\n"
     "# COURSE-ARM COPY of training/pas/pas_pilot.sh, MADE by training/pas/make_course_scripts.py -- never edited by hand.\n"
     "# Delta: PPO only; queue scenarios S4/S6/S7 only; reward mode course (K_P 80, F 800 on the trainer line); the pre-flight\n"
     "# builds the COURSE env through the hub and checks the five magnitudes, one step with harm_course_terms and harm_T, and\n"
     "# REFUSES unless the printed contract hash is the one admitted for that scenario (ALLOWED, a literal MADE from\n"
     "# check_stage11_run.HASH); repin_819 also recognises this script. Design: analysis/inputs/pas/COURSE_ARM_DESIGN.md.\n"
     "# ProjectAirSim (pas) pilot launcher"),
    # 2. PPO only, course constants
    ('ALGO="${ALGO:-ppo}"\n',
     'ALGO="${ALGO:-ppo}"\n'
     '[ "$ALGO" = ppo ] || { echo "REFUSE: the course arm is PPO only (ALGO=$ALGO)"; exit 1; }\n'
     'KP=80; FF=800                                  # fixed, not overridable: the arm is defined by these\n'),
    ('OUT="${OUT:-$HOME/uav_pas/runs/pas_pilot}"', 'OUT="${OUT:-$HOME/uav_pas/runs/pas_course}"'),
    ('export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR', 'export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR KP FF'),
    # 3. the repin finder recognises this script
    ("grep -qE 'pas_pilot\\.sh|pas_score\\.sh|pas_rescore_spread\\.sh'",
     "grep -qE 'pas_pilot\\.sh|pas_score\\.sh|pas_rescore_spread\\.sh|pas_pilot_course\\.sh|pas_score_course\\.sh'"),
    # 4. scenarios
    ('[ -s "$QUEUE" ] || { echo "REFUSE: QUEUE=$QUEUE is missing or empty"; exit 1; }\n',
     '[ -s "$QUEUE" ] || { echo "REFUSE: QUEUE=$QUEUE is missing or empty"; exit 1; }\n'
     'for _sc in $(cut -d\'|\' -f1 "$QUEUE" | sort -u); do\n'
     '  case "$_sc" in S4|S6|S7) ;; *) echo "REFUSE: the course arm has S4 S6 S7 only (queue has $_sc)"; exit 1 ;; esac\n'
     'done\n'),
    ('echo "pas_pilot.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"', 'echo "pas_pilot_course.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"'),
    # 5. reward mode
    ('reward_mode_for() {   # per-cell reward mode of the reported campaign: absclip on S3/S8 (gpb S3 excepted)\n'
     '  case "$1" in S3|S8) echo absclip ;; *) echo dnorm ;; esac\n'
     '}',
     'reward_mode_for() {   # the course arm trains every scenario on the course reward\n'
     '  echo course\n'
     '}'),
    # 6. the trainer line
    ('--seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --device cpu --spawn_jitter "$JIT" \\',
     '--seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --course_K_P "$KP" --course_F "$FF" --device cpu --spawn_jitter "$JIT" \\'),
    ('echo "PAS PILOT $ALGO: $(wc -l', 'echo "PAS COURSE $ALGO (K_P $KP, F $FF): $(wc -l'),
    ('echo "PAS PILOT $ALGO COMPLETE $(date)"', 'echo "PAS COURSE $ALGO COMPLETE $(date)"'),
    # 7. the pre-flight builds the COURSE env exactly as the trainer does (hub build_env), as course_arm_cpu.sh does for the others
    ('import numpy as np\nimport ablation_train as a\ne = a.make_env("pas", sc, algo)\n'
     'from contract_stamp import contract_stamp\nc = contract_stamp()\nbad = []\n',
     'import numpy as np\nimport ablation_train as a\n'
     'e = a.build_env("pas", sc, algo, "course", False, 1, 0, spawn_jitter=0.1, course_params={"K_P": 80.0, "F": 800.0})\n'
     'from contract_stamp import contract_stamp\nc = contract_stamp()\nbad = []\n'),
    ('e.close()\nprint(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s" % (c["contract_hash"], type(e).__name__, s.shape)))\n',
     'hr = e\nwhile not isinstance(hr, a.HarmonizedReward): hr = hr.env\np = hr.course_params\n'
     'if hr.reward_mode != "course" or (p["K_P"], p["G"], p["C"], p["c_rem"], p["F"]) != (80.0, 200.0, 500.0, 1.0, 800.0):\n'
     '    bad.append("reward=%s %s" % (hr.reward_mode, p))\n'
     'e.reset(seed=1)\n'
     '_, _r, _t, _tr, info = e.step(np.zeros(s.shape, np.float32))\n'
     'if "harm_course_terms" not in info: bad.append("no course terms in info")\n'
     'if info.get("harm_T") != e.unwrapped._max_episode_steps: bad.append("harm_T=%s, env horizon %s" % (info.get("harm_T"), e.unwrapped._max_episode_steps))\n'
     'e.close()\n'
     'print(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s T=%s K_P=%s F=%s" % (c["contract_hash"], type(e.unwrapped).__name__, s.shape, info.get("harm_T"), p["K_P"], p["F"])))\n'),
    # 14. the course pre-flight REFUSES unless the printed hash is the one admitted for this scenario (the auditor, 2026-10-11). The
    # table is a literal made from check_stage11_run.HASH (per scenario, never a union); the course arm has S4 S6 S7 only.
    ('if "harm_course_terms" not in info: bad.append("no course terms in info")\n',
     'if "harm_course_terms" not in info: bad.append("no course terms in info")\n'
     'ALLOWED = %s   # MADE from check_stage11_run.HASH[("pas", sc, "ppo")] by make_course_scripts.py, never edited by hand\n'
     'if sc not in ALLOWED: bad.append("no admitted hash for pas %%s ppo (the course arm has %s)" %% sc)\n'
     'elif c["contract_hash"] not in ALLOWED[sc]: bad.append("contract_hash %%s is not an admitted hash for pas %%s: %%s" %% (c["contract_hash"], sc, ALLOWED[sc]))\n'
     % (repr(admitted_hashes()), " ".join(COURSE_SCENARIOS))),
]

# ---------------------------------------------------------------- scorer
SCORER_SUBS = [
    ("#!/bin/bash\n# Score finished pas runs",
     "#!/bin/bash\n"
     "# COURSE-ARM COPY of training/pas/pas_score.sh, MADE by training/pas/make_course_scripts.py -- never edited by hand.\n"
     "# Delta: PPO only; scenarios S4/S6/S7 only; every run is scored under the course reward (ablation_eval reads the five\n"
     "# magnitudes back from the run's meta.json); the same two checkpoint rules and eval side records.\n"
     "# Score finished pas runs"),
    ('SCEN="${SCEN:?e.g. \'S1 S2 S3\'}"; SEEDS="${SEEDS:-1 2 3}"; ALGO="${ALGO:-ppo}"\n',
     'SCEN="${SCEN:?e.g. \'S4 S6 S7\'}"; SEEDS="${SEEDS:-1 2 3}"; ALGO="${ALGO:-ppo}"\n'
     '[ "$ALGO" = ppo ] || { echo "REFUSE: the course arm is PPO only (ALGO=$ALGO)"; exit 1; }\n'
     'for _sc in $SCEN; do case "$_sc" in S4|S6|S7) ;; *) echo "REFUSE: the course arm has S4 S6 S7 only (SCEN has $_sc)"; exit 1 ;; esac; done\n'),
    ('echo "scorer $0" > "$PGID_DIR/scorer.$MY_PGID"', 'echo "scorer $0 (course)" > "$PGID_DIR/scorer.$MY_PGID"'),
    ('reward_mode_for() { case "$1" in S3|S8) echo absclip ;; *) echo dnorm ;; esac; }',
     'reward_mode_for() { echo course; }'),
]


def apply(text, subs, name):
    for i, (old, new) in enumerate(subs, 1):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{name}: substitution {i} matches {n} times (want exactly 1): {old[:80]!r}")
        text = text.replace(old, new)
    return text


def make():
    out = {}
    for src, dst, subs in (("pas_pilot.sh", "pas_pilot_course.sh", LAUNCHER_SUBS), ("pas_score.sh", "pas_score_course.sh", SCORER_SUBS)):
        out[dst] = apply(open(os.path.join(HERE, src), newline="").read(), subs, src)
    return out


def main(argv):
    if len(argv) != 2 or argv[1] not in ("write", "check"):
        print(__doc__)
        return 2
    made = make()
    bad = 0
    for dst, text in made.items():
        p = os.path.join(HERE, dst)
        if argv[1] == "write":
            with open(p, "w", newline="") as f:
                f.write(text)
            os.chmod(p, 0o755)
            print("wrote", dst)
        else:
            have = open(p, newline="").read() if os.path.exists(p) else None
            ok = have == text
            bad += (not ok)
            print(("OK   " if ok else "DIFFERS ") + dst)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
