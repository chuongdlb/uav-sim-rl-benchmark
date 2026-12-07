#!/usr/bin/env python3
"""Make the TASK-ARM pas launchers and scorer from the deployed ones, by a listed set of substitutions, and check them (s578 trial, PLAN step 3).

    python3 training/pas/make_task_scripts.py write      # (re)write pas_pilot_task.sh, pas_pilot_task_td3.sh and pas_score_task.sh
    python3 training/pas/make_task_scripts.py check      # exit 0 iff the committed files equal original + the hunks below

The same discipline as make_course_scripts.py: the task copies are minimal-delta COPIES of pas_pilot.sh (PPO), pas_pilot_td3.sh (TD3) and pas_score.sh, never edited by
hand (the task arm also writes NOTHING under ~/uav_pas/runs: PGID_DIR and the scorer's eval-slot lock are required inputs inside the trial tree); every substitution must match its anchor EXACTLY ONCE or the make fails.

Reward: --reward_mode task. The constants (K_P 80, G 200, C 500, c_rem 1, F 800) are FIXED in the hub (a task run refuses any --course_* flag), so the trainer line carries no
magnitude. The pre-flight builds the TASK env through the hub (build_env, which applies the S8 catch-counter fix), checks reward_mode and the five constants, one step with the
per-step terms and harm_T, and REFUSES unless the printed contract hash is one admitted for that (scenario, algo) (ALLOWED, a literal MADE from check_stage11_run.HASH; the reward
mode and the algorithm are not in the hash, so the task arm reads the same entries as the matrix cells it replaces). Scenarios S5 S7 S8 only.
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


TASK_SCENARIOS = ("S5", "S7", "S8")
VALIDATOR = os.path.join(_repo_root(), "analysis", "inputs", "probes", "check_stage11_run.py")


def admitted_hashes(algo, validator=VALIDATOR):
    spec = importlib.util.spec_from_file_location("check_stage11_run_for_task_scripts", validator)
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    out = {}
    for sc in TASK_SCENARIOS:
        hs = C.HASH.get(("pas", sc, algo))
        if not hs or not all(isinstance(h, str) and len(h) == 16 for h in hs):
            raise SystemExit("REFUSE: check_stage11_run.HASH has no full 16-character entry for (pas, %s, %s)" % (sc, algo))
        out[sc] = sorted(hs)
    return out


def _preflight_subs(algo):
    return [
        ('import numpy as np\nimport ablation_train as a\ne = a.make_env("pas", sc, algo)\nfrom contract_stamp import contract_stamp\nc = contract_stamp()\nbad = []\n',
         'import numpy as np\nimport ablation_train as a\n'
         'e = a.build_env("pas", sc, algo, "task", False, 1, 0, spawn_jitter=0.1)\n'
         'from contract_stamp import contract_stamp\nc = contract_stamp()\nbad = []\n'),
        ('e.close()\nprint(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s" % (c["contract_hash"], type(e).__name__, s.shape)))\n',
         ('hr = e\nwhile not isinstance(hr, a.HarmonizedReward): hr = hr.env\np = hr.course_params\n'
          'if hr.reward_mode != "task" or (p["K_P"], p["G"], p["C"], p["c_rem"], p["F"]) != (80.0, 200.0, 500.0, 1.0, 800.0):\n'
          '    bad.append("reward=%s %s" % (hr.reward_mode, p))\n'
          'if sc == "S8" and not a.task_s8_counter_applied(e.unwrapped, "pas"): bad.append("S8 catch-counter fix not applied")\n'
          'e.reset(seed=1)\n'
          '_, _r, _t, _tr, info = e.step(np.zeros(s.shape, np.float32))\n'
          'if "harm_course_terms" not in info: bad.append("no per-step terms in info")\n'
          'ALLOWED = @@ALLOWED@@   # MADE from check_stage11_run.HASH[("pas", sc, "@@ALGO@@")] by make_task_scripts.py, never edited by hand\n'
          'if sc not in ALLOWED: bad.append("no admitted hash for pas %s @@ALGO@@ (the task arm has @@SCS@@)" % sc)\n'
          'elif c["contract_hash"] not in ALLOWED[sc]: bad.append("contract_hash %s is not an admitted hash for pas %s: %s" % (c["contract_hash"], sc, ALLOWED[sc]))\n'
          'if info.get("harm_T") != e.unwrapped._max_episode_steps: bad.append("harm_T=%s, env horizon %s" % (info.get("harm_T"), e.unwrapped._max_episode_steps))\n'
          'e.close()\n'
          'print(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s T=%s task K_P=%s G=%s C=%s c_rem=%s F=%s" % (c["contract_hash"], type(e.unwrapped).__name__, s.shape, info.get("harm_T"), p["K_P"], p["G"], p["C"], p["c_rem"], p["F"])))\n'
          ).replace("@@ALLOWED@@", repr(admitted_hashes(algo))).replace("@@ALGO@@", algo).replace("@@SCS@@", " ".join(TASK_SCENARIOS))),
    ]


COMMON_LAUNCHER = [
    ('export -f reward_mode_for n_train_envs cur_cpus\n', 'export -f reward_mode_for n_train_envs cur_cpus verify_server_ports\n'),
    ('SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"\n', 'SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"\n' + '\nPAS_PORT_BASE="${PAS_PORT_BASE:-}"\nif [ "${MODE:-run}" = run ] && [ -z "$PAS_PORT_BASE" ]; then echo "REFUSE: set PAS_PORT_BASE: the port range of this lane, disjoint from every other pas script (trial: TD3 10300, PPO 10400)"; exit 1; fi   # run mode only: stop_all needs none\nPRE_BASE=$((${PAS_PORT_BASE:-0} - 10))\nverify_server_ports() {   # B1 (launch audit): every services port of servers.json must be listened on by a process of the RECORDED server group, not by another server\n  python3 - "$1" <<\'PYV\'\nimport json, os, re, subprocess, sys\nrec = json.load(open(os.path.join(sys.argv[1], "servers.json")))["servers"]\nbad = []\nfor sv in rec:\n    out = subprocess.run(["ss", "-Hltnp", "sport = :%d" % sv["services"]], capture_output=True, text=True).stdout\n    pids = [int(x) for x in re.findall(r"pid=(\\d+)", out)]\n    if not pids:\n        bad.append("port %d: nobody visible listens (or not ours)" % sv["services"])\n    for pid in pids:\n        try:\n            g = os.getpgid(pid)\n        except ProcessLookupError:\n            continue\n        if g != sv["pgid"]:\n            bad.append("port %d is listened on by pid %d (group %d), not by the recorded server group %d" % (sv["services"], pid, g, sv["pgid"]))\nif bad:\n    print("PORT OWNERSHIP FAILED: " + "; ".join(bad))\n    sys.exit(1)\nPYV\n}\n'),
    ('--base 9090 --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }',
     '--base "$PRE_BASE" --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }\n'
     '  verify_server_ports "$PRE_DIR" || { "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1; echo "REFUSE: preflight server ports are not owned by the recorded servers"; exit 1; }'),
    ('  base=$((9100 + 12 * idx))\n', '  base=$((PAS_PORT_BASE + 12 * idx))\n'),
    ('if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1; then',
     'if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1 || ! verify_server_ports "$sdir" >> "$OUT/logs/$run.servers.log" 2>&1; then'),
    ("PGID_DIR=\"${PGID_DIR:-$HOME/uav_pas/runs/.pgids}\"", "PGID_DIR=\"${PGID_DIR:?set PGID_DIR: the task arm writes nothing under ~/uav_pas/runs}\""),
    ('reward_mode_for() {   # per-cell reward mode of the reported campaign: absclip on S3/S8 (gpb S3 excepted)\n'
     '  case "$1" in S3|S8) echo absclip ;; *) echo dnorm ;; esac\n'
     '}',
     'reward_mode_for() {   # the task arm trains every scenario on the task reward (constants fixed in the hub)\n'
     '  echo task\n'
     '}'),
    ('[ -s "$QUEUE" ] || { echo "REFUSE: QUEUE=$QUEUE is missing or empty"; exit 1; }\n',
     '[ -s "$QUEUE" ] || { echo "REFUSE: QUEUE=$QUEUE is missing or empty"; exit 1; }\n'
     'for _sc in $(cut -d\'|\' -f1 "$QUEUE" | sort -u); do\n'
     '  case "$_sc" in S5|S7|S8) ;; *) echo "REFUSE: the task arm has S5 S7 S8 only (queue has $_sc)"; exit 1 ;; esac\n'
     'done\n'),
    ('echo "PAS PILOT $ALGO: $(wc -l', 'echo "PAS TASK $ALGO (reward task, constants fixed): $(wc -l'),
    ('echo "PAS PILOT $ALGO COMPLETE $(date)"', 'echo "PAS TASK $ALGO COMPLETE $(date)"'),
]

PPO_LAUNCHER = [
    ("#!/bin/bash\n# ProjectAirSim (pas) pilot launcher",
     "#!/bin/bash\n"
     "# TASK-ARM COPY of training/pas/pas_pilot.sh, MADE by training/pas/make_task_scripts.py -- never edited by hand.\n"
     "# Delta: PPO only; queue scenarios S5/S7/S8 only; reward mode task (the constants are fixed in the hub, no magnitude on the trainer line); the pre-flight\n"
     "# builds the TASK env through the hub and checks reward_mode, the five constants, one step with the per-step terms and harm_T, and REFUSES unless the\n"
     "# printed contract hash is the one admitted for that scenario (ALLOWED, a literal MADE from check_stage11_run.HASH).\n"
     "# ProjectAirSim (pas) pilot launcher"),
    ('ALGO="${ALGO:-ppo}"\n',
     'ALGO="${ALGO:-ppo}"\n'
     '[ "$ALGO" = ppo ] || { echo "REFUSE: pas_pilot_task.sh is PPO only (ALGO=$ALGO)"; exit 1; }\n'),
    ('OUT="${OUT:-$HOME/uav_pas/runs/pas_pilot}"', 'OUT="${OUT:?set OUT: the task arm has no default tree}"'),
    ("grep -qE 'pas_pilot\\.sh|pas_score\\.sh|pas_rescore_spread\\.sh'",
     "grep -qE 'pas_pilot\\.sh|pas_score\\.sh|pas_rescore_spread\\.sh|pas_pilot_task\\.sh|pas_score_task\\.sh'"),
    ('echo "pas_pilot.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"', 'echo "pas_pilot_task.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"'),
    ('--seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --device cpu --spawn_jitter "$JIT" \\',
     '--seed "$seed" --timesteps "$STEPS" --reward_mode "$rm" --device cpu --spawn_jitter "$JIT" \\'),   # unchanged: no magnitude flag under task
] + COMMON_LAUNCHER + _preflight_subs("ppo")

TD3_LAUNCHER = [
    ("#!/bin/bash\n# pas_pilot_td3.sh -- MADE by",
     "#!/bin/bash\n"
     "# TASK-ARM COPY of training/pas/pas_pilot_td3.sh, MADE by training/pas/make_task_scripts.py -- never edited by hand.\n"
     "# Delta: queue scenarios S5/S7/S8 only; reward mode task (constants fixed in the hub); the pre-flight builds the TASK env through the hub and REFUSES unless the\n"
     "# printed contract hash is the one admitted for that scenario (ALLOWED, a literal MADE from check_stage11_run.HASH). TD3 only, OUT required, CPUS required.\n"
     "# pas_pilot_td3.sh -- MADE by"),
    ('echo "pas_pilot_td3.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"', 'echo "pas_pilot_task_td3.sh OUT=$OUT" > "$PGID_DIR/launcher.$MY_PGID"'),
] + COMMON_LAUNCHER + _preflight_subs("td3")


GPU_SOURCE = "pas_pilot_td3_course_gpu.sh"      # the audited pas TD3 GPU-update COURSE launcher, copied verbatim from host_A ~/uav_pas_td3gpu_r3/training/pas/ (sha256 pinned below)
GPU_SOURCE_SHA = "cc19486b7ba57479"

GPU_VERIFY = """
verify_server_ports() {   # B1 (launch audit): every services port of servers.json must be listened on by a process of the RECORDED server group, not by another server
  python3 - "$1" <<'PYV'
import json, os, re, subprocess, sys
rec = json.load(open(os.path.join(sys.argv[1], "servers.json")))["servers"]
bad = []
for sv in rec:
    out = subprocess.run(["ss", "-Hltnp", "sport = :%d" % sv["services"]], capture_output=True, text=True).stdout
    pids = [int(x) for x in re.findall(r"pid=(\\d+)", out)]
    if not pids:
        bad.append("port %d: nobody visible listens (or not ours)" % sv["services"])
    for pid in pids:
        try:
            g = os.getpgid(pid)
        except ProcessLookupError:
            continue
        if g != sv["pgid"]:
            bad.append("port %d is listened on by pid %d (group %d), not by the recorded server group %d" % (sv["services"], pid, g, sv["pgid"]))
if bad:
    print("PORT OWNERSHIP FAILED: " + "; ".join(bad))
    sys.exit(1)
PYV
}
"""

GPU_LAUNCHER = [
    ('export -f reward_mode_for n_train_envs cur_cpus mem_gate ready_wait', 'export -f reward_mode_for n_train_envs cur_cpus mem_gate ready_wait verify_server_ports'),
    ("#!/bin/bash\n# pas_pilot_td3_course_gpu.sh -- MADE by",
     "#!/bin/bash\n"
     "# TASK-ARM COPY of the pas TD3 GPU-update COURSE launcher (pas_pilot_td3_course_gpu.sh, sha256 cc19486b...), MADE by training/pas/make_task_scripts.py -- never edited by hand.\n"
     "# Delta: queue scenarios S5/S7/S8 (GPU-update arm cudaupd: S7 follows its own course-arm cell, S5 and S8 follow the seeds 2-5 cells pas_td3gpu_h_a2; the PI 2026-11-07 pas GPU go restarted S5 and S8 seed 1 on it); reward mode task (the constants are fixed in the hub,\n"
     "# no magnitude on the trainer line); the pre-flight builds the TASK env and REFUSES unless the printed contract hash is the one admitted; PGID_DIR and MEMGATE_LOCK are required inputs inside the trial tree;\n"
     "# the server start is followed by a port-ownership check. Everything else (DEVICE/GPU/PORT_BASE required, GPU pre-flight, memory gate, side record) is the audited launcher, line for line.\n"
     "# pas_pilot_td3_course_gpu.sh -- MADE by"),
    ("KP=80; FF=800                                  # fixed, not overridable: the arm is defined by these\n", "# (task arm: the five constants are fixed in the hub; there is no magnitude here)\n"),
    ("LAUNCHER_NAME=pas_pilot_td3_course_gpu.sh\n", "LAUNCHER_NAME=pas_pilot_task_td3_gpu.sh\n"),
    ("export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR DEVICE GPU PORT_BASE CVD LAUNCHER_NAME KP FF", "export ALGO PAR STEPS JIT OUT MSC PY SRV PGID_DIR DEVICE GPU PORT_BASE CVD LAUNCHER_NAME"),
    ("  case \"$_sc\" in S4|S6|S7) ;; *) echo \"REFUSE: the course arm has S4 S6 S7 only (queue has '$_sc')\"; exit 1 ;; esac\n",
     "  case \"$_sc\" in S5|S7|S8) ;; *) echo \"REFUSE: the GPU task launcher has S5 S7 S8 only (queue has '$_sc')\"; exit 1 ;; esac\n"),
    ('  case "$PORT_BASE" in 9700|9800|9900) ;; *) echo "REFUSE: PORT_BASE must be 9700, 9800 or 9900 (PORT_BASE=\'$PORT_BASE\')"; exit 1 ;; esac', '  case "$PORT_BASE" in 10900|11100|12[2-9]00|13[01]00) ;; *) echo "REFUSE: PORT_BASE must be 10900 (S7 lane) or 11100 (S5/S8 lane) in the seed-1 trial, 12200 + 100k, k = 0..9 in the seeds 2-5 arm (12200, 12300 ... 13100: one block of 100 per concurrent single-run launcher): ranges that no other pas script uses (PORT_BASE=\'$PORT_BASE\')"; exit 1 ;; esac'),
    # seeds 2-5 (maintainer 2026-11-08): MEM_GATE_MODE=external replaces the fixed 30 GiB check by an external command MEM_GATE_CMD <run> <job GiB> that blocks until the start is allowed (it runs inside the launcher's existing per-host lock and settle); the default (builtin) is the audited 30 GiB / 4 GiB swap gate, unchanged
    ('mem_gate() {   # mem_gate <run>: return only when MemAvailable >= floor AND swap used < cap; polls, logs, never gives up\n  local run="$1" t0 waited warned=0 st avail swap ok msg\n',
     'mem_gate() {   # mem_gate <run>: return only when MemAvailable >= floor AND swap used < cap; polls, logs, never gives up\n  local run="$1" t0 waited warned=0 st avail swap ok msg\n'
     '  case "${MEM_GATE_MODE:-builtin}" in builtin) ;; external) [ -x "${MEM_GATE_CMD:-}" ] || { echo "REFUSE: MEM_GATE_MODE=external needs an executable MEM_GATE_CMD (\'${MEM_GATE_CMD:-}\')"; exit 1; }; echo "$(date +%FT%T) mem_gate external: $MEM_GATE_CMD $run" >> "$OUT/logs/$run.memwait.log"; "$MEM_GATE_CMD" "$run" "${MEM_GATE_GIB:-7}" "${MEM_GATE_SERVERS:-1}" >> "$OUT/logs/$run.memwait.log" 2>&1 || { echo "REFUSE: the external memory gate refused $run"; exit 1; }; return 0 ;; *) echo "REFUSE: MEM_GATE_MODE must be builtin or external (\'${MEM_GATE_MODE}\')"; exit 1 ;; esac\n'),
    ('and PORT_BASE (9700|9800|9900) are REQUIRED', 'and PORT_BASE (10900 or 11100 in the task arm) are REQUIRED'),
    ('PGID_DIR="${PGID_DIR:-$HOME/uav_pas/runs/.pgids}"', 'PGID_DIR="${PGID_DIR:?set PGID_DIR: the task arm writes nothing under ~/uav_pas/runs}"'),
    ('MEMGATE_LOCK="${MEMGATE_LOCK:-$HOME/uav_pas/runs/.memgate.lock}"', 'MEMGATE_LOCK="${MEMGATE_LOCK:?set MEMGATE_LOCK: a file inside the trial tree}"'),
    ('SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"\n', 'SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"\n' + GPU_VERIFY),
    ("reward_mode_for() {   # the course arm trains every scenario on the course reward\n  echo course\n", "reward_mode_for() {   # the task arm trains every scenario on the task reward (constants fixed in the hub)\n  echo task\n"),
    ('echo "pas_pilot_td3_course_gpu.sh OUT=$OUT DEVICE=$DEVICE GPU=$GPU PORT_BASE=$PORT_BASE"', 'echo "pas_pilot_task_td3_gpu.sh OUT=$OUT DEVICE=$DEVICE GPU=$GPU PORT_BASE=$PORT_BASE"'),
    ('--base $((PORT_BASE + 90)) --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }',
     '--base $((PORT_BASE + 90)) --cpus "$(cur_cpus)" >/dev/null || { echo "REFUSE: preflight server $sc"; exit 1; }\n'
     '  verify_server_ports "$PRE_DIR" || { "$PY" "$SRV" stop --dir "$PRE_DIR" >/dev/null 2>&1; echo "REFUSE: preflight server ports are not owned by the recorded servers"; exit 1; }'),
    ('e = a.build_env("pas", sc, algo, "course", False, 1, 0, spawn_jitter=0.1, course_params={"K_P": 80.0, "F": 800.0})\n', 'e = a.build_env("pas", sc, algo, "task", False, 1, 0, spawn_jitter=0.1)\n'),
    ('if hr.reward_mode != "course" or (p["K_P"]', 'if hr.reward_mode != "task" or (p["K_P"]'),
    ('if "harm_course_terms" not in info: bad.append("no course terms in info")\n', 'if "harm_course_terms" not in info: bad.append("no per-step terms in info")\n'),
    ("ALLOWED = {'S4': ['be383a5f1fa8ca26'], 'S6': ['a6baa81576c05cd0'], 'S7': ['6d59fb67954f3597']}   # MADE from check_stage11_run.HASH[(\"pas\", sc, \"ppo\")] by make_pilot_td3_gpu.py, never edited by hand\n",
     "ALLOWED = %s   # MADE from check_stage11_run.HASH[(\"pas\", sc, \"td3\")] by make_task_scripts.py, never edited by hand\n"),
    ('if sc not in ALLOWED: bad.append("no admitted hash for pas %s td3 (the course arm has S4 S6 S7)" % sc)', 'if sc not in ALLOWED: bad.append("no admitted hash for pas %s td3 (the GPU task launcher has S5 S7 S8)" % sc)'),
    ('print(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s T=%s K_P=%s F=%s" % (c["contract_hash"], type(e.unwrapped).__name__, s.shape, info.get("harm_T"), p["K_P"], p["F"])))',
     'print(("BAD " + "; ".join(bad)) if bad else ("OK %s %s %s T=%s task K_P=%s G=%s C=%s c_rem=%s F=%s" % (c["contract_hash"], type(e.unwrapped).__name__, s.shape, info.get("harm_T"), p["K_P"], p["G"], p["C"], p["c_rem"], p["F"])))'),
    ('if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1; then',
     'if ! "$PY" "$SRV" start --dir "$sdir" --n "$n" --base "$base" --cpus "$cpus" > "$OUT/logs/$run.servers.log" 2>&1 || ! verify_server_ports "$sdir" >> "$OUT/logs/$run.servers.log" 2>&1; then'),
    (' --reward_mode "$rm" --course_K_P "$KP" --course_F "$FF" --device "$DEVICE"', ' --reward_mode "$rm" --device "$DEVICE"'),
    ('echo "PAS COURSE TD3 (K_P $KP, F $FF) [pas_pilot_td3_course_gpu.sh DEVICE', 'echo "PAS TASK TD3 (reward task, constants fixed) [pas_pilot_task_td3_gpu.sh DEVICE'),
    ('echo "PAS COURSE TD3 COMPLETE $(date)"', 'echo "PAS TASK TD3 COMPLETE $(date)"'),
]

SCORER_SUBS = [
    ('SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"\n', 'SRV="${SRV:-$UAV_ROOT/training/pas/pas_servers.py}"\n' + '\nSCORE_PORT_BASE="${SCORE_PORT_BASE:?set SCORE_PORT_BASE: the port range of the scoring lane (trial: 10600)}"\nverify_server_ports() {   # B1 (launch audit): every services port of servers.json must be listened on by a process of the RECORDED server group, not by another server\n  python3 - "$1" <<\'PYV\'\nimport json, os, re, subprocess, sys\nrec = json.load(open(os.path.join(sys.argv[1], "servers.json")))["servers"]\nbad = []\nfor sv in rec:\n    out = subprocess.run(["ss", "-Hltnp", "sport = :%d" % sv["services"]], capture_output=True, text=True).stdout\n    pids = [int(x) for x in re.findall(r"pid=(\\d+)", out)]\n    if not pids:\n        bad.append("port %d: nobody visible listens (or not ours)" % sv["services"])\n    for pid in pids:\n        try:\n            g = os.getpgid(pid)\n        except ProcessLookupError:\n            continue\n        if g != sv["pgid"]:\n            bad.append("port %d is listened on by pid %d (group %d), not by the recorded server group %d" % (sv["services"], pid, g, sv["pgid"]))\nif bad:\n    print("PORT OWNERSHIP FAILED: " + "; ".join(bad))\n    sys.exit(1)\nPYV\n}\n'),
    ('"$PY" "$SRV" start --dir "$SDIR" --n 1 --base 9500 --cpus "$CPUS" >/dev/null || { echo "  server start failed"; flock -u 9; exec 9>&-; return 1; }',
     '"$PY" "$SRV" start --dir "$SDIR" --n 1 --base "$SCORE_PORT_BASE" --cpus "$CPUS" >/dev/null && verify_server_ports "$SDIR" || { echo "  server start/ownership failed"; "$PY" "$SRV" stop --dir "$SDIR" >/dev/null 2>&1; flock -u 9; exec 9>&-; return 1; }'),
    ("#!/bin/bash\n# Score finished pas runs",
     "#!/bin/bash\n"
     "# TASK-ARM COPY of training/pas/pas_score.sh, MADE by training/pas/make_task_scripts.py -- never edited by hand.\n"
     "# Delta: scenarios S5/S7/S8 only; every run is scored under the task reward (ablation_eval reads the reward mode and constants back from the run's meta.json);\n"
     "# the same two checkpoint rules and eval side records.\n"
     "# Score finished pas runs"),
    ('SCEN="${SCEN:?e.g. \'S1 S2 S3\'}"; SEEDS="${SEEDS:-1 2 3}"; ALGO="${ALGO:-ppo}"\n',
     'SCEN="${SCEN:?e.g. \'S5 S7 S8\'}"; SEEDS="${SEEDS:-1 2 3}"; ALGO="${ALGO:-ppo}"\n'
     'for _sc in $SCEN; do case "$_sc" in S5|S7|S8) ;; *) echo "REFUSE: the task arm has S5 S7 S8 only (SCEN has $_sc)"; exit 1 ;; esac; done\n'),
    ('echo "scorer $0" > "$PGID_DIR/scorer.$MY_PGID"', 'echo "scorer $0 (task)" > "$PGID_DIR/scorer.$MY_PGID"'),
    ('reward_mode_for() { case "$1" in S3|S8) echo absclip ;; *) echo dnorm ;; esac; }', 'reward_mode_for() { echo task; }'),
    ("PGID_DIR=\"${PGID_DIR:-$HOME/uav_pas/runs/.pgids}\"", "PGID_DIR=\"${PGID_DIR:?set PGID_DIR: the task arm writes nothing under ~/uav_pas/runs}\""),
    ('exec 9>"$HOME/uav_pas/runs/.pas_eval_slot.lock"; flock 9', 'exec 9>"${SLOT_LOCK:?set SLOT_LOCK: a file inside the trial tree}"; flock 9'),
    # seeds 2-5 (maintainer 2026-11-08): an OPTIONAL external gate before each evaluation server start. SCORE_GATE_CMD <run.v<rule>> <job GiB> <new Blocks servers> blocks (it runs while this scorer holds the eval slot) until the start is allowed; a refusal returns the attempt unused.
    # With SCORE_GATE_CMD unset (every earlier scorer) nothing changes.
    ('  "$PY" "$SRV" start --dir "$SDIR" --n 1 --base "$SCORE_PORT_BASE" --cpus "$CPUS" >/dev/null && verify_server_ports',
     '  if [ -n "${SCORE_GATE_CMD:-}" ]; then   # seeds 2-5: external memory gate before the server start\n'
     '    { [ -x "$SCORE_GATE_CMD" ] && "$SCORE_GATE_CMD" "$run.v$rule" "${SCORE_GATE_GIB:?set SCORE_GATE_GIB with SCORE_GATE_CMD}" "${SCORE_GATE_SERVERS:-1}"; } || { echo "  score gate refused $run v${rule}rule"; echo "$n" > "$att"; flock -u 9; exec 9>&-; return 1; }\n'
     '  fi\n'
     '  "$PY" "$SRV" start --dir "$SDIR" --n 1 --base "$SCORE_PORT_BASE" --cpus "$CPUS" >/dev/null && verify_server_ports'),
]


def apply(text, subs, name):
    for i, (old, new) in enumerate(subs, 1):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{name}: substitution {i} matches {n} times (want exactly 1): {old[:80]!r}")
        text = text.replace(old, new)
    return text


def gpu_launcher():
    import hashlib
    src = open(os.path.join(HERE, GPU_SOURCE), newline="").read()
    if hashlib.sha256(src.encode()).hexdigest()[:16] != GPU_SOURCE_SHA:
        raise SystemExit("REFUSE: %s sha256 %s != pinned %s" % (GPU_SOURCE, hashlib.sha256(src.encode()).hexdigest()[:16], GPU_SOURCE_SHA))
    subs = [(a, (b % repr({k: admitted_hashes("td3")[k] for k in ("S5", "S7", "S8")}) if "ALLOWED = %s" in b else b)) for a, b in GPU_LAUNCHER]
    return apply(src, subs, GPU_SOURCE)


def make():
    out = {}
    for src, dst, subs in (("pas_pilot.sh", "pas_pilot_task.sh", PPO_LAUNCHER), ("pas_pilot_td3.sh", "pas_pilot_task_td3.sh", TD3_LAUNCHER),
                           ("pas_score.sh", "pas_score_task.sh", SCORER_SUBS)):
        out[dst] = apply(open(os.path.join(HERE, src), newline="").read(), subs, src)
    out["pas_pilot_task_td3_gpu.sh"] = gpu_launcher()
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
