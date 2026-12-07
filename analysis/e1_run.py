#!/usr/bin/env python3
"""E1: re-score the 320 reported FINAL checkpoints with a different eval seed. Evaluation only; stdlib only.

    python3 e1_run.py check   --manifest M                      # manifest and dispatch self-check, runs anywhere
    python3 e1_run.py pin     --manifest M --out ~/uav_e1       # host_A: sha256 of every evaluator and interpreter -> pins.json
    python3 e1_run.py verify-stage --manifest M --out ~/uav_e1 --mirror-manifest FILE   # the 42 staged copies
    taskset -c 20-27 setsid nohup python3 e1_run.py run --phase gate900 --manifest M --out ~/uav_e1 ... &
    python3 e1_run.py stop    --out ~/uav_e1                    # kills only the process group in launcher.pgid (read it first) and docs/specs/2026-10-09-simulator-scoring-design.md 5.5.

Every row is scored by the evaluator that produced its stored payload (the auditor, 2026-10-09), on the checkpoint the
payload names (in place on host_A, or a sha256-verified copy for the 42 rows that live on other hosts), with the stored
payload's own flags and only the eval seed changed. Phase gate900 re-runs seed 900 and must reproduce every stored
field (compare_e1.py); phase seed901 (then seed902, as the decision rule requires) runs a redraw seed. Outputs go to a NEW directory; nothing under ~/v6_*,
~/course_arm/{arm,arm_td3,harness_*}, ~/rescore_il, ~/uav_v6, ~/uav_pas or ~/pas is ever written.
"""
import argparse
import csv
import hashlib
import json
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import os
import sys

HOME = os.path.expanduser("~")
GPU_ID = "1"   # the only card this lane may use; GPU 0 is peer session's (the PI, 2026-10-09)
MSC = HOME + "/uav/experiments/multiseed_campaign"
CPU_PY = {"gpb": HOME + "/uav_v6/DRL-Drones/.venv/bin/python", "cf": HOME + "/uav/cf032-venv/bin/python",
          "fm": HOME + "/uav/fm-venv/bin/python"}
IL_PY = HOME + "/source/il6-venv/bin/python"
TASK = {"S1": "Isaac-Uav-S1-Waypoint-v0", "S2": "Isaac-Uav-S2-RandomWaypoint-v0", "S3": "Isaac-Uav-S3-Figure8-v0",
        "S4": "Isaac-Uav-S4-GateRacing-v0", "S5": "Isaac-Uav-S5-ObstacleNav-v0",
        "S6": "Isaac-Uav-S6-ObstacleGateRacing-v0", "S7": "Isaac-Uav-S7-MazeNavigation-v0",
        "S8": "Isaac-Uav-S8-DynamicPursuit-v0"}
# name -> (evaluator path, first 16 hex of its sha256, working directory). The prefixes come from the auditor's E1 answers
# (2026-10-09) and the payloads' own `scorer` fields; the full hashes are written to pins.json by `pin` and re-checked
# before every run.
SCRIPTS = {
    "cpu_harm": (MSC + "/ablation_eval.py", "4209f20e1cb174ba", MSC),
    "course_ppo": (HOME + "/course_arm/harness_f800/ablation_eval.py", "c646959e53a4b3cb", HOME + "/course_arm"),
    "course_td3": (HOME + "/course_arm/harness_td3/ablation_eval.py", "e2851029c19245fa", HOME + "/course_arm"),
    "course_ppo_s7nc": (HOME + "/course_arm/harness_f800_s7nc/ablation_eval.py", "8a8f34dc2cc7e506", HOME + "/course_arm"),
    "course_td3_s7nc": (HOME + "/course_arm/harness_td3_s7nc/ablation_eval.py", "87b0b427f9a6c337", HOME + "/course_arm"),
    "il_harm": (HOME + "/rescore_il/eval_v6_isaac_sb3.py", "2e129e3fbaf98960", HOME + "/rescore_il"),
    "il_harm_s8": (HOME + "/uav_v6/eval_v6_isaac_sb3.py", "226c9a1abcbb73b9", HOME + "/uav_v6"),
    "il_course": (HOME + "/course_arm/il_f800/eval_v6_isaac_sb3.py", "8d2cfff8b373921f", HOME + "/course_arm/il_f800"),
}
HOSTS = {"host_A", "ai-host?", "host_C", "host_F"}
SHAPE = {("harm", s, a): 25 for s in ("gpb", "cf", "fm", "il") for a in ("ppo", "td3")}
SHAPE.update({("course", s, a): 15 for s in ("gpb", "cf", "fm", "il") for a in ("ppo", "td3")})
COLUMNS = ["cell", "seed", "arm", "host", "ckpt", "stored_payload", "scorer_path", "scorer_sha256", "reward_mode",
           "eval_seed", "episodes", "jitter", "contract_hash"]


class Refuse(Exception):
    pass


def parts(row):
    sim, sc, al = row["cell"].split("_")
    return sim, sc, al


SEED_PHASE = re.compile(r"^seed(9\d\d)$")


def seed_of(phase):
    """900 for gate900 and repeat900; N for seedN (9NN, never 900); anything else refuses."""
    if phase in ("gate900", "repeat900"):
        return 900
    m = SEED_PHASE.match(phase)
    if m and int(m.group(1)) != 900:
        return int(m.group(1))
    raise Refuse(f"phase {phase}")


def run_name(row):
    return f"{row['cell']}_s{row['seed']}"


def load_manifest(path):
    """The 320 rows, or Refuse. A short file, a checkpoint that is not a final model, a different eval seed, episode
    count or jitter, a duplicate row or an unknown host all refuse."""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != COLUMNS:
            raise Refuse(f"manifest columns {rd.fieldnames}")
        rows = list(rd)
    if len(rows) != 320:
        raise Refuse(f"manifest has {len(rows)} rows, want 320")
    seen, count = set(), {}
    for r in rows:
        key = (r["cell"], r["seed"])
        if key in seen:
            raise Refuse(f"duplicate row {key}")
        seen.add(key)
        sim, sc, al = parts(r)
        if not r["ckpt"].endswith("/final_model.zip"):
            raise Refuse(f"{run_name(r)}: ckpt {r['ckpt']} is not a final model")
        if (r["eval_seed"], r["episodes"], r["jitter"]) != ("900", "100", "0.1"):
            raise Refuse(f"{run_name(r)}: stored eval flags {r['eval_seed']}/{r['episodes']}/{r['jitter']}")
        if r["host"] not in HOSTS:
            raise Refuse(f"{run_name(r)}: host {r['host']}")
        count[(r["arm"], sim, al)] = count.get((r["arm"], sim, al), 0) + 1
    if count != SHAPE:
        raise Refuse(f"rows per arm/stack/algorithm {count}")
    return rows


def family(row):
    """Which evaluator scores this row: name, interpreter, script, working directory and sha256 prefix."""
    sim, sc, al = parts(row)
    if sim != "il":
        if row["arm"] == "harm":
            name = "cpu_harm"
        else:
            name = "course_ppo" if al == "ppo" else "course_td3"
            if sc == "S7":
                name += "_s7nc"
        py = CPU_PY[sim]
    else:
        py = IL_PY
        name = "il_course" if row["arm"] == "course" else ("il_harm_s8" if sc == "S8" else "il_harm")
    script, sha, cwd = SCRIPTS[name]
    return {"name": name, "py": py, "script": script, "sha16": sha, "cwd": cwd, "il": sim == "il"}


def ckpt_for(row, ckroot):
    """Where the checkpoint is read from: in place on host_A, else the staged copy under ckroot/<host group>/."""
    if row["ckpt"].startswith(HOME + "/") or row["ckpt"].startswith("/<home-A>/"):
        return row["ckpt"]
    if not row["ckpt"].startswith("/<home-B>/"):
        raise Refuse(f"{run_name(row)}: unexpected checkpoint path {row['ckpt']}")
    group = "host_C" if row["host"] == "host_C" else "host_F"
    return os.path.join(ckroot, group, row["ckpt"][len("/<home-B>/"):])


def argv(row, seed, out, ck):
    f = family(row)
    sim, sc, al = parts(row)
    common = ["--episodes", "100", "--seed", str(seed), "--spawn_jitter", "0.1", "--out", out]
    if f["il"]:
        return [f["py"], f["script"], "--task", TASK[sc], "--algo", al, "--ckpt", ck] + common
    return [f["py"], f["script"], "--sim", sim, "--scenario", sc, "--algo", al, "--ckpt", ck,
            "--reward_mode", row["reward_mode"]] + common


def env_for(row):
    """The environment of the original scorers (v6_stage11_score.sh, rescore_launch.sh, course_arm_il.sh), with the GPU
    pinned: card 1 for IsaacLab, none for the CPU stacks. OPENBLAS_CORETYPE is removed (the originals ran with it unset)."""
    e = {k: v for k, v in os.environ.items() if k != "OPENBLAS_CORETYPE"}
    f = family(row)
    sim, sc, al = parts(row)
    e["UAV_ROOT"] = HOME + "/uav_v6"
    if f["il"]:
        e["OMNI_KIT_ACCEPT_EULA"] = "YES"
        e["CUDA_VISIBLE_DEVICES"] = GPU_ID
        if row["arm"] == "harm" and al == "td3":    # v6_stage11_score.sh adds these for IsaacLab TD3
            e.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", SCIPY_ARRAY_API="1",
                     LD_LIBRARY_PATH=HOME + "/uav_v6/deps/lib:" + e.get("LD_LIBRARY_PATH", ""))
    else:
        e.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", SCIPY_ARRAY_API="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                 JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
                 LD_LIBRARY_PATH=HOME + "/uav_v6/deps/lib:" + e.get("LD_LIBRARY_PATH", ""))
    return e


# ---------------------------------------------------------------------------------------- headline and stored payload
HEAD = {"S3": "track_success_rate_gated", "S8": "catch_success_rate"}
S7NC_DIR = "analysis/inputs/probes/course_arm/rescore_s7/data/final"


def headline_key(row):
    """The metric the paper reports for this row (emit_v6_tables: Reach/Track/Catch, course completion, S7 contact-free)."""
    sim, sc, al = parts(row)
    if row["arm"] == "course":
        return "completion_rate_nocontact" if (sc == "S7" and sim != "il") else "completion_rate"
    return HEAD.get(sc, "reach_success_rate")


def stored_path(row):
    """The stored payload the gate compares with. The 30 CPU course S7 rows are the Stage 12 contact-free re-score
    payloads: the manifest's own stored_payload column points at the older course-arm payload, which has neither the
    contact fields nor the s7nc scorer (found 2026-10-09 when writing the gate; the auditor told)."""
    if family(row)["name"].endswith("_s7nc"):
        return f"{S7NC_DIR}/{run_name(row)}.json"
    return row["stored_payload"]


# ------------------------------------------------------------------------------------------------ hashing, pins
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pin(out, pythons=None):
    """Write out/pins.json: the full sha256 of every evaluator (each must start with its expected prefix), the two
    E1 tools, and whether each interpreter exists. Refuses on a missing file or a prefix mismatch."""
    pins = {"scripts": {}, "pythons": {}, "tools": {}}
    for name, (path, prefix, _) in SCRIPTS.items():
        if not os.path.isfile(path):
            raise Refuse(f"evaluator {name} missing: {path}")
        sha = sha256_file(path)
        if not sha.startswith(prefix):
            raise Refuse(f"evaluator {name}: sha256 {sha[:16]} does not start with the expected {prefix}")
        pins["scripts"][name] = {"path": path, "sha256": sha}
    for py in (list(CPU_PY.values()) + [IL_PY]) if pythons is None else pythons:
        if not os.access(py, os.X_OK):
            raise Refuse(f"interpreter missing: {py}")
        pins["pythons"][py] = True
    here = os.path.dirname(os.path.abspath(__file__))
    for tool in ("compare_e1.py", "e1_run.py"):
        pins["tools"][tool] = sha256_file(os.path.join(here, tool))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pins.json"), "w", encoding="utf-8") as f:
        json.dump(pins, f, indent=1, sort_keys=True)
    return pins


def check_pins(out):
    path = os.path.join(out, "pins.json")
    if not os.path.isfile(path):
        raise Refuse(f"{path} missing: run `pin` first and have it audited")
    pins = json.load(open(path, encoding="utf-8"))
    for name, rec in pins["scripts"].items():
        if not os.path.isfile(rec["path"]) or sha256_file(rec["path"]) != rec["sha256"]:
            raise Refuse(f"evaluator {name} changed since it was pinned: {rec['path']}")
    here = os.path.dirname(os.path.abspath(__file__))
    for tool, sha in pins["tools"].items():
        if sha256_file(os.path.join(here, tool)) != sha:
            raise Refuse(f"{tool} changed since it was pinned")
    return pins


# --------------------------------------------------------------------------------------------------- staging
def mirror_hashes(mirror):
    """{ 'group/relpath': sha256 } from every MANIFEST*.sha256 under the mirror's host directories."""
    idx = {}
    for group in sorted(os.listdir(mirror)):
        gd = os.path.join(mirror, group)
        if not os.path.isdir(gd):
            continue
        for f in sorted(os.listdir(gd)):
            if f.startswith("MANIFEST") and f.endswith(".sha256"):
                for line in open(os.path.join(gd, f), encoding="utf-8"):
                    h, _, rel = line.rstrip("\n").partition("  ")
                    if len(h) == 64 and rel:
                        idx[f"{group}/{rel}"] = h
    return idx


def stage_tree(rows, mirror, dest, repo=None):
    """Build dest/ with the 42 off-host_A finals (and their meta.json) copied from the local mirror, each checked against
    the mirror host's own MANIFEST sha256; with repo=, also dest/stored/<run>.json for every row. Writes dest/SHA256SUMS.
    Returns the number of checkpoint files staged."""
    import shutil
    idx = mirror_hashes(mirror)
    sums, n = [], 0
    for r in rows:
        ck = ckpt_for(r, "/CK")
        if ck == r["ckpt"]:
            continue
        rel = ck[len("/CK/"):]
        for fname in ("final_model.zip", "meta.json"):
            relf = os.path.join(os.path.dirname(rel), fname)
            src = os.path.join(mirror, relf)
            if not os.path.isfile(src):
                raise Refuse(f"{run_name(r)}: {src} missing in the mirror")
            sha = sha256_file(src)
            if idx.get(relf) != sha:
                raise Refuse(f"{run_name(r)}: {relf} sha256 {sha[:16]} is not the host manifest's {str(idx.get(relf))[:16]}")
            dst = os.path.join(dest, "ckpt", relf)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            sums.append(f"{sha}  ckpt/{relf}")
            n += 1
    if repo is not None:
        for r in rows:
            src = os.path.join(repo, stored_path(r))
            if not os.path.isfile(src):
                raise Refuse(f"{run_name(r)}: stored payload {src} missing")
            dst = os.path.join(dest, "stored", run_name(r) + ".json")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            sums.append(f"{sha256_file(dst)}  stored/{run_name(r)}.json")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "SHA256SUMS"), "w", encoding="utf-8") as f:
        f.write("\n".join(sums) + "\n")
    return n


def verify_stage(rows, dest, ckroot=None):
    """Defects (empty = fine): every file in dest/SHA256SUMS exists with its recorded sha256."""
    bad = []
    sums = os.path.join(dest, "SHA256SUMS")
    if not os.path.isfile(sums):
        return [f"{sums} missing"]
    for line in open(sums, encoding="utf-8"):
        h, _, rel = line.rstrip("\n").partition("  ")
        p = os.path.join(dest, rel)
        if not os.path.isfile(p):
            bad.append(f"{rel} missing")
        elif sha256_file(p) != h:
            bad.append(f"{rel} sha256 differs from the staged record")
    return bad


def cpu_range(cpus):
    """{20,21,22,27} -> '20-22,27'."""
    xs, out = sorted(cpus), []
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(out)


# -------------------------------------------------------------------------------------------- system probes
class RealSystem:
    def affinity(self):
        return set(os.sched_getaffinity(0))

    def procs(self):
        out = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
                out.append((int(pid), cmd, set(os.sched_getaffinity(int(pid)))))
            except (OSError, ProcessLookupError):
                continue
        return out

    def gpu_apps(self, bus):
        """pids of compute processes on the card with this PCI bus id."""
        txt = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        pids = []
        for line in txt.strip().splitlines():
            pid, _, b = [x.strip() for x in line.partition(",")]
            if b == bus and pid.isdigit():
                pids.append(int(pid))
        return pids

    def group_pids(self, pgid):
        txt = subprocess.run(["ps", "-eo", "pid=,pgid="], capture_output=True, text=True, check=True).stdout
        return {int(a) for a, b in (ln.split() for ln in txt.splitlines() if ln.strip()) if int(b) == pgid}

    def core_types(self, cpus):
        kinds = set()
        for c in cpus:
            try:
                sib = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
            except OSError:
                return "unknown"
            kinds.add("P" if ("," in sib or "-" in sib) else "E")
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def gpus(self):
        txt = subprocess.run(["nvidia-smi", "--query-gpu=index,name,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        res = {}
        for line in txt.strip().splitlines():
            i, name, bus = [x.strip() for x in line.split(",")]
            res[int(i)] = (name, bus)
        return res


def subprocess_runner(cmd, env, cwd, log, timeout):
    with open(log, "wb") as lf:
        try:
            return subprocess.run(cmd, env=env, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 124


GPU_IDENT = {0: ("NVIDIA GeForce RTX 5070 Ti", "00000000:01:00.0"), 1: ("NVIDIA GeForce RTX 5060 Ti", "00000000:06:00.0")}
FORBIDDEN = re.compile(r"^(v6_|course_arm|rescore_il|uav_v6|uav_pas|pas(/|$)|uav(/|$)|source(/|$))")


def group_alive(pgid):
    """True while a LIVE process is left in the process group. A killed child stays a zombie (state Z) until its parent waits;
    it is dead and does not count (found on host_A 2026-10-09: pgrep -g lists zombies)."""
    txt = subprocess.run(["ps", "-eo", "pid=,pgid=,stat="], capture_output=True, text=True).stdout
    for ln in txt.splitlines():
        f = ln.split()
        if len(f) >= 3 and f[1].isdigit() and int(f[1]) == pgid and not f[2].startswith("Z"):
            return True
    return False


class Context:
    def __init__(self, out, par=8, cpus=range(20, 28), runner=subprocess_runner, system=None, use_pins=False,
                 check_ckpts=False, cpu_timeout=7200, il_timeout=1800, environ=None, gpu_wait_h=6, poll=30, sleep=time.sleep):
        self.gpu_wait_h, self.poll, self.sleep = gpu_wait_h, poll, sleep
        self.out, self.par, self.cpus = out, par, set(cpus)
        self.runner, self.system = runner, system or RealSystem()
        self.use_pins, self.check_ckpts = use_pins, check_ckpts
        self.cpu_timeout, self.il_timeout = cpu_timeout, il_timeout
        self.environ = os.environ if environ is None else environ
        self.ckroot = os.path.join(out, "ckpt")
        self.lock = threading.Lock()
        self.pin_sha = {}
        self.core_type = "unknown"


def check_out_dir(path):
    p = os.path.abspath(path)
    rel = os.path.relpath(p, HOME) if p.startswith(HOME + "/") else None
    if rel is not None and FORBIDDEN.match(rel):
        raise Refuse(f"output directory {p} is inside a protected tree")
    if os.path.basename(p) != "uav_e1":
        raise Refuse(f"output directory {p} must be named uav_e1")


def good(path):
    try:
        return "error" not in json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return False


def guards(ctx, rows, phase):
    check_out_dir(ctx.out)
    if "OPENBLAS_CORETYPE" in ctx.environ:
        raise Refuse("OPENBLAS_CORETYPE is set; the original scorers ran with it unset")
    aff = ctx.system.affinity()
    if aff != ctx.cpus:
        raise Refuse(f"affinity {sorted(aff)} is not the CPU set {sorted(ctx.cpus)}: launch under taskset -c")
    for pid, cmd, paff in ctx.system.procs():
        if ("Blocks" in cmd or "--sim pas" in cmd) and paff and (paff & ctx.cpus):
            raise Refuse(f"pas process {pid} still runs on CPUs {sorted(paff & ctx.cpus)}: ask v6-airsim to repin to 8-19 first")
    if any(family(r)["il"] for r in rows):
        g = ctx.system.gpus()
        for i, want in GPU_IDENT.items():
            if g.get(i) != want:
                raise Refuse(f"GPU {i} is {g.get(i)}, expected {want}")
    ctx.core_type = ctx.system.core_types(ctx.cpus)
    cs_path = os.path.join(ctx.out, "cpuset.json")
    want = {"cpus": cpu_range(ctx.cpus), "core_type": ctx.core_type}
    if os.path.isfile(cs_path):
        if json.load(open(cs_path)) != want:
            raise Refuse(f"CPU set {want} differs from the one recorded for this run: {json.load(open(cs_path))}")
    else:
        os.makedirs(ctx.out, exist_ok=True)
        with open(cs_path, "w", encoding="utf-8") as f:
            json.dump(want, f)
    if ctx.use_pins:
        pins = check_pins(ctx.out)
        ctx.pin_sha = {k: v["sha256"] for k, v in pins["scripts"].items()}
    for r in rows:
        if not os.path.isfile(os.path.join(ctx.out, "stored", run_name(r) + ".json")):
            raise Refuse(f"stored payload for {run_name(r)} not staged under {ctx.out}/stored")
        if ctx.check_ckpts and not os.path.isfile(ckpt_for(r, ctx.ckroot)):
            raise Refuse(f"checkpoint for {run_name(r)} not readable: {ckpt_for(r, ctx.ckroot)}")


def idle_wait(ctx):
    """Before EVERY IsaacLab eval (the auditor F1, as rescore_il_compl.sh did): wait until GPU 1 has no compute process, never share
    the card, give up after ctx.gpu_wait_h hours. A process of OUR group on the card (a timed-out Kit child, F3) refuses at once.
    Returns the seconds waited."""
    waited = 0
    bus = GPU_IDENT[1][1]
    while True:
        apps = ctx.system.gpu_apps(bus)
        mine = sorted(set(apps) & ctx.system.group_pids(os.getpgrp()))
        if mine:
            raise Refuse(f"our own process {mine} still holds GPU 1; stop the lane and clear it before the next eval")
        if not apps:
            return waited
        if waited >= ctx.gpu_wait_h * 3600:
            raise Refuse(f"GPU 1 stayed busy for {ctx.gpu_wait_h} h (processes {apps}); not sharing the card")
        ctx.sleep(ctx.poll)
        waited += ctx.poll


def read_verdicts(path):
    v = {}
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                v[d["run"]] = d
    return v


def run_phase(rows, phase, ctx):
    """Run one phase over rows. gate900 re-runs seed 900 and compares with the stored payload; seed901 runs seed 901 for the
    rows whose gate passed or failed on the contract stamp alone (provenance_only, amendment C), plus every IsaacLab row
    (pre-registered: the card differs from the stored runs')."""
    import compare_e1 as C
    seed = seed_of(phase)
    is_seed = phase.startswith("seed")
    if phase == "repeat900":      # addition D (the auditor): re-run seed 900 on GPU 1 and compare EXACTLY with the gate output
        if any(not family(r)["il"] for r in rows):
            raise Refuse("repeat900 is for IsaacLab rows only")
        missing = [run_name(r) for r in rows if not good(os.path.join(ctx.out, "gate900", run_name(r) + ".json"))]
        if missing:
            raise Refuse(f"no gate900 output for {len(missing)} rows, first {missing[:3]}; run gate900 first")
    gate_v = read_verdicts(os.path.join(ctx.out, "gate900", "verdicts.jsonl"))
    sel = list(rows)
    if is_seed:
        missing = [run_name(r) for r in rows if run_name(r) not in gate_v]
        if missing:
            raise Refuse(f"no gate900 verdict for {len(missing)} rows, first {missing[:3]}")
        sel = [r for r in rows if gate_v[run_name(r)]["ok"] or gate_v[run_name(r)].get("provenance_only") or family(r)["il"]]
    guards(ctx, sel, phase)
    pdir = os.path.join(ctx.out, phase)
    os.makedirs(pdir, exist_ok=True)
    vpath = os.path.join(pdir, "verdicts.jsonl")
    have = read_verdicts(vpath)
    summary = {"ran": 0, "skipped": 0, "ok": 0, "failed": 0}

    def verdict(r, rc, wall, gpu_wait=None):
        o = os.path.join(pdir, run_name(r) + ".json")
        f = family(r)
        il_rep, prov, prov_info = None, False, None
        if not good(o):
            defects = ["hollow or missing payload"]
        else:
            new = json.load(open(o, encoding="utf-8"))
            if phase == "repeat900":
                old = json.load(open(os.path.join(ctx.out, "gate900", run_name(r) + ".json"), encoding="utf-8"))
                defects = C.compare_gate(old, new, il=False, expect_sha=ctx.pin_sha.get(f["name"]))
                il_rep = C.il_report(old, new)
            elif phase == "gate900":
                old = json.load(open(os.path.join(ctx.out, "stored", run_name(r) + ".json"), encoding="utf-8"))
                defects = C.compare_gate(old, new, il=f["il"], expect_sha=ctx.pin_sha.get(f["name"]))
                il_rep = C.il_report(old, new) if f["il"] else None
                prov = bool(defects) and C.provenance_only(old, new, il=f["il"])
                prov_info = C.contract_changes(old, new) if prov else None
            else:
                gate = json.load(open(os.path.join(ctx.out, "gate900", run_name(r) + ".json"), encoding="utf-8"))
                defects = C.compare_seed(new, gate, headline_key(r), seed)
        if rc != 0:
            defects = [f"evaluator exit code {rc}"] + defects
        v = {"run": run_name(r), "phase": phase, "ok": not defects, "defects": defects[:6], "rc": rc,
                "wall_s": round(wall, 1), "family": f["name"], "cpus": cpu_range(ctx.cpus), "core_type": ctx.core_type,
                "gpu_idle": None if gpu_wait is None else True, "gpu_wait_s": gpu_wait}
        v["provenance_only"] = prov
        if prov_info is not None:
            v["provenance"] = prov_info
        if il_rep is not None:
            v["il_report"] = il_rep
        return v

    def record(v):
        with ctx.lock:
            with open(vpath, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(v, sort_keys=True) + "\n")
            summary["ran"] += 1 if v["rc"] is not None else 0
            summary["ok" if v["ok"] else "failed"] += 1

    def job(r):
        o = os.path.join(pdir, run_name(r) + ".json")
        if good(o):
            if run_name(r) in have:
                with ctx.lock:
                    summary["skipped"] += 1
                return
            record(dict(verdict(r, 0, 0.0), rc=None))        # an output without a verdict: judge it, do not re-run it
            return
        if os.path.exists(o):
            os.replace(o, f"{o}.hollow.{int(time.time())}")
        il = family(r)["il"]
        waited = idle_wait(ctx) if il else None
        cmd = ["nice", "-n", "10"] + argv(r, seed, o, ckpt_for(r, ctx.ckroot))
        t0 = time.time()
        rc = ctx.runner(cmd, env_for(r), family(r)["cwd"], o[:-5] + ".log", ctx.il_timeout if il else ctx.cpu_timeout)
        record(verdict(r, rc, time.time() - t0, waited))
        if il and rc != 0:                                   # F3: a timeout kills only the direct child; the card must be clear
            mine = sorted(set(ctx.system.gpu_apps(GPU_IDENT[1][1])) & ctx.system.group_pids(os.getpgrp()))
            if mine:
                raise Refuse(f"our own process {mine} still holds GPU 1 after {run_name(r)} exited with {rc}")

    cpu = [r for r in sel if not family(r)["il"]]
    il = [r for r in sel if family(r)["il"]]
    with ThreadPoolExecutor(max_workers=max(1, ctx.par)) as ex:
        list(ex.map(job, cpu))
    for r in il:                                              # IsaacLab: one process at a time on card 1
        job(r)
    return summary


def stop(out, killpg=os.killpg, sleep=time.sleep, alive=group_alive, wait=10):
    """Signal only the process group recorded in out/launcher.pgid by `run`; never by name or pattern. SIGTERM first (Kit
    catches it), after `wait` seconds SIGKILL the group (the auditor F2), then verify nothing of the group is left.
    Returns (pgid, escalated)."""
    f = os.path.join(out, "launcher.pgid")
    if not os.path.isfile(f):
        raise Refuse(f"{f} missing: nothing recorded to stop")
    pgid = int(open(f).read().strip())
    if pgid <= 1:
        raise Refuse(f"refusing to signal process group {pgid}")
    killpg(pgid, signal.SIGTERM)
    sleep(wait)
    escalated = alive(pgid)
    if escalated:
        killpg(pgid, signal.SIGKILL)
        sleep(1)
        if alive(pgid):
            raise Refuse(f"process group {pgid} still has members after SIGKILL")
    return pgid, escalated


def main(argv_=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "pin", "stage", "verify-stage", "run", "stop", "status"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "e1_final_manifest.csv"))
        p.add_argument("--out", default=HOME + "/uav_e1")
        if name == "stage":
            p.add_argument("--mirror", required=True)
            p.add_argument("--repo", required=True)
            p.add_argument("--dest", required=True)
        if name == "run":
            p.add_argument("--phase", required=True, help="gate900, repeat900, or seedNNN (an eval seed 9NN other than 900)")
            p.add_argument("--par", type=int, default=8)
            p.add_argument("--cpus", default="20-27")
            p.add_argument("--only", default="", help="comma list of run names, for the pilot rows")
    a = ap.parse_args(argv_)
    try:
        if a.cmd == "stop":
            pgid, esc = stop(a.out)
            print(f"stopped process group {pgid}", "(needed SIGKILL)" if esc else "(SIGTERM was enough)", "; no member left")
            return 0
        rows = load_manifest(a.manifest)
        if a.cmd == "check":
            fams = {}
            for r in rows:
                fams[family(r)["name"]] = fams.get(family(r)["name"], 0) + 1
                argv(r, 901, "/x/o.json", ckpt_for(r, "/x/ckpt"))
            print("manifest ok: 320 rows;", ", ".join(f"{k} {v}" for k, v in sorted(fams.items())),
                  "; off host_A:", sum(ckpt_for(r, "/c") != r["ckpt"] for r in rows))
        elif a.cmd == "pin":
            pins = pin(a.out)
            print("pinned", len(pins["scripts"]), "evaluators ->", os.path.join(a.out, "pins.json"))
        elif a.cmd == "stage":
            n = stage_tree(rows, a.mirror, a.dest, repo=a.repo)
            print(f"staged {n} checkpoint files and 320 stored payloads under {a.dest}")
        elif a.cmd == "verify-stage":
            bad = verify_stage(rows, a.out)
            print("verify-stage:", "OK" if not bad else f"{len(bad)} defects, first {bad[:3]}")
            return 1 if bad else 0
        elif a.cmd == "status":
            for ph in ("gate900", "repeat900", "seed901", "seed902"):
                v = read_verdicts(os.path.join(a.out, ph, "verdicts.jsonl"))
                print(ph, f"{len(v)} verdicts, {sum(x['ok'] for x in v.values())} ok")
        else:
            only = {x for x in a.only.split(",") if x}
            sel = [r for r in rows if not only or run_name(r) in only]
            lo, _, hi = a.cpus.partition("-")
            ctx = Context(a.out, par=a.par, cpus=range(int(lo), int(hi or lo) + 1), use_pins=True, check_ckpts=True)
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, "launcher.pgid"), "w") as f:
                f.write(f"{os.getpgrp()}\n")
            print(run_phase(sel, a.phase, ctx))
    except Refuse as e:
        print(f"REFUSE: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
