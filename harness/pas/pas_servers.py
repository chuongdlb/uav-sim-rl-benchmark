#!/usr/bin/env python3
"""Start / stop the headless ProjectAirSim servers one pas run (or probe) uses.

    pas_servers.py start --dir RUN_DIR --n N --base 9000 [--cpus 0-19] [--max-fps 30]
    pas_servers.py stop  --dir RUN_DIR

`start` launches N servers on stride-2 port pairs (services = base + 2i, topics = services - 1), each
in its own session, waits until every services port listens, and writes RUN_DIR/servers.json plus
RUN_DIR/pas_env.sh (export PAS_PORTS / PAS_LOCK_DIR) for the trainer. `stop` signals each recorded
process GROUP (SIGTERM, then SIGKILL) and never matches by name -- other lanes share the host.
"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time

BLOCKS = os.path.expanduser(os.environ.get("PAS_BLOCKS", "~/pas/blocks/Blocks.sh"))
FLAGS = ["-nullrhi", "-RenderOffScreen", "-unattended", "-nosound"]


def _listening(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start(run_dir, n, base, cpus, max_fps, timeout, extra=()):
    os.makedirs(run_dir, exist_ok=True)
    rec_path = os.path.join(run_dir, "servers.json")
    if os.path.exists(rec_path):
        sys.exit(f"{rec_path} exists: stop those servers first")
    ports = [base + 2 * i for i in range(n)]
    busy = [p for p in ports for q in (p, p - 1) if _listening(q)]
    if busy:
        sys.exit(f"ports already in use: {sorted(set(busy))}")
    servers = []
    for p in ports:
        cmd = [BLOCKS, *FLAGS, *extra, f"-servicesport={p}", f"-topicsport={p - 1}"]
        if max_fps:
            # literal quotes: Unreal re-joins argv with spaces before parsing -ExecCmds
            cmd.append(f'-ExecCmds="t.MaxFPS {int(max_fps)}"')
        if cpus:
            cmd = ["taskset", "-c", cpus, *cmd]
        log = open(os.path.join(run_dir, f"server_{p}.log"), "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        servers.append({"services": p, "topics": p - 1, "pid": proc.pid,
                        "pgid": os.getpgid(proc.pid), "cmd": cmd})
    with open(rec_path, "w") as f:
        json.dump({"servers": servers, "started": time.time()}, f, indent=2)
    deadline = time.time() + timeout
    pending = set(ports)
    while pending and time.time() < deadline:
        pending = {p for p in pending if not _listening(p)}
        time.sleep(1.0)
    if pending:
        stop(run_dir)
        sys.exit(f"servers on {sorted(pending)} did not listen within {timeout}s")
    lock_dir = os.path.join(run_dir, "pas_locks")
    os.makedirs(lock_dir, exist_ok=True)
    with open(os.path.join(run_dir, "pas_env.sh"), "w") as f:
        f.write(f"export PAS_PORTS={','.join(map(str, ports))}\nexport PAS_LOCK_DIR={lock_dir}\n")
    print(json.dumps({"ports": ports, "lock_dir": lock_dir}))


def stop(run_dir):
    rec_path = os.path.join(run_dir, "servers.json")
    if not os.path.exists(rec_path):
        print("no servers.json; nothing to stop")
        return
    rec = json.load(open(rec_path))
    for sv in rec["servers"]:
        try:
            os.killpg(sv["pgid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(3)
    for sv in rec["servers"]:
        try:
            os.killpg(sv["pgid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    os.rename(rec_path, rec_path + f".stopped.{int(time.time())}")
    print(f"stopped {len(rec['servers'])} server group(s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["start", "stop"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--base", type=int, default=9000)
    ap.add_argument("--cpus", default="8-19", help="the PI 2026-10-09: v6-airsim owns CPUs 8-19 on host_A")
    ap.add_argument("--max-fps", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--extra", default="", help="extra Unreal flags, space-separated")
    a = ap.parse_args()
    if a.action == "start":
        start(os.path.abspath(a.dir), a.n, a.base, a.cpus, a.max_fps, a.timeout, tuple(a.extra.split()))
    else:
        stop(os.path.abspath(a.dir))
