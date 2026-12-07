#!/usr/bin/env python3
"""Early-stop monitor for the gpb S1 TD3 fixed-target retrain (protocol-safe speedup).

For each cell it reads the SB3 EvalCallback curve (evaluations.npz) and, once the run is
past a floor and its best eval reward has plateaued, SIGTERMs the process. The best
checkpoint (best_eval_model/best_model.zip) is already saved by EvalCallback, so stopping
after the peak loses nothing — we report best_model for every cell anyway. Natural finish
(meta.json) is also treated as done. Writes a per-cell earlystop.json marker and a rolling
td3_monitor_status.txt; appends ALL_DONE when every cell is finished, then exits.

  python td3_earlystop_monitor.py            # defaults below
"""
import os, time, json, glob, signal
import numpy as np

RUNS = "/<home-C>/uav/runs"
CELLS = ["gpb_S1_td3_s1_fixtgt", "gpb_S1_td3_s2_fixtgt", "gpb_S1_td3_s3_fixtgt"]
MIN_STEPS = 1_000_000     # don't stop before this (give TD3 room to learn)
PLATEAU   = 600_000       # stop if no new best eval-reward within this many steps
POLL      = 120


def pid_of(cell):
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            cl = open(p, "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except Exception:
            continue
        if cell in cl and "ablation_train.py" in cl:
            try:
                return int(p.split("/")[2])
            except Exception:
                return None
    return None


def curve(cell):
    """(last_step, best_reward, best_step) from evaluations.npz, or (0,None,0)."""
    try:
        z = np.load(f"{RUNS}/{cell}/evaluations.npz")
        ts = z["timesteps"]; res = z["results"].mean(axis=1)
        bi = int(np.argmax(res))
        return int(ts[-1]), float(res[bi]), int(ts[bi])
    except Exception:
        return 0, None, 0


def mark(cell, reason, **kw):
    json.dump({"reason": reason, **kw}, open(f"{RUNS}/{cell}/earlystop.json", "w"), indent=2)


while True:
    alldone = True
    lines = []
    for c in CELLS:
        d = f"{RUNS}/{c}"
        done = os.path.exists(f"{d}/meta.json") or os.path.exists(f"{d}/earlystop.json")
        step, best, beststep = curve(c)
        pid = pid_of(c)
        if not done:
            if pid is None:
                # process gone without meta.json: treat as done if a checkpoint exists
                if os.path.exists(f"{d}/best_eval_model/best_model.zip"):
                    mark(c, "proc_gone", step=step, best=best, beststep=beststep)
                    done = True
            elif step >= MIN_STEPS and best is not None and (step - beststep) >= PLATEAU:
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass
                mark(c, "plateau", step=step, best=round(best, 3), beststep=beststep)
                done = True
        alldone = alldone and done
        lines.append(f"{c}: step={step} best={None if best is None else round(best,1)} "
                     f"beststep={beststep} pid={pid} done={done}")
    with open(f"{RUNS}/td3_monitor_status.txt", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + "\n".join(lines) + "\n")
    if alldone:
        with open(f"{RUNS}/td3_monitor_status.txt", "a") as f:
            f.write("ALL_DONE\n")
        break
    time.sleep(POLL)
