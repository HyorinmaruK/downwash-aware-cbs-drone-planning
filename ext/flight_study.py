"""Flight study driver: runs ext/flight_pybullet.py for every (cell, profile) of the config in
parallel processes (simulated time, so the results do not depend on CPU load).
Usage: python -m ext.flight_study experiment.json    (needs requirements-flight.txt)"""
import json
import os
import subprocess
import sys
import time


def main(path):
    f = json.load(open(path))["flight"]
    out_dir = f.get("out_dir", "results/flight")
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(cell, prof) for prof in f["profiles"] for cell in f["cells"]]
    outs = [os.path.join(out_dir, f"{cell.replace(':', '-')}-{prof}.jsonl") for cell, prof in jobs]
    flights = len(jobs) * len(f["n"]) * f["seeds"] * len(f["speeds"]) * len(f["dw"])
    running, state = [], {"done": 0, "failed": 0, "reported": 0.0}

    def wait_until(at_most):
        """Wait until at most `at_most` jobs run; once a minute, count the finished flights."""
        while len(running) > at_most:
            time.sleep(5)
            if time.monotonic() - state["reported"] > 60:
                n = sum(sum(1 for _ in open(o)) for o in outs if os.path.exists(o))
                print(f"flights done {n}/{flights}", flush=True)
                state["reported"] = time.monotonic()
            for proc in [q for q in running if q.poll() is not None]:
                running.remove(proc)
                state["done"] += 1
                state["failed"] += proc.returncode != 0
                print(f"flight jobs done {state['done']}/{len(jobs)} (exit {proc.returncode})", flush=True)

    for (cell, prof), out in zip(jobs, outs):
        if os.path.exists(out):
            os.remove(out)                       # flight_pybullet appends; start every job afresh
        cmd = [sys.executable, "ext/flight_pybullet.py", "--cells", cell, "--n", *map(str, f["n"]),
               "--seeds", str(f["seeds"]), "--speeds", *map(str, f["speeds"]), "--dw", *f["dw"],
               "--scale", str(f["scale"]), "--profile", prof, "--out", out]
        if sys.platform == "darwin":               # background QoS: efficiency cores, so the timed studies
            cmd = ["taskpolicy", "-b", *cmd]       # that may share the machine keep the performance cores
        running.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL))
        wait_until(f.get("jobs", 3) - 1)
    wait_until(0)
    n = sum(sum(1 for _ in open(o)) for o in outs if os.path.exists(o))
    print(f"flights done {n}/{flights}", flush=True)
    if state["failed"]:
        raise SystemExit(f"{state['failed']} flight job(s) failed")


if __name__ == "__main__":
    main(sys.argv[1])
