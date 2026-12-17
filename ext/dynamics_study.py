"""Point-mass tracking study driver: runs dynamics_check.py with the arguments in the config's
"dynamics" entry, streaming its output to the log and to <out_dir>/dynamics.txt.
Usage: python -m ext.dynamics_study experiment.json"""
import json
import os
import subprocess
import sys


def main(path):
    d = json.load(open(path))["dynamics"]
    out_dir = d.get("out_dir", "results/dynamics")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dynamics.txt"), "w") as out, \
            subprocess.Popen([sys.executable, "dynamics_check.py", *d["args"]], stdout=subprocess.PIPE,
                             text=True, bufsize=1) as proc:
        for line in proc.stdout:
            out.write(line)
            out.flush()
            print(line, end="", flush=True)
    if proc.returncode:
        raise SystemExit(f"dynamics_check.py exited with {proc.returncode}")


if __name__ == "__main__":
    main(sys.argv[1])
