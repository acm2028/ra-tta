"""38b_arm_and_steps.py must not ask the server for lines of the people of the other group: python test_arm_and_steps.py FOLDER (after fake_worn.py and 30). A small server on this
computer sends pieces of an artificial table and notes which bytes were asked for. Tried with the 24-hour group first and last, and with a server that is busy now and then."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

F, HERE = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "scripts"
D = {k: v.astype(str) if v.dtype == object else v for k, v in np.load(F / "out/dev.npz", allow_pickle=True).items()}
split = json.loads((F / "out/split.json").read_text())
cols = ["pid", "phase", "measurement", "date_time", "sbp", "dbp", "baseline_sbp", "baseline_dbp", "delta_sbp", "delta_dbp", "arm_angle", "motion_level", "steps_last_five_mins", "steps_last_thirty_mins", "hr_optical"]
head = "\t".join(cols)
head += "\t" + "x" * (904 - len(head) - 2) + "\n"
r, lines = np.random.default_rng(0), {}
for i in range(len(D["t"])):
    p = split["development"][D["person"][i]]
    lines.setdefault(p, []).append("\t".join([p, str(D["phase"][i]), str(D["name"][i]), "t", *[f"{v:.1f}" for v in D["y"][i]], "", "", "", "", f"{r.uniform(0, 180):.1f}", f"{r.uniform(0, .1):.3f}", str(r.integers(0, 300)), str(r.integers(0, 900)), "", ""]))
for p in split["locked"]:
    lines[p] = [f"{p}\tambulatory\tmeasurement {k}\tt\tLOCKED" + "\t" * 11 for k in range(20)]
group = lambda who: "".join("\n".join(lines[p]) + "\n" for p in who)
o = group(sorted(lines))
a = "".join(f"a{i:03d}\tinitial\tCalibration {k}\tt\tFORBIDDEN" + "\t" * 11 + "\n" for i in range(60) for k in range(8))
for order in ("first", "last"):
    table = (head + (o + a if order == "first" else a + o)).encode()
    bad = (len(head) + len(o), len(table)) if order == "first" else (len(head), len(head) + len(a))
    touched, count = [0], [0]

    class S(BaseHTTPRequestHandler):
        def do_GET(self):
            x, y = map(int, self.headers["Range"].split("=")[1].split("-"))
            count[0] += 1
            if count[0] % 5 == 3:                                     # a busy server now and then
                self.send_error(504)
                return
            touched[0] += max(0, min(y + 1, bad[1]) - max(x, bad[0]))
            self.send_response(206); self.send_header("Content-Range", f"bytes {x}-{y}/{len(table)}"); self.end_headers()
            self.wfile.write(table[x:y + 1])

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), S)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    out = subprocess.run([sys.executable, str(HERE / "38b_arm_and_steps.py")], capture_output=True, text=True, env={**os.environ, "EXP2_DEV": str(F / "out/dev.npz"), "EXP2_SPLIT": str(F / "out/split.json"), "EXP2_OUT": str(F / f"steps_{order}"),
                         "EXP2_URL": f"http://127.0.0.1:{s.server_port}/t", "EXP2_STEP": "20000", "no_proxy": "127.0.0.1"})
    env = {**os.environ, "EXP2_DEV": str(F / "out/dev.npz"), "EXP2_SPLIT": str(F / "out/split.json"), "EXP2_STEPS": str(F / f"steps_{order}/steps.npz"), "EXP2_OUT": str(F / f"again_{order}"),
           "EXP2_URL": f"http://127.0.0.1:{s.server_port}/t", "EXP2_STEP": "20000", "no_proxy": "127.0.0.1", "EXP2_LIB": str(HERE / "lib")}
    again = subprocess.run([sys.executable, str(HERE / "67_locked_steps.py")], capture_output=True, text=True, env=env)
    shut = subprocess.run([sys.executable, str(HERE / "67_locked_steps.py")], capture_output=True, text=True, env={**env, "EXP2_WHO": "locked"})
    print(again.stdout, again.stderr[-600:], "\n", shut.stdout, shut.stderr[-200:])
    assert "PASSES" in again.stdout and "LOCKED" in shut.stdout + shut.stderr
    s.shutdown()
    print(f"24-hour group {order}: bytes of the other group that were asked for: {touched[0]}\n" + "\n".join(out.stdout.split("\n")[:4]), out.stderr[-600:])
    A = np.load(F / f"steps_{order}/steps.npz")["steps"]
    assert np.isfinite(A[:, 0]).all() and "LOCKED" not in out.stdout and touched[0] <= 802
print("ALL PASSED")
