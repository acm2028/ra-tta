"""Artificial VitalDB server with pulses at 500 Hz for 66_seoul_data.py: python fake_seoul.py FOLDER (which holds the small networks of fake_raw.py)."""
import gzip
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

HERE, OUT = Path(__file__).resolve().parents[1], Path(sys.argv[1])
TMP = OUT / "seoul" / "ratta_work"
for q in ("cache", "splits"):
    (TMP / q).mkdir(parents=True, exist_ok=True)
r, F, trk, N = np.random.default_rng(3), {}, [], 8
for c in range(1, N + 1):
    n = int(3650 * 500)
    t = np.arange(n) / 500
    beat = 2 * np.pi * r.uniform(1, 1.5) * t
    w = np.round(40 + 10 * (np.sin(beat) + .5 * np.sin(2 * beat + 1)) + r.normal(0, .5, n), 2)
    w[100000:100500] = np.nan
    first = np.full(n, np.nan)
    first[:2] = 0, .002
    F[f"p{c}"] = gzip.compress(pd.DataFrame({"Time": first, "SNUADC/PLETH": w}).to_csv(index=False).encode(), 1)
    tt, s = np.arange(300, 3600, 2.) + .3, np.zeros(1650)
    v = np.repeat(np.round(120 + r.normal(0, 12, 12)), 150)[:1650]
    for k, (nm, x) in enumerate((("Solar8000/NIBP_SBP", v), ("Solar8000/NIBP_DBP", np.round(.6 * v)))):
        F[f"n{c}{k}"] = gzip.compress(pd.DataFrame({"Time": tt, nm: x}).to_csv(index=False).encode())
        trk.append((c, nm, f"n{c}{k}"))
    trk.append((c, "SNUADC/PLETH", f"p{c}"))
pd.DataFrame({"caseid": range(1, N + 1), "subjectid": range(1, N + 1), "casestart": 0, "caseend": 3650}).to_csv(TMP / "cache/vitaldb_cases.csv", index=False)
trk += [(c, "Solar8000/HR", "none") for c in range(1, N + 1) for _ in range(300)] + [(2, "SNUADC/PLETH", "second track of the same name")]    # as in the true list
pd.DataFrame(trk, columns=["caseid", "tname", "tid"]).sort_values("caseid", kind="stable").to_csv(TMP / "cache/vitaldb_trks.csv", index=False)
json.dump({"patients": {f"vitaldb:{c}": "train" for c in range(1, N // 2 + 1)}}, open(TMP / "splits/split_c6a9016f.json", "w"))


class H(http.server.BaseHTTPRequestHandler):
    log_message = lambda self, *a: None

    def do_GET(self):
        b = F[self.path.strip("/")]
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
env = {**os.environ, "EXP2_LIB": str(HERE / "scripts" / "lib"), "EXP2_ROOT": str(TMP.parent), "EXP2_MODELS": str(OUT), "EXP2_API": f"http://127.0.0.1:{srv.server_address[1]}", "EXP2_OUT": str(OUT / "out66"), "no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}
yes = {"EXP2_WHO": "locked", "EXP2_REGISTERED": "https://osf.io/test", "EXP2_SECOND_YES": "2027-01-05 test"}
run = lambda script, more: subprocess.run([sys.executable, str(HERE / "scripts" / script)], env={**env, **more}, capture_output=True, text=True)
(OUT / "seoul" / "RECORDS-waveforms").write_text("p00/p000001/a\np00/p000002/b\np00/p000002/c\np00/p000003/d\n")
q = run("52_lists.py", {"EXP2_BASE": (OUT / "seoul").resolve().as_uri() + "/"})
print(q.stdout, q.stderr[-1500:], "\n---")
sha = q.stdout.split()[-1]
for more in ({}, {**yes, "EXP2_ORDER_SHA": sha}, yes, {"EXP2_WHO": "locked"}):
    q = run("66_seoul_data.py", more)
    print("\n".join(q.stdout.splitlines()[4:]), q.stderr[-1500:], "\n---")
