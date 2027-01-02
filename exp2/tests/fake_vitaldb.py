"""Artificial VitalDB server for 10_cuff_ages_in_surgery.py: python fake_vitaldb.py. The cuff has an error of SD 7 (between people 4, within a person 6), mean +2 (SBP)."""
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

HERE = Path(__file__).resolve().parents[1]
CODE, TMP = HERE / "scripts" if (HERE / "scripts").is_dir() else HERE, Path(os.environ.get("EXP2_TMP", "/tmp/exp2_test")) / "vital" / "ratta_work"
for q in ("cache", "splits"):
    (TMP / q).mkdir(parents=True, exist_ok=True)
rng, F, trk = np.random.default_rng(3), {}, []
names = ["Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP", "Solar8000/ART_SBP", "Solar8000/ART_DBP"]
for c in range(1, 61):
    n = 1800 * 3
    t, x = np.arange(n) * 2. + .3, np.zeros(n)
    x[0] = rng.normal(0, 15)
    a = np.exp(-2 / 1800)                                            # wanders with SD 15 and a memory of 30 min
    e = rng.normal(0, 15 * np.sqrt(1 - a * a), n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    s = 120 + rng.normal(0, 8) + x
    d, off = .55 * s, rng.normal(2, 4)
    cs, cd, i = np.full(n, np.nan), np.full(n, np.nan), 300
    while i < n:
        j = i + int(rng.integers(60, 450))
        cs[i:j], cd[i:j] = np.round(s[i - 30] + off + rng.normal(0, 6)), np.round(d[i - 30] + rng.normal(0, 5))
        i = j
    for k, (nm, v) in enumerate(zip(names, (cs, cd, np.round(s), np.round(d)))):
        ok = np.isfinite(v)
        F[f"x{c:04d}{k}"] = gzip.compress(pd.DataFrame({"Time": t[ok], nm: v[ok]}).to_csv(index=False).encode())
        trk.append((c, nm, f"x{c:04d}{k}"))
pd.DataFrame({"caseid": range(1, 61), "subjectid": range(1, 61), "casestart": 0, "caseend": 10800}).to_csv(TMP / "cache/vitaldb_cases.csv", index=False)
pd.DataFrame(trk, columns=["caseid", "tname", "tid"]).to_csv(TMP / "cache/vitaldb_trks.csv", index=False)
json.dump({"patients": {f"vitaldb:{c}": "train" for c in range(1, 61)}}, open(TMP / "splits/split_c6a9016f.json", "w"))


class H(http.server.BaseHTTPRequestHandler):
    log_message = lambda self, *a: None

    def do_GET(self):
        b = F[self.path.strip("/")]
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
subprocess.run([sys.executable, str(CODE / "10_cuff_ages_in_surgery.py")], env={**os.environ, "EXP2_ROOT": str(TMP.parent), "EXP2_API": f"http://127.0.0.1:{srv.server_address[1]}"}, check=True)
f = lambda g: 15 * np.sqrt(2 * (1 - np.exp(-g / 30)))
print("expected: SD of the change after 5/30/60 min:", [round(float(f(g)), 1) for g in (5, 30, 60)], "| cuff kept at 0 min: mean distance about", round(float(np.sqrt(2 / np.pi) * np.hypot(4, 6)), 1), "(plus the mean of +2)")
