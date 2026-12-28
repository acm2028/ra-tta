"""Artificial MIMIC-like web archive for 08_real_cuff_icu.py: every byte is made on request from known blood pressure, so that what the script reads can be checked.

People p000001..: blood pressure wanders, cuff readings come at random times and stay on the screen until the next one, ECG and PPG beat at a rate that follows
blood pressure, so a stand-in for the network can read it back. python fake_archive.py N runs the whole script on it and compares."""
import http.server
import json
import os
import runpy
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

HERE, TMP = Path(__file__).resolve().parents[1], Path(os.environ.get("EXP2_TMP", "/tmp/exp2_test"))
CODE = HERE / "scripts" if (HERE / "scripts").is_dir() else HERE
N, FS, H = int(sys.argv[1]) if len(sys.argv) > 1 else 40, 125, 17
rng = np.random.default_rng(1)
PEOPLE = {}


def wander(T, sd, tau):
    e, a, x = rng.normal(0, 1, T), np.exp(-1 / tau), np.zeros(T)
    x[0] = rng.normal(0, sd)
    from scipy.signal import lfilter
    return lfilter([sd * np.sqrt(1 - a * a)], [1, -a], e, zi=[a * x[0]])[0] + 0


for i in range(1, N + 1):
    T, v = H * 3600, np.exp(rng.normal(0, .4))
    s = np.clip(rng.normal(124, 15) + wander(T, 5 * v, 1200) + wander(T, 6 * v, 9000), 80, 190)
    d = .55 * s + 3
    t, new = 900 + int(rng.integers(0, 900)), []
    while t < T - 200:
        new.append(t)
        t += int(rng.choice([900, 1800, 3600, 420]) + rng.integers(-60, 60))
    nbp = np.full((T, 2), -32768)
    cuff = {}
    for k, a in enumerate(new):
        b = new[k + 1] if k + 1 < len(new) else T
        r = np.round([s[a - 40] + rng.normal(0, 5), d[a - 40] + rng.normal(0, 4)]).astype(int)
        nbp[a:b] = r
        cuff[a] = r
    off = rng.normal(0, 8)
    f = .8 + (np.clip(s + off, 60, 220) - 60) / 160 * 1.2
    cut = sorted(rng.choice(np.arange(3000, T - 3000), 2, replace=False))                 # a gap of ten minutes between two pieces
    PEOPLE[f"p{i:06d}"] = {"s": s, "d": d, "nbp": nbp, "cuff": cuff, "off": off, "phase": np.r_[0, np.cumsum(f)], "art": rng.random() < .6, "gap": (int(cut[0]), int(cut[0]) + 600), "fast": i % 7 != 0}


def path(p):
    return f"{p[:3]}/{p}/", f"{p}-2150-01-01-00-00", "33" + p[2:]


def heads(p):
    d, (_, rec, num) = PEOPLE[p], path(p)
    T, (a, b) = H * 3600, d["gap"]
    line = lambda f, n: f"{f} 16 2046(1024)/mV 12 2048 1029 12656 0 {n}\r\n"
    n = ["HR", "ABP Sys", "ABP Dias", "NBP Sys", "NBP Dias", "NBP Mean"]
    out = {rec + ".hea": f"{rec}/5 3 125 {T * FS} 00:00:00.500 01/01/2150\r\n{num}_layout 0\r\n{num}_0001 {a * FS}\r\n~ {(b - a) * FS}\r\n{num}_0002 {(T - b) * FS}\r\n# Location: micu\r\n",
           num + "_layout.hea": f"{num}_layout 3 125 0 00:00:00.500\r\n" + "".join(line("~", q) for q in ("RESP", "II", "PLETH")),
           num + "_0001.hea": f"{num}_0001 3 125 {a * FS} 00:00:00.500\r\n" + "".join(line(num + "_0001.dat", q) for q in ("RESP", "II", "PLETH")),
           num + "_0002.hea": f"{num}_0002 2 125 {(T - b) * FS} 00:00:00.500\r\n" + "".join(line(num + "_0002.dat", q) for q in ("PLETH", "II")),
           rec + "n.hea": f"{rec}n {len(n)} 1 {T} 00:00:00 01/01/2150\r\n" + "".join(f"{num}n.dat 16 {'10' if q == 'HR' else '1'}/mmHg 16 0 -32768 1 0 {q}\r\n" for q in n) + "# Location: micu\r\n"}
    return out


def wave(p, first, m):
    """Pulse and heart trace for samples first..first+m-1 of the record."""
    d, t = PEOPLE[p], np.arange(first, first + m) / FS
    ph = np.interp(t, np.arange(len(d["phase"])), d["phase"]) % 1
    ppg = np.exp(-((ph - .3) / .12) ** 2) + .35 * np.exp(-((ph - .6) / .12) ** 2)
    ecg = np.exp(-((ph - .05) / .02) ** 2)
    return np.round(600 * ppg + 200).astype("<i2"), np.round(900 * ecg + 1000).astype("<i2")


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log_message = lambda self, *a: None

    def do_GET(self):
        q = self.path.lstrip("/")
        rg = self.headers.get("Range")
        a, b = (int(v) for v in rg[6:].split("-")) if rg else (0, None)
        body, code = None, 200
        if q in ("RECORDS-numerics", "RECORDS-waveforms"):
            body = "".join(path(p)[0] + path(p)[1] + ("n" if "num" in q else "") + "\n" for p in PEOPLE).encode()
        else:
            p, name = q.split("/")[1], q.split("/")[2]
            d, num, T = PEOPLE[p], path(p)[2], H * 3600
            if name.endswith(".hea"):
                body = heads(p).get(name)
                body = body.encode() if body else None
            elif name == num + "n.dat":
                miss = np.full(T, -32768)
                x = np.stack([np.full(T, 800), np.round(d["s"]) if d["art"] else miss, np.round(d["d"]) if d["art"] else miss, d["nbp"][:, 0], d["nbp"][:, 1], miss], 1).astype("<i2").tobytes()
                body, code = x[a:b + 1], 206
            else:
                two = name.endswith("_0002.dat")
                k, start, long = (2, d["gap"][1] * FS, (T - d["gap"][1]) * FS) if two else (3, 0, d["gap"][0] * FS)
                assert a % (2 * k) == 0 and (b + 1) % (2 * k) == 0 and b < 2 * k * long, (name, a, b)
                i0, m = a // (2 * k), (b + 1 - a) // (2 * k)
                ppg, ecg = wave(p, start + i0, m)
                body, code = (np.stack([ppg, ecg], 1) if two else np.stack([ecg * 0 + 7, ecg, ppg], 1)).astype("<i2").tobytes(), 206
        self.send_response(code if body is not None else 404)
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        self.wfile.write(body or b"")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    srv = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = TMP / "icu_out"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"patients": {f"mimic:{p}": "train" for p in PEOPLE}}, open(TMP / "split_test.json", "w"))
    if not (TMP / "s.npz").exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("fake_people.py")), "surgery", str(TMP / "s.npz"), "60"], check=True)
    os.environ.update(EXP2_LIB=str(CODE / "lib"), EXP2_OUT=str(out), EXP2_IN=str(TMP / "s.npz"), EXP2_SPLIT=str(TMP / "split_test.json"), EXP2_N=str(N))
    sys.path.insert(0, str(CODE / "lib"))
    import exp2lib as X

    def stand_in(models, x):
        n = x.shape[-1]
        F = np.abs(np.fft.rfft(x[:, 1] * np.hanning(n), 16 * n)) ** 2
        fr = np.fft.rfftfreq(16 * n, 1 / FS)
        k = (fr > .6) & (fr < 2.3)
        s = 60 + (fr[k][F[:, k].argmax(1)] - .8) / 1.2 * 160
        return np.repeat(np.stack([s, .55 * s + 3], 1)[:, None], 3, 1)

    X.load, X.read = lambda *a, **k: None, stand_in
    src = (CODE / (sys.argv[2] if len(sys.argv) > 2 else "08_real_cuff_icu.py")).read_text().replace("https://physionet.org/files/mimic3wdb-matched/1.0/", f"http://127.0.0.1:{srv.server_port}/").replace("[0.0], 15", "[0.0], 4000")
    tmp = TMP / "script_under_test.py"
    tmp.write_text(src)
    g = runpy.run_path(str(tmp), run_name="__main__")
    # ---- what was read against what is true
    order, bad, seen, dm, da, miss = g["order"], 0, 0, [], [], 0
    P = {p: g["one"](p) for p in order[:15]}
    for p, r in P.items():
        d = PEOPLE[p]
        for t, y, m, art in zip(r["t"], r["y"], r["m"], r["art"]):
            sec = int(round(t * 60))
            seen += 1
            bad += not (sec in d["cuff"] and (d["cuff"][sec] == y).all())
            true = d["s"][sec - 120:sec - 90].mean() + d["off"]
            if np.isfinite(m[0]):
                dm.append(m[0] - true)
            else:
                miss += 1
            if d["art"]:
                da.append(art[0] - np.median(np.round(d["s"][sec - 90:sec - 30])))
    print(f"\nCHECK: {seen} readings, {bad} at a wrong time or with a wrong value | network minus truth: mean {np.mean(dm):+.2f}, SD {np.std(dm):.2f}, largest {np.abs(dm).max():.2f}; without a signal {miss} | arterial line minus truth: largest {np.abs(da).max():.2f}")
