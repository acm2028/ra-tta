"""Experiment 2: how many recordings of the Barcelona intensive care set could be used, and what do two other open sets hold?

Barcelona (PhysioNet, CC BY 4.0): track names from the first bytes of every file, durations from its metadata table. In 60 recordings without an arterial line the
TIMES of the cuff readings are counted. DOSE-I: number of cuff readings per recording from its metadata table. MAIBO: names inside three files, read without
loading them (pickletools only lists what is written, it runs nothing). No blood pressure value and no signal is printed."""
import csv
import io
import os
import pickletools
import struct
import threading
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

ROOTS = ["https://physionet-open.s3.amazonaws.com/barcelona-sicu-signals/1.0.0/", "https://physionet.org/files/barcelona-sicu-signals/1.0.0/"]
T0, own = time.time(), threading.local()


def get(url, a=None, b=None, tries=4):
    for k in range(tries):
        try:
            if not hasattr(own, "s"):
                own.s = requests.Session()
            r = own.s.get(url, timeout=120, headers={"Range": f"bytes={a}-{b - 1}"} if b else None)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            own.__dict__.pop("s", None)
        time.sleep(3 * 2 ** k)
    return None


def packets(raw):
    """(kind, bytes) of a .vital file, also when only its beginning is there."""
    d = zlib.decompressobj(31)
    x = d.decompress(raw)
    at = 10 + struct.unpack_from("<H", x, 8)[0]
    while at + 5 <= len(x):
        kind, n = x[at], struct.unpack_from("<I", x, at + 1)[0]
        if at + 5 + n > len(x):
            break
        yield kind, x[at + 5:at + 5 + n]
        at += 5 + n


def text(x, at):
    n = struct.unpack_from("<I", x, at)[0]
    return x[at + 4:at + 4 + n].decode("utf-8", "replace"), at + 4 + n


def tracks(raw):
    out = {}
    for kind, x in packets(raw):
        if kind == 0:
            name, _ = text(x, 4)
            out[struct.unpack_from("<H", x, 0)[0]] = (name.split("/")[-1], x[2], x[3])
        elif kind == 1 and out:
            break
    return out


def head(row):
    raw = get(BASE + "vitals/" + row["filename"], 0, 40000)
    if raw is None:
        return None
    try:
        t = tracks(raw)
        return {v[0] for v in t.values()} if t else None
    except Exception as e:
        return repr(e)[:60]


def cuff_times(row):
    """Times in minutes at which the shown SBP/DBP pair changes, from the whole file."""
    raw = get(BASE + "vitals/" + row["filename"])
    if raw is None:
        return None
    names, val = {}, {"SBP": [], "DBP": []}
    fmt = {1: "<f", 2: "<d", 3: "<b", 4: "<B", 5: "<h", 6: "<H", 7: "<i", 8: "<I"}
    for kind, x in packets(raw):
        if kind == 0:
            names[struct.unpack_from("<H", x, 0)[0]] = (text(x, 4)[0].split("/")[-1], x[3])
        elif kind == 1:
            info = struct.unpack_from("<H", x, 0)[0]
            dt, tid = struct.unpack_from("<dH", x, 2)
            nm, f = names.get(tid, ("", 1))
            if nm in val:
                val[nm].append((dt, struct.unpack_from(fmt.get(f, "<f"), x, 2 + info)[0]))
    if len(val["SBP"]) < 2:
        return []
    s = np.array(sorted(val["SBP"]))
    new = np.r_[True, np.diff(s[:, 1]) != 0]
    t = (s[new, 0] - s[0, 0]) / 60
    keep, last = [], -1e9
    for v in t:
        if v - last >= 1:
            keep.append(v); last = v
    return keep, len(s), float(np.median(np.diff(s[:, 0]))) if len(s) > 2 else np.nan


class Remote(io.RawIOBase):
    def __init__(self, url):
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=90)
        self.url, self.n, self.at = r.url, int(r.headers["Content-Range"].split("/")[1]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, o, w=0):
        self.at = o if w == 0 else self.at + o if w == 1 else self.n + o
        return self.at

    def readinto(self, buf):
        k = min(len(buf), self.n - self.at)
        if k <= 0:
            return 0
        b = requests.get(self.url, headers={"Range": f"bytes={self.at}-{self.at + k - 1}"}, timeout=180).content
        buf[:len(b)] = b
        self.at += len(b)
        return len(b)


for BASE in ROOTS:
    m = get(BASE + "metadata.csv")
    if m:
        break
rows = list(csv.DictReader(io.StringIO(m.decode())))
H = np.array([float(r["duration_seconds"]) / 3600 for r in rows])
print("read from", BASE.split("/")[2], "|", len(rows), "recordings,", round(H.sum()), "hours | longer than 1/2/4/8/24 h:", [int((H >= h).sum()) for h in (1, 2, 4, 8, 24)], flush=True)
with ThreadPoolExecutor(8) as ex:
    N = list(ex.map(head, rows))
bad = [n for n in N if not isinstance(n, set)]
print("headers read:", len(N) - len(bad), "| not read:", len(bad), Counter(str(b) for b in bad).most_common(3), f"| {time.time() - T0:.0f} s")
print("track names in most recordings:", Counter(t for n in N if isinstance(n, set) for t in n).most_common(45))
has = lambda *t: np.array([isinstance(n, set) and all(k in n for k in t) for n in N])
sig, line, num = has("ECG_WAV", "PLETH"), has("BP_WAV"), has("SBP", "DBP")
for h in (1, 2, 4, 8, 24):
    L = H >= h
    print(f"at least {h} h: ECG + PPG {int((sig & L).sum())} | + arterial waveform {int((sig & line & L).sum())} ({H[sig & line & L].sum():.0f} h) | + SBP/DBP numbers and no arterial waveform (cuff only) {int((sig & num & ~line & L).sum())} ({H[sig & num & ~line & L].sum():.0f} h)", flush=True)
rng = np.random.default_rng(3)
pool = np.flatnonzero(sig & num & ~line & (H >= 1) & (H <= 30))
got = []
for i in rng.permutation(pool)[:60]:
    if time.time() - T0 > 2400:
        break
    try:
        c = cuff_times(rows[i])
        if c:
            got.append((H[i], *c))
    except Exception as e:
        print("   not read:", repr(e)[:80])
if got:
    n = np.array([len(g[1]) for g in got])
    gap = np.concatenate([np.diff(g[1]) for g in got if len(g[1]) > 1])
    print(f"cuff-only sample: {len(got)} recordings | SBP values stored every {np.nanmedian([g[3] for g in got]):.1f} s | readings per recording, 10/50/90%: {np.percentile(n, [10, 50, 90]).round(0).tolist()} | readings per hour, median {np.median(n / np.array([g[0] for g in got])):.1f}"
          f" | minutes between readings, 10/25/50/75/90%: {np.percentile(gap, [10, 25, 50, 75, 90]).round(1).tolist()} | with at least 4 readings: {int((n >= 4).sum())}", flush=True)

Z = {f["key"]: f["links"]["self"] for f in requests.get("https://zenodo.org/api/records/18483292", timeout=60).json()["files"]}
d = list(csv.DictReader(io.StringIO(zipfile.ZipFile(io.BytesIO(requests.get(Z["metadata.zip"], timeout=120).content)).read("metadata/DOSE-I_metadata.csv").decode("utf-8-sig"))))
q, ln, pl = (np.array([float(r[k] or 0) for r in d]) for k in ("NIBP_sum", "length", "compl_pleth"))
print(f"DOSE-I: {len(d)} recordings | minutes, 10/50/90%: {np.percentile(ln / 60, [10, 50, 90]).round(0).tolist()} | cuff readings per recording, 10/50/90%: {np.percentile(q, [10, 50, 90]).tolist()} | with at least 4 cuff readings: {int((q >= 4).sum())} | PPG at least 80% complete: {int((pl >= .8).sum())}", flush=True)
u = requests.get("https://zenodo.org/api/records/19440421", timeout=60).json()["files"][0]["links"]["self"]
z = zipfile.ZipFile(io.BufferedReader(Remote(u), 1 << 20))
for nm in z.namelist()[:3]:
    raw, words, kinds = z.read(nm), [], Counter()
    for op, arg, _ in pickletools.genops(raw):
        kinds[op.name] += 1
        if isinstance(arg, str) and len(arg) < 60:
            words.append(arg)
    print("MAIBO", nm, len(raw), "bytes | words written in it:", list(dict.fromkeys(words))[:70], "| opcodes:", kinds.most_common(6))
print(f"DONE {time.time() - T0:.0f} s")
