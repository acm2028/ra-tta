"""Experiment 2: look at the file format of the open MIMIC-III waveform database (matched subset), on patients already used in experiment 1.
Prints headers only, no blood pressure values."""
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests

used = {k[6:] for k in json.load(open(glob.glob("/kaggle/input/**/split_c6a9016f.json", recursive=True)[0]))["patients"] if k.startswith("mimic:")}
print("used MIMIC people:", len(used), sorted(used)[:3])
HOSTS = ["https://physionet-open.s3.amazonaws.com/mimic3wdb-matched/1.0/", "https://physionet.org/files/mimic3wdb-matched/1.0/"]
S = requests.Session()
for h in HOSTS:
    for f in ("RECORDS", "RECORDS-waveforms", "RECORDS-numerics"):
        t = time.time()
        try:
            r = S.get(h + f, timeout=60)
            print(h, f, r.status_code, len(r.content), f"{time.time() - t:.1f} s |", r.text[:120].replace("\n", " ; "))
        except Exception as e:
            print(h, f, repr(e)[:200])
base = next(h for h in HOSTS if S.get(h + "RECORDS", timeout=60).status_code == 200)
wave = S.get(base + "RECORDS-waveforms", timeout=60).text.split()
nums = S.get(base + "RECORDS-numerics", timeout=60).text.split()
print("base", base, "| waveform records", len(wave), "| numerics records", len(nums), "| people", len({w.split("/")[-2] for w in wave}))
mine = [w for w in wave if w.split("/")[-2] in used][:3]
for w in mine:
    h = S.get(base + w + ".hea", timeout=60).text
    L = h.splitlines()
    print("\n===", w, "| lines", len(L))
    print("\n".join(L[:8]))
    folder = w.rsplit("/", 1)[0] + "/"
    seg = [x.split()[0] for x in L[1:] if x and x[0] != "~" and x[0] != "#"]
    for s in seg[:3]:
        print("---", s, "\n" + S.get(base + folder + s + ".hea", timeout=60).text)
    print("--- numerics", w + "n", "\n" + S.get(base + w + "n.hea", timeout=60).text)
t = time.time()
some = [w for w in wave if w.split("/")[-2] in used][:300]
with ThreadPoolExecutor(24) as ex:
    n = sum(r.status_code == 200 for r in ex.map(lambda w: requests.get(base + w + ".hea", timeout=60), some))
print(f"\n{n} of {len(some)} headers in {time.time() - t:.1f} s with 24 connections")
print("DONE")
