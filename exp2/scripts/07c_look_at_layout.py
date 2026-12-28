"""Experiment 2: how are the candidate datasets organised, and who may use them? Public pages, file names and column names only.
No blood pressure value and no signal is read or printed: these people stay unseen until the plan is agreed."""
import html
import io
import re
import struct
import time
import zipfile
from collections import Counter

import requests

S = requests.Session()
S.headers["User-Agent"] = "dataset-search (research, one connection)"
clean = lambda t: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(t or ""))).strip()


def get(url, **kw):
    for k in range(3):
        try:
            r = S.get(url, timeout=90, **kw)
            if r.status_code in (200, 206):
                return r
            print("   status", r.status_code, url[:110])
            if r.status_code in (400, 401, 403, 404):
                return None
        except requests.RequestException as e:
            print("  ", repr(e)[:110])
        time.sleep(4)
    return None


class Remote(io.RawIOBase):
    """A file on the web that is read in pieces, so that a zip archive can be listed without downloading it."""

    def __init__(self, url):
        r = S.get(url, headers={"Range": "bytes=0-0"}, timeout=90)
        self.url, self.n, self.at = r.url, int(r.headers["Content-Range"].split("/")[1]), 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at

    def seek(self, o, w=0):
        self.at = o if w == 0 else self.at + o if w == 1 else self.n + o
        return self.at

    def read(self, k=-1):
        k = self.n - self.at if k < 0 else min(k, self.n - self.at)
        if k <= 0:
            return b""
        b = S.get(self.url, headers={"Range": f"bytes={self.at}-{self.at + k - 1}"}, timeout=180).content
        self.at += len(b)
        return b


def listing(name, url, tables=2):
    print(f"\n=== {name}: inside the archive")
    try:
        z = zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 20))
        I = [i for i in z.infolist() if not i.is_dir()]
        print(len(I), "files,", round(sum(i.file_size for i in I) / 1e9, 2), "GB unpacked | folders:", Counter("/".join(i.filename.split("/")[:-1])[:80] for i in I).most_common(12))
        print("endings:", Counter(i.filename.rsplit(".", 1)[-1].lower() for i in I).most_common(8), "| first names:", [i.filename[-70:] for i in I[:12]])
        small = [i for i in I if i.filename.lower().endswith((".csv", ".tsv", ".txt", ".md", ".json"))]
        for i in ([i for i in small if re.search("readme|info|meta|demo|subject|label", i.filename, re.I)] + small)[:tables]:
            head = z.open(i).read(6000).decode("utf-8", "replace").splitlines()
            cells = re.split(r"[,;\t]", head[0]) if head else []
            named = sum(bool(re.search(r"[A-Za-z]{2}", c)) for c in cells) > .5 * len(cells)
            table = i.filename.lower().endswith(("csv", "tsv"))
            print(f"  {i.filename} ({i.file_size} bytes):", (", ".join(cells)[:500] if named else f"no header, {len(cells)} columns") if table else " ".join(head)[:1500] if "readme" in i.filename.lower() else "(text, not shown)")
    except Exception as e:
        print("   not listed:", repr(e)[:200])


for slug in """barcelona-sicu-signals mc-med mimic4wdb cardiowave-portable multimodal-surgery-anesthesia mimic-iii-ext-ppg senssmarttech mmash auricle pulse-transit-time-ppg butppg bp-graphene-bioimpedance heartcycle""".split():
    r = get(f"https://physionet.org/content/{slug}/")
    if r is None:
        continue
    t = clean(re.sub(r"(?s)<(script|style).*?</\1>", " ", r.text))
    a, acc, sz = t.find("Abstract"), re.search(r"Access Policy: (.{0,200})", t), re.search(r"Total uncompressed size: ([\d.]+ \w+)", t)
    print(f"\n### {slug} | {r.url} | access: {acc.group(1)[:180] if acc else '?'} | size: {sz.group(1) if sz else '?'}")
    print(t[a:a + 1500])
    for m in list(re.finditer(r"[^.]*\b(NBP|NIBP|non-?invasive blood pressure|noninvasive blood pressure|cuff|blood pressure)\b[^.]*\.", t[a + 1500:], re.I))[:6]:
        print("   -", m.group(0).strip()[:420])
    time.sleep(1)

for rec in ("15831904", "18483292", "19440421"):
    r = get("https://zenodo.org/api/records/" + rec)
    if r is not None:
        j = r.json()
        print(f"\n### Zenodo {rec}: {j['metadata']['title']} | {j['metadata'].get('publication_date')} | licence {(j['metadata'].get('license') or {}).get('id')} | {j['metadata'].get('access_right')}\n{clean(j['metadata'].get('description'))[:2600]}")
        print("files:", [(f["key"], round(f["size"] / 1e6, 1)) for f in j.get("files", [])[:20]])
        for f in j.get("files", []):
            if f["key"].lower().endswith((".md", ".txt")) and f["size"] < 60000:
                q = get(f["links"]["self"])
                print("  ", f["key"], ":", clean(q.text)[:3500] if q is not None else "not readable")
        for f in j.get("files", []):
            if f["key"].lower().endswith(".zip"):
                listing(f"{rec} {f['key']}", f["links"]["self"], tables=2)
r = get("https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.qjq2bvqpk")
if r is not None:
    j = r.json()
    print("\n### Dryad 24-hour ECG and cuff |", j.get("title"), "| licence", j.get("license"), "| methods:", clean(j.get("methods"))[2600:7000])
    v = get("https://datadryad.org" + j["_links"]["stash:version"]["href"] + "/files")
    if v is not None:
        print("files:", [(f["path"], round(f["size"] / 1e6, 2)) for f in v.json()["_embedded"]["stash:files"][:30]])
print("DONE")
