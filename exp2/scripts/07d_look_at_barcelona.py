"""Experiment 2: how is the Barcelona intensive care set organised, what may be used, and what is inside three other archives?
Public pages, index files, file names and column names only. No blood pressure value and no signal is read or printed."""
import html
import io
import re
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

    def readinto(self, buf):
        k = min(len(buf), self.n - self.at)
        if k <= 0:
            return 0
        b = S.get(self.url, headers={"Range": f"bytes={self.at}-{self.at + k - 1}"}, timeout=180).content
        buf[:len(b)] = b
        self.at += len(b)
        return len(b)


def listing(name, url, tables=3):
    print(f"\n=== {name}: inside the archive")
    try:
        z = zipfile.ZipFile(io.BufferedReader(Remote(url), 1 << 20))
        I = [i for i in z.infolist() if not i.is_dir()]
        print(len(I), "files,", round(sum(i.file_size for i in I) / 1e9, 2), "GB unpacked | folders:", Counter("/".join(i.filename.split("/")[:-1])[:80] for i in I).most_common(12))
        print("endings:", Counter(i.filename.rsplit(".", 1)[-1].lower() for i in I).most_common(8), "| first names:", [i.filename[-70:] for i in I[:12]])
        small = [i for i in I if i.filename.lower().endswith((".csv", ".tsv", ".txt", ".md", ".json"))]
        first = [i for i in small if re.search("readme|info|meta|demo|subject|label|static", i.filename, re.I)] + small
        for i in list(dict.fromkeys(first))[:tables]:
            head = z.open(i).read(8000).decode("utf-8", "replace").splitlines()
            cells = re.split(r"[,;\t]", head[0]) if head else []
            named = sum(bool(re.search(r"[A-Za-z]{2}", c)) for c in cells) > .5 * len(cells)
            table = i.filename.lower().endswith(("csv", "tsv"))
            print(f"  {i.filename} ({i.file_size} bytes):", (", ".join(cells)[:900] if named else f"no header, {len(cells)} columns") if table else " ".join(head)[:3000] if "readme" in i.filename.lower() else "(text, not shown)")
    except Exception as e:
        print("   not listed:", repr(e)[:200])


def page(slug, n):
    r = get(f"https://physionet.org/content/{slug}/")
    if r is None:
        return
    t = clean(re.sub(r"(?s)<(script|style).*?</\1>", " ", r.text))
    a = t.find("Abstract")
    print(f"\n### {slug} | {r.url}\n{t[a:a + n]}")
    k = t.find("Access Policy")
    print("   ACCESS:", t[k:k + 900] if k > 0 else [m.group(0) for m in re.finditer(r"[^.]{0,160}(Anyone can access|Only (credentialed|registered) users|restricted-access|open access|License \(for files\))[^.]{0,200}", t)][:4])


page("barcelona-sicu-signals", 14000)
r = get("https://physionet.org/files/barcelona-sicu-signals/1.0.0/")
if r is not None:
    print("\nfiles at the top:", clean(re.sub(r"(?s)<head.*?</head>", "", r.text))[:1500])
    names = re.findall(r'<a href="([^"?/][^"]*)"', r.text)
    for n in names:
        if n.lower().endswith((".csv", ".tsv", ".txt", ".md", ".json")) and "SHA" not in n:
            q = get("https://physionet.org/files/barcelona-sicu-signals/1.0.0/" + n, headers={"Range": "bytes=0-7999"})
            if q is not None:
                L = q.text.splitlines()
                print(f"  {n}:", L[0][:900] if n.lower().endswith(("csv", "tsv")) else " ".join(L)[:4000])
    for n in [n for n in names if n.endswith("/")][:2]:
        q = get("https://physionet.org/files/barcelona-sicu-signals/1.0.0/" + n)
        if q is not None:
            print(f"  folder {n}:", clean(re.sub(r"(?s)<head.*?</head>", "", q.text))[:700])
page("mc-med", 1200)
page("mimic4wdb", 900)
page("cardiowave-portable", 900)
for rec in ("19440421", "18483292", "15831904"):
    r = get("https://zenodo.org/api/records/" + rec)
    if r is not None:
        for f in r.json().get("files", []):
            if f["key"].lower().endswith(".zip") and f["key"] not in ("plots.zip", "artifacts.zip", "pEEG.zip"):
                listing(f"{rec} {f['key']}", f["links"]["self"])
print("DONE")
