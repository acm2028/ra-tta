"""Experiment 2: full registry descriptions, licences and file lists of the datasets that could fit. Nothing is downloaded."""
import html
import re
import time

import requests

S = requests.Session()
S.headers["User-Agent"] = "dataset-search (research, one connection)"
DOIS = """10.21227/bgnp-xs19 10.5281/zenodo.21974809 10.5281/zenodo.19440420 10.17632/pz2zzr8vhm.1 10.6084/m9.figshare.33033332 10.21227/02ry-c584 10.21227/rza5-zb91 10.6084/m9.figshare.29097578.v3 10.5061/dryad.qjq2bvqpk
10.21227/wysp-gt69 10.5281/zenodo.18483291 10.13026/nmwb-6h34 10.13026/pmet-th75 10.13026/yasp-vq73 10.5281/zenodo.20912312 10.6084/m9.figshare.23283518.v2 10.5281/zenodo.25126132 10.5061/dryad.69p8cz9dh 10.5281/zenodo.19099166 10.13026/ce62-pc98
10.5281/zenodo.7612626 10.60508/qjbv-hg78 10.17632/bcb9329f6d.1 10.13026/jpan-6n92 10.13026/czw8-9p62 10.13026/wvyw-g663 10.6084/m9.figshare.33973192.v2""".split()


def get(url, **kw):
    for k in range(3):
        try:
            r = S.get(url, timeout=60, **kw)
            if r.status_code == 200:
                return r
            print("   status", r.status_code, url[:100])
            if r.status_code in (400, 401, 403, 404):
                return None
        except requests.RequestException as e:
            print("  ", repr(e)[:100])
        time.sleep(3)
    return None


clean = lambda t: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(t or ""))).strip()
for d in DOIS:
    r = get("https://api.datacite.org/dois/" + d)
    if r is None:
        print("\n###", d, "not in DataCite")
        continue
    a = r.json()["data"]["attributes"]
    print(f"\n### {clean((a.get('titles') or [{}])[0].get('title'))}\n{d} | {a.get('publisher')} | {a.get('publicationYear')} | licence: {[x.get('rights') or x.get('rightsIdentifier') for x in a.get('rightsList') or []]} | sizes {a.get('sizes')} | formats {a.get('formats')}")
    print("by", "; ".join(c.get("name", "") for c in (a.get("creators") or [])[:6]), "| related:", [x.get("relatedIdentifier") for x in (a.get("relatedIdentifiers") or [])[:5]])
    print(clean(" ".join(x.get("description") or "" for x in a.get("descriptions") or []))[:3200])
    if "zenodo" in d:
        z = get("https://zenodo.org/api/records/" + d.split(".")[-1])
        if z is not None:
            j = z.json()
            print("   Zenodo access:", j["metadata"].get("access_right"), "| licence:", (j["metadata"].get("license") or {}).get("id"), "| files:", [(f.get("key"), round(f.get("size", 0) / 1e6, 1)) for f in j.get("files", [])[:12]])
    if "figshare" in d:
        n = re.search(r"figshare\.(\d+)", d).group(1)
        z = get("https://api.figshare.com/v2/articles/" + n)
        if z is not None:
            j = z.json()
            print("   Figshare licence:", (j.get("license") or {}).get("name"), "| files:", [(f.get("name"), round(f.get("size", 0) / 1e6, 1)) for f in j.get("files", [])[:12]])
    time.sleep(.6)
# PhysioNet's own list, as text: titles with blood pressure, PPG or wearable
r = get("https://physionet.org/about/database/")
if r is not None:
    names = [(clean(m.group(2)), m.group(1)) for m in re.finditer(r'<a href="(/content/[^"]+)">(.*?)</a>', r.text, re.S)]
    print("\nPhysioNet titles read:", len(names))
    for t, u in names:
        if re.search(r"blood|pressure|photopleth|PPG|wearable|pulse|hemodynam|haemodynam|vital|cuffless|watch|anaesth|anesth|surg|sedation|emergency|intensive|waveform|sleep|exercise|autonomic|syncope|tilt|hypotens", t, re.I):
            print("  ", t[:130], "|", u)
print("DONE")
