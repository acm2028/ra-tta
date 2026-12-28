"""Experiment 2: how is the 24-hour set from Warwick organised (Dryad, CC0, doi 10.5061/dryad.qjq2bvqpk)? Column names, counts and the readme only; no blood pressure value."""
import io
import re

import pandas as pd
import requests

S = requests.Session()
S.headers["User-Agent"] = "dataset-search (research, one connection)"
v = S.get("https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.qjq2bvqpk", timeout=60).json()
F = S.get("https://datadryad.org" + v["_links"]["stash:version"]["href"] + "/files", timeout=60).json()["_embedded"]["stash:files"]
got = {}
for f in F:
    link = f["_links"].get("stash:download", {}).get("href") or f["_links"]["self"]["href"] + "/download"
    print(f["path"], round(f["size"] / 1e6, 2), "MB", link)
    if f["size"] < 3e6:
        for u in ("https://datadryad.org" + link, "https://datadryad.org/stash/downloads/file_stream/" + re.findall(r"\d+", f["_links"]["self"]["href"])[-1]):
            r = S.get(u, timeout=120)
            print("   ", r.status_code, r.headers.get("Content-Type"), len(r.content))
            if r.status_code == 200 and not r.content[:300].lstrip().lower().startswith((b"<!doctype", b"<html")):
                got[f["path"]] = r.content
                break
print("\nREADME\n", got.get("README.md", b"not readable").decode("utf-8", "replace")[:9000])
for name, raw in got.items():
    if name.endswith(".csv"):
        d = pd.read_csv(io.BytesIO(raw))
        print("\n", name, d.shape, list(d.columns))
    if name.endswith(".xlsx"):
        for s, d in pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None).items():
            head = [str(c)[:30] for c in d.iloc[0]]
            print("\n", name, "| sheet", s, d.shape, "| first row:", head if sum(bool(re.search("[A-Za-z]", h)) for h in head) > len(head) / 2 else "(values)", "| types:", [str(t) for t in d.iloc[1:].infer_objects().dtypes][:14])
print("DONE")
