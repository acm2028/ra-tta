"""Experiment 2: which public datasets hold wearable or clinical ECG/PPG together with blood pressure? Registries only, no data is downloaded."""
import html
import json
import re
import time

import requests

S = requests.Session()
S.headers["User-Agent"] = "dataset-search (research, one connection)"
BP = re.compile(r"blood[\s-]*pressure|\bABPM\b|\bNIBP\b|\bABP\b|hypertensi|cuff-?less|oscillometr|arterial line", re.I)
SIG = re.compile(r"photopleth|\bPPG\b|electrocardio|\bECG\b|\bEKG\b|pulse wave|bio-?impedance|seismocardio|ballistocardio|smart-?watch|wearable|wrist|earable|ear-?worn", re.I)
found = {}


def add(src, title, doi, year, text, url=""):
    text = re.sub(r"<[^>]+>|\s+", " ", html.unescape(text or "")).strip()
    title = re.sub(r"<[^>]+>|\s+", " ", html.unescape(title or "")).strip()
    both = title + " " + text
    if BP.search(both) and SIG.search(both):
        k = re.sub(r"\W+", "", title.lower())[:70]
        if k not in found or len(text) > len(found[k][4]):
            found[k] = (src, title, doi, year, text, url)


def get(url, **kw):
    for k in range(4):
        try:
            r = S.request(kw.pop("method", "GET"), url, timeout=60, **kw)
            if r.status_code == 200:
                return r
            print("  status", r.status_code, url[:110])
            if r.status_code in (400, 401, 403, 404):
                return None
        except requests.RequestException as e:
            print("  ", repr(e)[:120])
        time.sleep(3 * (k + 1))
    return None


# 1. PhysioNet: every published project
r = get("https://physionet.org/rest/database-list/")
n = 0
if r is not None:
    try:
        for d in r.json():
            n += 1
            add("PhysioNet", f"{d.get('title')} v{d.get('version')}", d.get("doi") or d.get("version_doi") or "", str(d.get("publish_date", ""))[:4], d.get("abstract", "") , "https://physionet.org/content/" + str(d.get("slug")))
    except Exception as e:
        print("physionet json", repr(e)[:200])
print("PhysioNet projects read:", n, "| kept", len(found), flush=True)

# 2. DataCite: Zenodo, Figshare, Mendeley Data, IEEE DataPort, Dryad, Dataverse, university archives
Q = ["photoplethysmography blood pressure", "PPG ECG blood pressure", "cuffless blood pressure", "wearable blood pressure", "smartwatch blood pressure", "ambulatory blood pressure monitoring wearable", "wrist PPG blood pressure",
     "pulse transit time blood pressure", "pulse arrival time blood pressure", "continuous blood pressure ECG", "finger blood pressure ECG PPG", "bioimpedance blood pressure", "ear PPG blood pressure", "seismocardiogram blood pressure",
     "ballistocardiogram blood pressure", "24-hour blood pressure ECG", "remote photoplethysmography blood pressure", "exercise blood pressure PPG", "sleep blood pressure photoplethysmography", "ICU waveform blood pressure"]
for q in Q:
    for page in (1, 2, 3):
        r = get("https://api.datacite.org/dois", params={"query": q, "resource-type-id": "dataset", "page[size]": 200, "page[number]": page})
        if r is None:
            break
        D = r.json()["data"]
        for d in D:
            a = d["attributes"]
            add(a.get("publisher") if isinstance(a.get("publisher"), str) else str(a.get("publisher")), (a.get("titles") or [{}])[0].get("title", ""), a.get("doi", ""), a.get("publicationYear", ""),
                " ".join(x.get("description") or "" for x in a.get("descriptions") or []), a.get("url") or "")
        if len(D) < 200:
            break
        time.sleep(.5)
print("after DataCite:", len(found), flush=True)

# 3. Zenodo and Figshare directly, Hugging Face
for q in ("photoplethysmography AND \"blood pressure\"", "PPG AND \"blood pressure\" AND wearable", "cuffless AND \"blood pressure\"", "smartwatch AND \"blood pressure\"", "ECG AND \"blood pressure\" AND ambulatory"):
    r = get("https://zenodo.org/api/records", params={"q": q, "type": "dataset", "size": 25, "sort": "bestmatch"})
    for d in (r.json()["hits"]["hits"] if r is not None else []):
        m = d["metadata"]
        add("Zenodo (" + str(m.get("access_right")) + ")", m.get("title"), d.get("doi", ""), str(m.get("publication_date"))[:4], m.get("description", ""), d.get("links", {}).get("self_html", ""))
for q in ("photoplethysmography blood pressure", "PPG blood pressure wearable", "cuffless blood pressure", "smartwatch blood pressure ECG"):
    r = get("https://api.figshare.com/v2/articles/search", method="POST", json={"search_for": q, "item_type": 3, "page_size": 50})
    for d in (r.json() if r is not None else []):
        add("Figshare", d.get("title"), d.get("doi", ""), str(d.get("published_date"))[:4], d.get("title", "") + " " + str(d.get("description", "")) + " photoplethysmography blood pressure?", d.get("url_public_html", ""))
for q in ("blood pressure", "ppg", "cuffless", "photoplethysmography"):
    r = get("https://huggingface.co/api/datasets", params={"search": q, "limit": 60, "full": "true"})
    for d in (r.json() if r is not None else []):
        add("Hugging Face", d.get("id"), "", str(d.get("createdAt"))[:4], " ".join([d.get("id", ""), d.get("description") or "", " ".join(d.get("tags") or [])]), "https://huggingface.co/datasets/" + str(d.get("id")))

rows = sorted(found.values(), key=lambda r: (-(len(BP.findall(r[1] + r[4])) > 0) - 2 * bool(re.search("wearable|watch|wrist|ambulat|daily", r[1] + r[4], re.I)), -int(re.sub(r"\D", "", str(r[3]))[:4] or 0)))
print("\nTOTAL", len(rows))
for r in rows:
    m = re.search(r"(\d[\d,]*)\s+(?:healthy |adult |young |older |elderly |male |female |hypertensive |unique |human |different )*(?:subjects|participants|patients|volunteers|individuals|adults|people)", r[4], re.I)
    print(f"- {r[1][:150]} | {str(r[0])[:28]} {r[3]} | {r[2] or r[5]} | n~{m.group(1) if m else '?'} | {r[4][:230]}")
json.dump(rows, open("/kaggle/working/datasets_found.json", "w")) if __import__("os").path.isdir("/kaggle/working") else None
print("DONE")
