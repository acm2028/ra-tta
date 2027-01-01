"""Puts together the folder that can be made public with the paper: python exp2/scripts/lib/public_package.py FOLDER

Scripts, shared code, tests, printed logs, the list of changes, public/README.md and public/RULES.md. Left out: the diary, the plan, letters, scripts that only looked for datasets, tests that need the package of experiment 1, and the rows of the list of changes that
are about those. Nothing is published by this script; it writes a folder and a zip file. It stops if a private word is left."""
import re
import shutil
import sys
from pathlib import Path

HERE, OUT = Path(__file__).resolve().parents[2], Path(sys.argv[1])
NOT = {"07_find_datasets.py", "07b_dataset_details.py", "07c_look_at_layout.py", "07d_look_at_barcelona.py", "07e_count_barcelona.py", "registration_answers.py", "registration_zip.py", "public_package.py",
       "test_networks.py", "test_net_library.py", "test_raw.py", "fake_raw.py", "fake_archive.py"}
if OUT.exists():
    shutil.rmtree(OUT)
for part, kind in (("scripts", "*.py"), ("scripts/lib", "*.py"), ("tests", "*.py"), ("results", "*.txt"), ("results", "*.csv")):
    (OUT / part).mkdir(parents=True, exist_ok=True)
    for f in sorted((HERE / part).glob(kind)):
        if f.name not in NOT:
            shutil.copy(f, OUT / part / f.name)
for name in ("README.md", "RULES.md"):
    shutil.copy(HERE / "public" / name, OUT / name)
text = (HERE / "CHANGES.md").read_text(encoding="utf-8")
keep = [v for v in text.splitlines() if not re.match(r"\| 11 \||\| 31 Dec 2026 \| How is the paper published|\| 1 Jan 2027 \| One paper for both experiments", v)]
text = "\n".join(keep) + "\n\nChange 11 took out a small dataset that was never used and had no rule of its own. Two rows about the way of publication are left out.\n"
text = text.replace(" Why, and how others do it: [PLAN.md](PLAN.md), end of section 12.", "").replace("[log.md](log.md)", "our diary").replace("[registration-update-1.txt](registration-update-1.txt), ", "")
(OUT / "CHANGES.md").write_text(text, encoding="utf-8")

PRIVATE = [r"CRHE", r"barcelona", r"[\w.+-]+@[\w-]+\.[a-z]{2,}", r"GH_TOKEN", r"x-access-token", r"/home/claude", r"/root/", r"ChatGPT", r"\bp0\d{5}\b", r"mimic:\d+", r"PLAN\.md"]
bad = []
for f in sorted(OUT.rglob("*")):
    if f.is_file():
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for pat in PRIVATE:
                if re.search(pat, line, re.I) and not (f.name == "exp2method.py" and "PLACES = " in line) and not f.name.startswith("fake_"):
                    bad.append(f"{f.relative_to(OUT)}:{n}: {pat}: {line.strip()[:140]}")
print("\n".join(bad) or "no private word found")
print(sum(f.is_file() for f in OUT.rglob("*")), "files,", sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) // 1000, "kB")
if bad:
    raise SystemExit("not zipped")
print(shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name))
