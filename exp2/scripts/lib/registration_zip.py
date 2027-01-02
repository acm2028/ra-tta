"""The code that goes with the public registration, as one zip file: python exp2/scripts/lib/registration_zip.py FILE.zip
Only what the locked runs need, and the tests; no data, no results, no diary. The same commit always gives the same file, so its sha256 can stand in the registration."""
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

exp2 = Path(__file__).resolve().parents[2]
git = lambda *a: subprocess.run(["git", "-C", str(exp2), *a], capture_output=True, text=True, check=True).stdout.strip()
WHAT = {"30_split_and_dev_data": "the draw: 200 people for development, 348 locked", "31_surgery_numbers": "the 14 numbers from which every new place starts",
        "47_networks_for_change_and_final": "the three final networks of the worn sensor", "50_rehearsal": "the frozen form gives the errors of the development; nothing looks ahead",
        "51_freeze": "the final settings of the worn sensor, with fingerprint", "52_lists": "the drawn lists of never-used people, with fingerprints", "60_rehearse_the_raw_data": "from the raw files to the same numbers",
        "61_locked_24_hours": "MAIN QUESTION 2", "62_locked_two_visits": "MAIN QUESTION 3", "63_boston_data": "reads the locked patients of Boston", "64_judge_boston": "MAIN QUESTION 1; with EXP2_PLACE=Seoul the supporting group",
        "65_locked_24_hours_networks": "supporting: networks for the comparison methods", "66_seoul_data": "supporting: reads the locked patients of Seoul", "67_locked_steps": "supporting: arm position and steps",
        "45_comparison_again": "supporting: other methods on the people of question 2", "48_when_things_change": "supporting: age of the reading, day and night, posture, exercise"}
files = [exp2 / "scripts" / f"{k}.py" for k in WHAT] + sorted((exp2 / "scripts" / "lib").glob("exp2*.py")) + sorted((exp2 / "tests").glob("*.py"))
dirty = git("status", "--porcelain", "--", *map(str, files))
if dirty:
    raise SystemExit(f"commit first:\n{dirty}")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
note = ["Code of the registered runs. Commit " + git("log", "-1", "--format=%H", "--", *map(str, files)), "",
        "The locked scripts stop unless they are given the address of the registration and the date of the second yes (scripts/lib/exp2final.py, unlocked()).",
        "scripts/lib/exp2method.py: schedule, start level, experts, range, simple rules, statistics. exp2lib.py: the Gaussian process. exp2final.py: frozen form, the three answers. exp2net.py: networks.",
        "exp2raw.py: reads Aurora-BP. exp2report.py: supporting tables. tests/: artificial people, no real data.", "", "sha256, file, purpose"]
note += [f"{sha(p)}  {p.relative_to(exp2)}" + (f"  {WHAT[p.stem]}" if p.stem in WHAT else "") for p in files]
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for name, text in [("README.txt", "\n".join(note) + "\n"), *((str(p.relative_to(exp2)), p.read_text(encoding="utf-8")) for p in files)]:
        z.writestr(zipfile.ZipInfo(f"exp2-code/{name}", (2026, 12, 30, 0, 0, 0)), text, zipfile.ZIP_DEFLATED, 9)
print(note[0]); print(sha(Path(sys.argv[1])), sys.argv[1], len(files), "files")
