"""One file for Kaggle from a script and the shared code that it imports: python exp2/scripts/lib/bundle.py exp2/scripts/30_split_and_dev_data.py FOLDER [KEY=VALUE ...]
The shared code alone, as two notebooks that only write it out: python exp2/scripts/lib/bundle.py --shared FOLDER

A notebook cannot read this private repository, so the shared code travels inside the script. If the text would be longer than Kaggle's interface takes, the script reads the shared code from the two
notebooks ra-tta-exp2-shared-1 and -2 and checks the fingerprint of every file. BEFORE=FILE puts the text of another file of this folder in front of the script, which itself stays unchanged. The first lines of every log name the commit and the fingerprints, so each result can be traced to its code.
Prints the path and the sha256 of the written file."""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

lib = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
git = lambda *a: subprocess.run(["git", "-C", str(lib), *a], capture_output=True, text=True, check=True).stdout.strip()
SHARED = [["exp2method.py", "exp2final.py", "exp2report.py"], ["exp2net.py", "exp2raw.py"]]


def clean(files):
    dirty = git("status", "--porcelain", "--", *map(str, files))
    if dirty and "--test" not in sys.argv:
        raise SystemExit(f"commit first:\n{dirty}")
    return f"commit {git('rev-parse', '--short', 'HEAD')}{' (not committed)' if dirty else ''}"


def plain(v, folder):
    """A line of code that writes this file, letter by letter."""
    code = v.read_text()
    piece = f"r'''{code}'''"
    assert "'''" not in code and eval(piece) == code, v.name
    return f"_P('{folder}/{v.name}').write_text({piece})\n"


def save(name, text):
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text)
    assert len(text) < 64000, "too long for Kaggle's interface"
    print(out / name, sha(out / name), len(text), "characters")


if sys.argv[1] == "--shared":
    stamp = clean([lib / n for part in SHARED for n in part])
    for i, part in enumerate(SHARED, 1):
        marks = "; ".join(f"{n} {sha(lib / n)[:12]}" for n in part)
        save(f"shared_{i}.py", f"# Experiment 2: shared code, part {i} of {len(SHARED)}, written out for later notebooks; {stamp}; {marks}\nfrom pathlib import Path as _P\n_P('/kaggle/working/exp2_shared').mkdir(exist_ok=True)\n"
             + "".join(plain(lib / n, "/kaggle/working/exp2_shared") for n in part) + f"print({f'{stamp}; {marks}'!r})\n")
    raise SystemExit

script = Path(sys.argv[1])
given = dict(v.split("=", 1) for v in sys.argv[3:] if "=" in v)       # settings such as EXP2_REPEATS=0,1; they stand in the first line of the log
before = Path(given.pop("BEFORE")) if "BEFORE" in given else None
libs, todo = [lib / "exp2method.py"], [script, lib / "exp2method.py"]
while todo:                                                           # exp2lib.py is attached as a dataset of its own (ra-tta-exp2-code)
    for name in re.findall(r"^\s*import (exp2\w+)", todo.pop().read_text(), re.M):
        v = lib / f"{name}.py"
        if name != "exp2lib" and v not in libs:
            libs.append(v); todo.append(v)
base = lib / "exp2lib.py"
stamp = f"{clean([script.resolve(), *libs, base] + ([before.resolve()] if before else []))}; {script.name} {sha(script)[:12]}; " + (f"before it {before.name} {sha(before)[:12]}; " if before else "") + "; ".join([f"{v.name} {sha(v)[:12]}" for v in (*libs, base)] + [f"{k}={v}" for k, v in given.items()])
head = f"# built by exp2/scripts/lib/bundle.py; {stamp}\nfrom pathlib import Path as _P\n_P('/tmp/exp2_method').mkdir(exist_ok=True)\n"
write = "".join(plain(v, "/tmp/exp2_method") for v in libs)
if len(write) + len(script.read_text()) > 60000:
    print("  needs the notebooks chandra2028/ra-tta-exp2-shared-1 and -2 as sources")
    write = f"""import glob as _g, hashlib as _h
for _n, _s in {({v.name: sha(v)[:16] for v in libs})!r}.items():
    _f = [f for f in _g.glob(f"/kaggle/input/**/exp2_shared/{{_n}}", recursive=True) if _h.sha256(_P(f).read_bytes()).hexdigest()[:16] == _s]
    if not _f:
        raise SystemExit(f"{{_n}}: the attached shared code is not that of this commit")
    _P(f"/tmp/exp2_method/{{_n}}").write_text(_P(_f[0]).read_text())
"""
write += f"""import glob as _g, hashlib as _h
_f = _g.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)
if not _f or _h.sha256(_P(_f[0]).read_bytes()).hexdigest()[:16] != {sha(base)[:16]!r}:
    raise SystemExit("exp2lib.py: the attached code is not that of this commit")
"""
set_ = f"import os as _os; _os.environ.update({given!r})\n" if given else ""
save(script.stem + "".join("_" + re.sub(r"[^\w.-]", "", v)[:40] for v in given.values()) + ".py", f"{head}{write}{set_}print({stamp!r}, flush=True)\n\n{before.read_text() + chr(10) if before else ''}{script.read_text()}")
