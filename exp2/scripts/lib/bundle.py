"""One file for Kaggle from a script and the shared code that it imports: python exp2/scripts/lib/bundle.py exp2/scripts/30_split_and_dev_data.py FOLDER [KEY=VALUE ...]

A notebook cannot read this private repository, so the shared code travels inside the script. The first lines of every log name the commit and the fingerprints, so each result can
be traced to its code. Prints the path and the sha256 of the written file."""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

script, out = Path(sys.argv[1]), Path(sys.argv[2])
given = dict(v.split("=", 1) for v in sys.argv[3:] if "=" in v)       # settings such as EXP2_REPEATS=0,1; they stand in the first line of the log
lib = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
git = lambda *a: subprocess.run(["git", "-C", str(lib), *a], capture_output=True, text=True, check=True).stdout.strip()
libs, todo = [lib / "exp2method.py"], [script, lib / "exp2method.py"]
while todo:                                                           # exp2lib.py is attached as a dataset of its own (ra-tta-exp2-code)
    for name in re.findall(r"^\s*import (exp2\w+)", todo.pop().read_text(), re.M):
        v = lib / f"{name}.py"
        if name != "exp2lib" and v not in libs:
            libs.append(v); todo.append(v)
dirty = git("status", "--porcelain", "--", str(script.resolve()), *map(str, libs))
if dirty and "--test" not in sys.argv:
    raise SystemExit(f"commit first:\n{dirty}")
stamp = f"commit {git('rev-parse', '--short', 'HEAD')}{' (not committed)' if dirty else ''}; {script.name} {sha(script)[:12]}; " + "; ".join([f"{v.name} {sha(v)[:12]}" for v in libs] + [f"{k}={v}" for k, v in given.items()])
write = ""
for v in libs:
    code = v.read_text()
    piece = f"r'''{code}'''"
    assert "'''" not in code and eval(piece) == code, v.name          # what the notebook writes is this file, letter by letter
    write += f"_P('/tmp/exp2_method/{v.name}').write_text({piece})\n"
text = f"""# built by exp2/scripts/lib/bundle.py; {stamp}
from pathlib import Path as _P
_P("/tmp/exp2_method").mkdir(exist_ok=True)
{write}{f"import os as _os; _os.environ.update({given!r})" + chr(10) if given else ""}print({stamp!r}, flush=True)

{script.read_text()}"""
out.mkdir(parents=True, exist_ok=True)
to = out / (script.stem + "".join("_" + re.sub(r"[^\w.-]", "", v)[:40] for v in given.values()) + ".py")
to.write_text(text)
print(to, sha(to), len(text), "characters")
