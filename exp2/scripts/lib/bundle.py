"""One file for Kaggle from a script and the shared code that it imports: python exp2/scripts/lib/bundle.py exp2/scripts/30_split_and_dev_data.py FOLDER [KEY=VALUE ...]

A notebook cannot read this private repository, so the shared code travels inside the script. The first lines of every log name the commit and the fingerprints, so each result can
be traced to its code. Prints the path and the sha256 of the written file."""
import base64
import hashlib
import re
import subprocess
import sys
import zlib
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
if len(write) + len(script.read_text()) > 60000:                      # Kaggle takes at most 64 KB through its interface: the same files, compressed
    packed = {v.name: base64.b64encode(zlib.compress(v.read_bytes(), 9)).decode() for v in libs}
    assert all(zlib.decompress(base64.b64decode(k)) == v.read_bytes() for v, k in zip(libs, packed.values()))
    write = "# the shared code of the commit named above (exp2/scripts/lib), compressed only because of the size limit for a text; it is written out as plain files\nimport base64 as _b, zlib as _z\n"
    for name, k in packed.items():
        lines = "\n".join(k[i:i + 200] for i in range(0, len(k), 200))
        write += f'_P("/tmp/exp2_method/{name}").write_bytes(_z.decompress(_b.b64decode("""{lines}""")))\n'
text = f"""# built by exp2/scripts/lib/bundle.py; {stamp}
from pathlib import Path as _P
_P("/tmp/exp2_method").mkdir(exist_ok=True)
{write}{f"import os as _os; _os.environ.update({given!r})" + chr(10) if given else ""}print({stamp!r}, flush=True)

{script.read_text()}"""
out.mkdir(parents=True, exist_ok=True)
to = out / (script.stem + "".join("_" + re.sub(r"[^\w.-]", "", v)[:40] for v in given.values()) + ".py")
to.write_text(text)
print(to, sha(to), len(text), "characters")
