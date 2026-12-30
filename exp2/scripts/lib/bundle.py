"""One file for Kaggle from a script and exp2method.py: python exp2/scripts/lib/bundle.py exp2/scripts/30_split_and_dev_data.py FOLDER

A notebook cannot read this private repository, so the shared code travels inside the script. The first lines of every log name the commit and the fingerprints, so each result can
be traced to its code. Prints the path and the sha256 of the written file."""
import hashlib
import subprocess
import sys
from pathlib import Path

script, out = Path(sys.argv[1]), Path(sys.argv[2])
lib = Path(__file__).with_name("exp2method.py")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
git = lambda *a: subprocess.run(["git", "-C", str(lib.parent), *a], capture_output=True, text=True, check=True).stdout.strip()
dirty = git("status", "--porcelain", "--", str(script.resolve()), str(lib.resolve()))
if dirty and "--test" not in sys.argv:
    raise SystemExit(f"commit first:\n{dirty}")
stamp = f"commit {git('rev-parse', '--short', 'HEAD')}{' (not committed)' if dirty else ''}; {script.name} {sha(script)[:12]}; {lib.name} {sha(lib)[:12]}"
code = lib.read_text()
assert "'''" not in code and "\\" not in code.replace("\\n", "")
text = f"""# built by exp2/scripts/lib/bundle.py; {stamp}
from pathlib import Path as _P
_P("/tmp/exp2_method").mkdir(exist_ok=True)
_P("/tmp/exp2_method/exp2method.py").write_text(r'''{code}''')
print({stamp!r}, flush=True)

{script.read_text()}"""
out.mkdir(parents=True, exist_ok=True)
to = out / script.name
to.write_text(text)
print(to, sha(to), len(text), "characters")
