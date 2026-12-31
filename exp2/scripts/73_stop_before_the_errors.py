"""Technical trial of 61_locked_24_hours.py: everything runs up to the stored estimates and their fingerprint, then the run stops before the first error is calculated. It shows whether the files of
the locked people can be read from start to end, and says nothing about how good any method is. bundle.py puts this text in front of the script (BEFORE=...)."""
import glob as _g
import os as _os
import sys as _sys
from pathlib import Path as _P

_sys.path[:0] = [_os.environ.get("EXP2_LIB") or str(_P(_g.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as _Z  # noqa: E402


def _stop(*a, **k):
    print("\nTECHNICAL TRIAL: every estimate is stored, no error has been calculated. Stopped on purpose.", flush=True)
    raise SystemExit(0)


_Z.person_errors = _Z.answers = _stop
print("TECHNICAL TRIAL: this run stops before the first error is calculated", flush=True)
