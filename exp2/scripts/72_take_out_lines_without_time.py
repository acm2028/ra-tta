"""Experiment 2, question 2, repair after the technical stop of 1 January 2027: lines without a time stamp are taken out of the measurement table before the registered script reads it. A reading
without a time cannot be placed in the schedule. The registered script 61_locked_24_hours.py and its libraries stay as they are; they find the shortened table by the setting EXP2_TSV.
bundle.py puts this text in front of the script (BEFORE=...)."""
import glob as _g
import os as _os

_from = _os.environ.get("EXP2_TSV") or _g.glob("/kaggle/input/**/measurements_oscillometric.tsv", recursive=True)[0]
_to, _out, _kept = _os.environ.get("EXP2_TSV_SHORT", "/tmp/measurements_oscillometric.tsv"), 0, 0
with open(_from) as _f, open(_to, "w") as _w:
    _head = _f.readline()
    _w.write(_head)
    _k = _head.rstrip("\n").split("\t").index("date_time")
    for _line in _f:
        if _line.rstrip("\n").split("\t")[_k].strip().lower() in ("", "nan", "na", "nat", "none", "null"):
            _out += 1
        else:
            _kept += 1
            _w.write(_line)
_os.environ["EXP2_TSV"] = _to
print(f"measurement table: {_kept} lines kept, {_out} lines without a time stamp taken out", flush=True)
