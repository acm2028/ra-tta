"""Experiment 2: the supplement of the paper. Every table is read from the saved logs in exp2/results, so no number is typed by hand. Writes exp2/paper/supplement.tex.
python exp2/scripts/83_supplement.py [OUT.tex]"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
LOG = lambda n: (HERE / "results" / f"{n}.txt").read_text(encoding="utf-8").splitlines()
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper" / "supplement.tex"
WORDS = [("the method with the closed last layer", "the model with the network as it came from surgery, new last layer"), ("the method without any signal", "built without the pulse"),
         ("the method with a step counter instead of the pulse", "arm position, movement and steps in place of the pulse"), ("the method with a network updated without true readings", "updated without true readings (chosen: 1 step)"),
         ("updated, 1 steps", "updated without true readings, 1 step"), ("updated, 3 steps", "updated without true readings, 3 steps"), ("updated, 10 steps", "updated without true readings, 10 steps"),
         ("nobody of the new place teaches (numbers of the surgery patients)", "no volunteers of the new place"), ("without the pulse signal", "built without the pulse"), ("one expert, one trust for everybody", "one expert"),
         ("whole network, last offset", "whole network, corrected by the last own reading"), ("own average pulled to the simple guess", "own average pulled to the start level"), ("whole network taught by the own readings", "whole network trained on the own readings"),
         ("boosting that knows the age of the reading", "gradient boosting that knows the age of the reading"), ("the method", "the model"), (" at the start", " at the start")]


def tex(s):
    """A piece of a log as LaTeX: 11.62 (+1.42 (+1.35 to +1.49)) becomes two lines, minus signs become real ones."""
    s = str(s).strip()
    for a, b in WORDS:
        if s == a or (a == "the method" and a in s):
            s = s.replace(a, b)
    m = re.fullmatch(r"([\d.]+) \(([+-][\d.]+) \(([+-][\d.]+) to ([+-][\d.]+)\)\)", s)
    if m:
        s = f"{m[1]} NEWLINE{m[2]} ({m[3]} to {m[4]})"
    s = re.sub(r"(?<![\w.])-(?=\d)", "MINUS", s)
    s = "--" if s in ("-", "") else s
    s = s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("<", "$<$").replace(">", "$>$")
    s = re.sub(r" NEWLINE(.*)", r"\\newline{\\scriptsize \1}", s)
    return s.replace("MINUS", "$-$").replace("+", "$+$")


def rows(log, after, nth=0):
    """The Markdown table that follows the nth line which begins with `after`: head, lines."""
    L = LOG(log)
    at = [i for i, v in enumerate(L) if v.startswith(after)][nth] + 1
    while not L[at].startswith("|"):
        at += 1
    out = []
    while at < len(L) and L[at].startswith("|"):
        out.append([c.strip() for c in L[at].strip().strip("|").split("|")])
        at += 1
    return out[0], out[2:]


def table(label, caption, head, lines, widths, note="", size="footnotesize", groups=None):
    """widths: one letter or width per column: l, r, or a number (mm, text that may break)."""
    spec = "@{}" + "".join(w if isinstance(w, str) else f"P{{{w}mm}}" for w in widths) + "@{}"
    body = []
    for v in lines:
        body.append(rf"\multicolumn{{{len(widths)}}}{{@{{}}l}}{{\textbf{{{v}}}}} \\" if isinstance(v, str) else " & ".join(v) + r" \\")
    h = " & ".join(head) + r" \\"
    return "\n".join([rf"\begingroup\{size}\setlength{{\tabcolsep}}{{3.5pt}}", rf"\begin{{longtable}}{{{spec}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", h, r"\midrule\endfirsthead",
                      rf"\multicolumn{{{len(widths)}}}{{@{{}}l}}{{Table \thetable, continued}} \\ \toprule", h, r"\midrule\endhead", r"\bottomrule\endlastfoot", *body, r"\end{longtable}", *([rf"\noindent {note}\par"] if note else []), r"\medskip\endgroup", ""])


def own(log, bp, drop=()):
    """Errors by the number of own readings."""
    h, r = rows(log, f"{bp}: mean error in mmHg")
    keep = [i for i, c in enumerate(h) if c not in drop]
    return [h[i] for i in keep], [[v[i] for i in keep] for v in r]


def number(log, pattern, nth=0):
    """The groups of the nth line that fits."""
    return [m for m in (re.search(pattern, v) for v in LOG(log)) if m][nth].groups()


PLACES = [("locked_question_1", "intensive care"), ("locked_question_2", "worn sensor, 24 hours"), ("locked_seoul", "surgery")]
E = [tex(v) for v in ()]
S = []
add = S.append

# ---------------------------------------------------------------- S2 errors by the number of own readings
T = {}
for log, place in PLACES:
    for bp in ("SBP", "DBP"):
        h, r = own(log, bp)
        names = {"own readings": "Own readings", "people": "People", "the method": "Model", "last reading kept": "Last reading kept", "mean of the last three": "Mean of the last three", "own average": "Own average", "own average and time of day": "Own average and time of day",
                 "simple guess": "Simple guess" if "worn" in place else "Average of the place"}
        say = lambda c: "every own reading of the schedule" if c == "schedule" else "none" if c.startswith("no own") else f"the first {c.split()[0]}" if c.split()[0] != "1" else "the first one"
        w = [24, "r", "r"] + [25 if len(h) == 7 else 21] * (len(h) - 3)
        T[place, bp] = (names, h, [[say(v[0]), v[1], tex(v[2]), *[tex(x) for x in v[3:]]] for v in r], w)

if __name__ == "__main__":
    for k, (names, h, r, w) in T.items():
        print(k, h, r[0])
