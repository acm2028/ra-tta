"""Turns exp2/REGISTRATION.md into plain answers, one block for each field of the
form "Secondary Data Preregistration" on osf.io. The wording is not changed: only
bold, links and tables become plain text, because the form shows plain text, and
references such as "under 7" name the field of the form instead of our number.

    python exp2/scripts/lib/registration_answers.py OUT.txt
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
TEXT = (HERE / "REGISTRATION.md").read_text(encoding="utf-8")

# page of the form, field, our number, one line only?
FORM = [
    ("Study Information", "Research Questions", 3, False),
    ("Study Information", "Hypotheses", 4, False),
    ("Data Description", "Datasets used", 5, False),
    ("Data Description", "Data availability", None, False),
    ("Data Description", "Data access", 6, True),
    ("Data Description", "Data identifiers", 7, True),
    ("Data Description", "Access date", 8, True),
    ("Data Description", "Data collection procedures", 9, False),
    ("Data Description", "Codebook", 10, False),
    ("Variables", "Manipulated variables", 11, False),
    ("Variables", "Measured variables", 12, False),
    ("Variables", "Unit of analysis", 13, False),
    ("Variables", "Missing data", 14, False),
    ("Variables", "Statistical outliers", 15, False),
    ("Variables", "Sampling weights", 16, False),
    ("Knowledge of Data", "Prior Publication/Dissemination", 17, False),
    ("Knowledge of Data", "Prior knowledge", 18, False),
    ("Analyses", "Statistical models", 19, False),
    ("Analyses", "Effect size", 20, False),
    ("Analyses", "Statistical power", 21, False),
    ("Analyses", "Inference criteria", 22, False),
    ("Analyses", "Assumption Violation/ Model Non-Convergence", 23, False),
    ("Analyses", "Reliability and Robustness Testing", 24, False),
    ("Analyses", "Exploratory analysis", 25, False),
]


REFERENCES = [
    ("The web pages of the datasets under 7", "The web pages of the datasets under “Data identifiers”"),
    ("(table below)", "(schedule under “Measured variables”)"),
    ("(list with fingerprint below)", "(list with fingerprint under “Statistical models”)"),
    ("are listed under 20", "are listed under “Effect size”"),
    ("by the rule under 13", "by the rule under “Unit of analysis”"),
]


def plain(s):
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\2", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    return s.replace("`", "").replace("\\", "")


def table(lines):
    cells = [[plain(c.strip()) for c in l.strip().strip("|").split("|")] for l in lines]
    head, rows = cells[0], cells[2:]
    first = "Question " if head[0].startswith("Question") else ""
    out = []
    for r in rows:
        r[0] = first + r[0]
        if len(head) == 2:
            out.append(f"- {r[0]}: {r[1]}")
        else:
            out.append(f"- {r[0]}")
            out += [f"    {h}: {c}" for h, c in zip(head[1:], r[1:]) if c not in ("–", "")]
    return out


def body(md):
    out, rows = [], []
    for l in md.strip().split("\n") + [""]:
        if l.startswith("|"):
            rows.append(l)
            continue
        if rows:
            out += table(rows)
            rows = []
        out.append(plain(l))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def answers():
    text = TEXT
    for old, new in REFERENCES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    main, rest = text.split("## Fingerprints\n")
    prints = rest.split("## What is still open")[0]
    main = main.split("## Study information\n")[1]
    main = re.sub(r"^## .*$", "", main, flags=re.M)
    found = {}
    parts = re.split(r"^\*\*(\d+)\. ([^*]+)\*\*", main, flags=re.M)
    for n, _, text in zip(parts[1::3], parts[2::3], parts[3::3]):
        found[int(n)] = body(text)
    assert sorted(found) == list(range(1, 26)), sorted(found)
    found[19] += "\n\nFingerprints (sha256) of what is frozen:\n" + body(prints)
    return found


def start():
    """The instructions and the first page of the form, from the same document."""
    s = TEXT.split("## The first page of the form\n")[1].split("## Study information")[0]
    return body(s).replace("the title under 1.", answers()[1])


if __name__ == "__main__":
    a = answers()
    line = "=" * 72
    out = ["ANSWERS FOR THE FORM “Secondary Data Preregistration” ON OSF.IO",
           "Copy what stands under each line of dashes into the field of that name.",
           "", line, "FIRST PAGE (metadata)", line, start(), ""]
    page = None
    for p, name, n, one in FORM:
        if p != page:
            out += ["", line, f"PAGE: {p}", line]
            page = p
        out += ["", f"[ {name} ]", "-" * 40]
        if n is None:
            out.append("(boxes to tick, nothing to copy) Tick the first two: “The dataset is publicly available” "
                       "and “The dataset is available through protected access”.")
        else:
            out.append(re.sub(r"\s*\n\s*(?:- )?", " ", a[n]) if one else a[n])
        if name == "Codebook":
            out.append("\n(not to copy) Attach the file experiment-2-registration-code.zip here.")
    Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("written", sys.argv[1], len("\n".join(out)), "characters")
