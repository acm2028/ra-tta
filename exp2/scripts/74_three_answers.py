"""Experiment 2: the three main answers together, by Holm's correction as registered (answer 22): the first yes needs a 98.333% interval, the next one 97.5%, the last one 95%.
Reads the printed answers of the three locked runs: python exp2/scripts/74_three_answers.py [LOG of question 1] [LOG of question 2] [LOG of question 3]"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "results"
LEVELS = (98.333, 97.5, 95.)
logs = [Path(v) for v in sys.argv[1:]] or [HERE / f"locked_question_{k}.txt" for k in (1, 2, 3)]


def printed(text):
    """level -> yes or no, as the locked run printed it."""
    found = {float(q): a == "YES" for q, a in re.findall(r"(?:all three rules|the rule) at ([\d.]+)%: (YES|NO)", text)}
    assert sorted(found) == sorted(LEVELS), found
    return found


def holm(passes):
    """Each yes opens the next, easier level; the same steps as exp2final.holm()."""
    yes = []
    for q in LEVELS:
        ready = [k for k in passes if k not in yes and passes[k][q]]
        if not ready:
            break
        yes.append(ready[0])
    return {k: k in yes for k in passes}


if __name__ == "__main__":
    texts = {k: v.read_text(encoding="utf-8") for k, v in enumerate(logs, 1) if v.exists()}
    passes = {k: printed(v) for k, v in texts.items()}
    for k, v in texts.items():
        lines = v.splitlines()
        i = next(j for j, s in enumerate(lines) if re.match(rf"MAIN QUESTION {k}, \d+ people", s))
        print(lines[i], *[s for s in lines[i + 1:i + 5] if s.startswith("  ") and "rule" not in s[:22]], sep="\n")
        print("  passes at " + ", ".join(f"{q:g}%: {'yes' if passes[k][q] else 'no'}" for q in LEVELS) + "\n")
    if len(passes) < 3:
        print(f"only {len(passes)} of 3 questions have been answered; the correction over all three waits")
    else:
        print("WITH HOLM'S CORRECTION: " + "; ".join(f"question {k} {'YES' if v else 'NO'}" for k, v in holm(passes).items()))
