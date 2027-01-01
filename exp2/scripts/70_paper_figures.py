"""Experiment 2: the two result figures of the paper, drawn from the printed totals in exp2/results (no data of people are read).

draw_methods(LOG of 45_comparison_again.py, PNG): every other method against the model, average error and people who get worse, with 95% intervals.
draw_changes(LOG of 48_when_things_change.py, PNG): the model against the best simple rule in 16 situations, and the share of readings inside its 90% range.
The locked runs of 45 and 48 (EXP2_GIVEN=1) print the same tables, so the same code draws them.
draw_two_groups(LOG of 45, LOG of 64_judge_boston.py): the figure of the journal version, both groups side by side, with the share of people who get worse in numbers.
draw_changes_narrow(LOG of 48): the 16 situations again, in the width of one column of the journal, with the share inside the range in numbers."""
import re

import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory as across

INK, SOFT, MAIN = "#222222", "#6B6B6B", "#0B5394"
WIDTH = 6.38                                                          # inches: the text width of the paper
NUMBER = r"[+\-−]?\d+(?:\.\d+)?"


def table(path, title):
    """The first table after the line that begins with `title`: a list of rows, each a list of cells, without the head."""
    lines = open(path, encoding="utf-8").read().splitlines()
    i = next(k for k, v in enumerate(lines) if v.startswith(title))
    out = []
    for v in lines[i + 1:]:
        if v.startswith("|"):
            out.append([c.strip() for c in v.strip().strip("|").split("|")])
        elif out:
            break
    return out[2:]


def gap(cell):
    """'10.36 (+0.39 (+0.23 to +0.56))' or '-0.99 (-1.53 to -0.44)' -> mean, low, high of the difference."""
    v = [float(x.replace("−", "-")) for x in re.findall(NUMBER, cell)]
    return tuple(v[-3:]) if len(v) >= 3 else None


METHODS = [("Simple rules", [("last reading kept", "Last reading kept"), ("mean of the last three", "Mean of the last three"), ("own average", "Own average"), ("own average and time of day", "Own average and time of day")]),
           ("Other learning methods", [("own average pulled to the simple guess", "Own average pulled to the simple guess"), ("boosting that knows the age of the reading", "Gradient boosting"),
                                       ("linear mixed model with the signal", "Linear mixed model"), ("last layer fine-tuned on own readings", "Last layer fine-tuned"), ("whole network taught by the own readings", "Whole network trained")]),
           ("The model with one part changed", [("the method without any signal", "Without the pulse"), ("the method with a step counter instead of the pulse", "Arm position and steps for the pulse"), ("without personal weights", "Without personal weights"),
                                               ("without the 12 keep experts", "Without the 12 keep experts"), ("one expert, one trust for everybody", "One expert instead of 120")])]
CHANGES = [("After one own reading", ["A. one reading, under 4 hours old", "4 to 8 hours", "8 to 12 hours", "12 to 18 hours", "over 18 hours"], ["under 4 hours", "4 to 8 hours", "8 to 12 hours", "12 to 18 hours", "over 18 hours"]),
           ("Own readings every 4 hours", ["B. schedule, day (8 to 22 h)", "night (0 to 6 h)", "early morning (6 to 8 h)"], ["day, 8 to 22 h", "night, 0 to 6 h", "early morning, 6 to 8 h"]),
           ("Posture", ["C. sitting, arm with the sensor held up", "lying", "standing, arm down", "standing, arm with the sensor held up"], ["sitting, arm held up", "lying", "standing, arm down", "standing, arm held up"]),
           ("Exercise", ["D. walking", "running", "cool down 1", "cool down 2"], ["right after slow cycling", "right after fast cycling", "3 minutes of rest", "6 minutes of rest"])]


def places(groups, room=1.25):
    """Heights of the headings and of the rows below them, from the top down."""
    y, heads, rows = 0., [], []
    for name, items in groups:
        heads.append((y, name))
        rows.append([y - 1 - k for k in range(len(items))])
        y -= len(items) + room
    return heads, rows, y + room - .6


def bars(ax, y, v, **k):
    ax.plot([v[1], v[2]], [y, y], color=MAIN, lw=1.4, solid_capstyle="butt", zorder=2)
    ax.plot(v[0], y, "o", ms=4.2, color=MAIN, zorder=3, **k)


def quiet(ax, heads, rows, low):
    ax.set_ylim(low, .7)
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.grid(axis="x", color="#E3E3E3", lw=.6, zorder=0)
    ax.set_axisbelow(True)


def draw_methods(log):
    T = {r[0]: r for t in ("1. Other kinds of methods", "2. Other versions of the method") for r in table(log, t)}
    heads, rows, low = places(METHODS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.9), gridspec_kw={"width_ratios": [1, 1], "wspace": .13, "left": .385, "right": .985, "top": .925, "bottom": .115})
    left = across(fig.transFigure, a.transData)
    for (y0, name), ys, (_, items) in zip(heads, rows, METHODS):
        a.text(.005, y0, name, transform=left, ha="left", va="center", fontweight="bold", fontsize=8)
        for y, (key, label) in zip(ys, items):
            a.text(.02, y, label, transform=left, ha="left", va="center", fontsize=8)
            bars(a, y, gap(T[key][1]))
            v = gap(T[key][6]) if len(T[key]) > 6 and T[key][6] else None
            bars(b, y, v) if v else b.text(.35, y, "the yardstick", ha="left", va="center", fontsize=7, color=SOFT)
    for ax, label, title in ((a, "method minus model (mmHg)", "Average error"), (b, "method minus model (points)", "People who get worse")):
        quiet(ax, heads, rows, low)
        ax.axvline(0, color=INK, lw=.9, zorder=1)
        ax.set_xlabel(label)
        ax.set_title(title)
    a.set_xlim(-.45, 4.3); a.set_xticks([0, 1, 2, 3, 4])
    b.set_xlim(-5.4, 8.2); b.set_xticks([-4, -2, 0, 2, 4, 6, 8])
    return fig


def draw_changes(log):
    T = {r[0]: r for r in table(log, "SBP, mean error in mmHg")}
    heads, rows, low = places([(n, k) for n, k, _ in CHANGES])
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 4.5), gridspec_kw={"width_ratios": [1.45, 1], "wspace": .14, "left": .4, "right": .985, "top": .935, "bottom": .1})
    left = across(fig.transFigure, a.transData)
    a.text(.375, .1, "BP moved by", transform=left, ha="right", va="center", fontsize=7, color=SOFT)
    for (y0, name), ys, (_, keys, labels) in zip(heads, rows, CHANGES):
        a.text(.005, y0, name, transform=left, ha="left", va="center", fontweight="bold", fontsize=8)
        for y, key, label in zip(ys, keys, labels):
            r = T[key]
            a.text(.02, y, label, transform=left, ha="left", va="center", fontsize=8)
            a.text(.375, y, r[2].replace("-", "−"), transform=left, ha="right", va="center", fontsize=8, color=SOFT)
            bars(a, y, gap(r[5]))
            inside = float(r[9].rstrip("%"))
            b.plot([90, inside], [y, y], color=MAIN, lw=1.4, solid_capstyle="butt", zorder=2)
            b.plot(inside, y, "o", ms=4.2, color=MAIN, zorder=3)
    for ax, label, title in ((a, "model minus best simple rule (mmHg)", "Average error"), (b, "share of readings (%)", "Inside the 90% range")):
        quiet(ax, heads, rows, low)
        ax.set_xlabel(label)
        ax.set_title(title)
    a.axvline(0, color=INK, lw=.9, zorder=1); b.axvline(90, color=INK, lw=.9, zorder=1)
    a.set_xlim(-3.4, 1.); a.set_xticks([-3, -2, -1, 0, 1])
    b.set_xlim(22, 103); b.set_xticks([30, 50, 70, 90])
    return fig


# ------------------------------------------------------------------ the journal version: worn sensor and intensive care side by side
BOTH = [("Simple rules", [("last reading kept", None, "Last reading kept"), ("mean of the last three", None, "Mean of the last three"), ("own average", None, "Own average"), ("own average and time of day", None, "Own average and time of day")]),
        ("Other ways to personalize", [("whole network, last offset", "offset calibration", "Offset calibration"),
                                    ("own average pulled to the simple guess", "own average pulled to the start level", "Own average pulled to the start level"),
                                    ("boosting that knows the age of the reading", None, "Gradient boosting"), ("linear mixed model with the signal", "linear mixed model with the signal", "Linear mixed model"),
                                    ("last layer fine-tuned on own readings", None, "Last layer fine-tuned"), ("whole network taught by the own readings", None, "Whole network trained")]),
        ("The model with one part changed", [("the method without any signal", "without the pulse signal", "Without the pulse"), ("the method with a step counter instead of the pulse", None, "Arm position and steps for the pulse"),
                                            ("the method with a network updated without true readings", None, "Updated without true readings"), ("without personal weights", "without personal weights", "Without personal weights"),
                                            ("one expert, one trust for everybody", "one expert, one trust for everybody", "One expert instead of 120"),
                                            (None, "nobody of the new place teaches (numbers of the surgery patients)", "No volunteers of the new place")])]
SIMPLE = {"last reading kept": 3, "mean of the last three": 4, "own average": 5}                                    # columns of the main table of 64


def hospital(log):
    """From the log of 64_judge_boston.py: version -> (difference with interval, share of people who get worse or None)."""
    out = {r[0]: (gap(r[1]), r[3]) for r in table(log, "Other versions on the schedule")}
    row, worse = table(log, "SBP: mean error in mmHg")[0], {r[0]: r[2].split(",")[0] for r in table(log, "People who get worse than with the last reading kept")}
    return out | {k: (gap(row[c]), worse.get(k)) for k, c in SIMPLE.items()}


WHY = {"own average and time of day": "no clock", "the method with a step counter instead of the pulse": "no such sensor"}                  # why a method has no result in intensive care


def draw_two_groups(worn, icu, n_worn, n_icu, width=7.16, height=3.75, later=None, offset=None):
    """a: people with the worn sensor; b: intensive care. Dots: mean error minus that of the model, with 95% intervals; numbers at the right: share of people who get worse.
    later: log of 80_boston_rivals.py with the methods that were added in intensive care after the answers; offset: log of 86_offset_and_changes.py with the offset calibration there. Their numbers
    carry a star."""
    T = {r[0]: r for t in ("1. Other kinds of methods", "2. Other versions of the method") for r in table(worn, t)}
    H, new = hospital(icu), {}
    if later:
        new = {r[0]: (gap(r[1]), r[3]) for r in table(later, "Other versions on the schedule") if r[0] not in H and r[0] != "the method"}
    if offset:
        row = next(r for r in table(offset, "QUESTION 1, intensive care") if r[0] == "offset calibration")
        new["offset calibration"] = gap(row[2]), row[5]
    H |= new
    heads, rows, low = places([(n, k) for n, k in BOTH], room=1.15)
    heads, rows, low = [(y - 1.1, n) for y, n in heads], [[y - 1.1 for y in v] for v in rows], low - 1.1            # the first line belongs to the model itself
    fig, axes = plt.subplots(1, 2, figsize=(width, height), gridspec_kw={"wspace": .27, "left": .295, "right": .925, "top": .9, "bottom": .115})
    left = across(fig.transFigure, axes[0].transData)
    axes[0].text(.004, 0, "The model", transform=left, ha="left", va="center", fontweight="bold", fontsize=8)
    for (y0, name), ys, (_, items) in zip(heads, rows, BOTH):
        axes[0].text(.004, y0, name, transform=left, ha="left", va="center", fontweight="bold", fontsize=8)
        for y, (w, h, label) in zip(ys, items):
            axes[0].text(.016, y, label, transform=left, ha="left", va="center", fontsize=8)
            h = h or (w if w in SIMPLE or w in new else None)
            for ax, v, share in ((axes[0], gap(T[w][1]) if w else None, (T[w][5] or None) if w else None), (axes[1], *(H.get(h, (None, None)) if h else (None, None)))):
                side = across(ax.transAxes, ax.transData)
                if v:
                    bars(ax, y, v)
                else:
                    ax.text(.985, y, WHY.get(w, "not tested") if ax is axes[1] else "not tested", transform=side, ha="right", va="center", fontsize=7, color=SOFT, bbox={"facecolor": "white", "edgecolor": "none", "pad": .8})
                if share:
                    ax.text(1.115, y, share, transform=side, ha="right", va="center", fontsize=8)
                    if ax is axes[1] and h in new:
                        ax.text(1.12, y, "*", transform=side, ha="left", va="center", fontsize=8)
    for ax, title, own in ((axes[0], f"a  Worn sensor, {n_worn} people", T["the method"][5]), (axes[1], f"b  Intensive care, {n_icu} people", H["the method"][1])):
        quiet(ax, heads, rows, low)
        ax.axvline(0, color=INK, lw=.9, zorder=1)
        ax.set_xlabel("method minus model (mmHg)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=13)
        side = across(ax.transAxes, ax.transData)
        ax.text(1.115, 1.05, "harmed", transform=side, ha="right", va="center", fontsize=7.5, color=SOFT)
        ax.text(1.115, 0, own, transform=side, ha="right", va="center", fontsize=8, fontweight="bold")
        ax.plot(0, 0, "o", ms=4.2, color=INK, zorder=3)
        ax.set_xlim(-.45, 3.75); ax.set_xticks([0, 1, 2, 3])
    return fig


def draw_changes_narrow(log, width=3.5, height=4.05):
    """Dots: mean error of the model minus that of the best simple rule in this situation, with 95% intervals; numbers: how far BP had moved, and the share of readings inside the 90% range."""
    T = {r[0]: r for r in table(log, "SBP, mean error in mmHg")}
    heads, rows, low = places([(n, k) for n, k, _ in CHANGES], room=1.1)
    fig, ax = plt.subplots(figsize=(width, height), gridspec_kw={"left": .51, "right": .87, "top": .915, "bottom": .105})
    left, side, top = across(fig.transFigure, ax.transData), across(ax.transAxes, ax.transData), across(fig.transFigure, ax.transAxes)
    ax.text(.49, 1.045, "BP moved\n(mmHg)", transform=top, ha="right", va="center", fontsize=7, color=SOFT, linespacing=1.05)
    ax.text(.995, 1.045, "inside\nrange", transform=top, ha="right", va="center", fontsize=7, color=SOFT, linespacing=1.05)
    ax.text(.69, 1.045, "error of the model\nminus simple rule", transform=top, ha="center", va="center", fontsize=7, color=SOFT, linespacing=1.05)
    for (y0, name), ys, (_, keys, labels) in zip(heads, rows, CHANGES):
        ax.text(.004, y0, name, transform=left, ha="left", va="center", fontweight="bold", fontsize=7.5)
        for y, key, label in zip(ys, keys, labels):
            r = T[key]
            ax.text(.02, y, label, transform=left, ha="left", va="center", fontsize=7.5)
            ax.text(.49, y, r[2].replace("-", "\u2212"), transform=left, ha="right", va="center", fontsize=7.5)
            bars(ax, y, gap(r[5]))
            ax.text(1.33, y, r[9], transform=side, ha="right", va="center", fontsize=7.5)
    quiet(ax, heads, rows, low)
    ax.axvline(0, color=INK, lw=.9, zorder=1)
    ax.set_xlabel("mmHg", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_xlim(-2.6, .95); ax.set_xticks([-2, -1, 0])
    return fig
