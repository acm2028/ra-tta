"""Experiment 2: the two result figures of the paper, drawn from the printed totals in exp2/results (no data of people are read).

draw_methods(LOG of 45_comparison_again.py, PNG): every other method against the model, average error and people who get worse, with 95% intervals.
draw_changes(LOG of 48_when_things_change.py, PNG): the model against the best simple rule in 16 situations, and the share of readings inside its 90% range.
The locked runs of 45 and 48 (EXP2_GIVEN=1) print the same tables, so the same code draws them."""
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
