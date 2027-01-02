"""Experiment 2: the supplement of the paper. Every table is read from the saved logs in exp2/results, so no result is typed by hand. Writes exp2/paper/supplement.tex.
python exp2/scripts/83_supplement.py [OUT.tex]"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "paper" / "supplement.tex"
LOG = lambda n: (HERE / "results" / f"{n}.txt").read_text(encoding="utf-8").splitlines()
WORDS = {"the method": "the model", "the method with the closed last layer": "the model with the surgery network and a new last layer", "the method without any signal": "built without the pulse",
         "the method with a step counter instead of the pulse": "arm position, movement and steps in place of the pulse", "the method with a network updated without true readings": "updated without true readings",
         "updated, 1 steps": "updated without true readings, 1 step (chosen)", "updated, 3 steps": "updated without true readings, 3 steps", "updated, 10 steps": "updated without true readings, 10 steps", "nobody of the new place teaches (numbers of the surgery patients)": "no volunteers of the new place",
         "without the pulse signal": "built without the pulse", "one expert, one trust for everybody": "one expert instead of 120", "whole network, last offset": "offset calibration",
         "own average pulled to the simple guess": "own average pulled to the start level", "linear mixed model with the signal": "linear mixed model", "last layer fine-tuned on own readings": "last layer fine-tuned",
         "whole network taught by the own readings": "whole network trained on the own readings", "boosting that knows the age of the reading": "gradient boosting", "no own reading": "0", "schedule": "schedule",
         "takes heart or pressure medicine": "medicine for the heart or BP", "takes none": "no such medicine", "known high blood pressure": "known high BP", "none known": "no known high BP", "simple guess": "simple guess",
         "moments without a pulse (schedule)": "schedule, moments without a pulse", "and at most 25 to each side": "also at most 25 to each side", "lower end 90 or higher": "lower end at least 90"}
SHORT = lambda c: WORDS.get(c, re.sub(r"^(\d) at the start$", r"\1", c))


def tex(s):
    """A piece of a log as LaTeX. 11.62 (+1.42 (+1.35 to +1.49)) becomes two lines; the plus signs inside an interval are left out, as in the paper; minus signs become real ones."""
    s = SHORT(str(s).strip())
    gap = lambda m: f"{m[1]} ({m[2].lstrip('+')} to {m[3].lstrip('+')})"
    G = r"([+-][\d.]+)(?: points)? \(([+-][\d.]+) to ([+-][\d.]+)\)"
    m = re.fullmatch(rf"([\d.]+%?) \({G}\)", s)
    second = ""
    if m:
        s, second = m[1], gap(re.fullmatch(G, f"{m[2]} ({m[3]} to {m[4]})"))
    elif re.fullmatch(G, s):
        s = gap(re.fullmatch(G, s))
    fix = lambda v: re.sub(r"(?<![\w.])-(?=\d)", "MINUS", v).replace("\\", "").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("<", "$<$").replace(">", "$>$").replace("MINUS", "$-$").replace("+", "$+$")
    s = "--" if s in ("-", "") else fix(s)
    return s + (rf"\newline{{\scriptsize {fix(second)}}}" if second else "")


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
    return out[0], [v + [""] * (len(out[0]) - len(v)) for v in out[2:]]


def number(log, pattern, nth=0):
    """What the brackets of the pattern hold in the nth line that fits."""
    return [m for m in (re.search(pattern, v) for v in LOG(log)) if m][nth].groups()


COUNT = [0]


def table(label, caption, head, lines, widths, note="", size="footnotesize"):
    """lines: lists of finished cells, or a string for a line of its own. widths: l, r, c or a width in mm for text that may break."""
    wide = sum(10 if isinstance(w, str) else w for w in widths) + 2.25 * (len(widths) - 1)
    assert wide <= 178.5, (label, wide)                              # the width of the text
    spec = "@{}" + "".join(w if isinstance(w, str) else f"P{{{w}mm}}" for w in widths) + "@{}"
    body = [rf"\multicolumn{{{len(widths)}}}{{@{{}}l@{{}}}}{{\textbf{{{v}}}}} \\*" if isinstance(v, str) else " & ".join(v) + (r" \\[2.5pt]" if any("\\newline" in c for c in v) else r" \\") for v in lines]
    h = " & ".join(rf"\textbf{{{c}}}" if c else "" for c in head) + r" \\"
    return "\n".join([rf"{{\{size}", rf"\begin{{longtable}}{{{spec}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", h, r"\midrule\endfirsthead",
                      rf"\multicolumn{{{len(widths)}}}{{@{{}}l}}{{Table \thetable{{}} goes on}} \\ \toprule", h, r"\midrule\endhead", r"\bottomrule\endlastfoot", *body, r"\end{longtable}}", *([rf"\noindent{{\footnotesize {note}\par}}\medskip"] if note else []), ""])


small = lambda c: "fewer than 10 numbers" if (m := re.search(r"% of (\d+)$", c)) and int(m[1]) < 10 else c
cells = lambda R, keep=None: [[tex(c) for c in (v if keep is None else [v[i] for i in keep])] for v in R]
S = []
add = S.append
B, W, Q3, SE, CO, CH, CK = "locked_question_1", "locked_question_2", "locked_question_3", "locked_seoul", "locked_comparison", "locked_when_things_change", "check_results"
PLACES = [(B, "Intensive care, question 1"), (W, "Worn sensor in daily life, question 2"), (SE, "Surgery")]

# ------------------------------------------------------------------ S1
add(r"""\section{What was registered, and where it is reported}
The registration (osf.io/8yprc) lists the supporting analyses that we report beside the answers, whatever they show. Table~\ref{s:where} says where each one is. The three questions themselves are in Table~III of the paper.
""")
where = [("Every group", None), ("diastolic pressure", r"paper, results of the questions; Tables~\ref{s:readings:B:DBP}, \ref{s:readings:W:DBP}, \ref{s:readings:S:DBP}, \ref{s:rivals:W:DBP}, \ref{s:change:DBP}"), ("each of the three training runs alone", r"Table~\ref{s:runs}"),
         ("coverage and width of the range", r"Table~\ref{s:range}"), ("no own reading, and several numbers of own readings", r"Table~IV of the paper; Tables~\ref{s:readings:B:SBP} to \ref{s:readings:S:DBP}"),
         ("Questions 1 and 2", None), ("without the pulse, without personal weights, without the twelve keep experts, with one expert", r"Tables~\ref{s:rivals:W:SBP} and \ref{s:rivals:B}"), ("harm at limits from 1 to 10 mmHg", r"Table~\ref{s:harm}"),
         ("the four numbers on low pressure", r"Table~\ref{s:show}"), ("the age of the last own reading", r"Table~\ref{s:age}"),
         ("Worn sensor", None), ("step counter in place of the pulse; other methods with the same signal and readings; update without true readings", r"Fig.~2 of the paper; Tables~\ref{s:rivals:W:SBP} and \ref{s:rivals:W:DBP}"),
         ("day and night, posture, exercise", r"Fig.~3 of the paper; Tables~\ref{s:change:SBP} and \ref{s:change:DBP}"), ("groups by sex, age, skin tone, known high BP and medicine", r"Table~\ref{s:groups}"),
         ("Two visits", None), ("after one and after three own readings, and with a reading that is a day old", r"Table~\ref{s:visits}"),
         ("Boston", None), ("a mixed model; 0, 10 and 25 volunteers", r"Table~\ref{s:rivals:B}"), ("groups by usual pressure", r"Table~\ref{s:groups}"), ("the arterial line as a second judge", r"Table~\ref{s:line}")]
add(table("s:where", "The registered supporting analyses (field 24 of the registration).", ["Registered", "Reported in"], [k if v is None else [k, v] for k, v in where], [90, 82]))

add(r"""\textbf{From the datasets to the judged people.}
\emph{Question 1, MIMIC-III:} 8,607 patients had never been used. 5,773 had no hour of PPG together with a cuff and 152 had fewer than four cuff readings; 2,682 count, 50 of them teach and 2,632 are judged.
\emph{Question 2, Aurora-BP, 24 hours:} 548 people, 200 for development and 348 locked; 342 of the locked people had at least eight valid readings in daily life and are judged.
\emph{Question 3, Aurora-BP, two visits:} 673 people in the table; those in the public sample of the dataset, whom we had looked at, were taken out; 667 count, 50 teach and 617 are judged.
\emph{Surgery, VitalDB:} 2,351 patients had never been used and had no arterial line; 8 had less than an hour of PPG and 6 had fewer than four cuff readings; 2,337 count, 50 teach and 2,287 are judged.
A pulse could be read at 90, 92, 98 and 98\% of the readings. At the other moments the model uses the rest, and the moment counts.
""")

# ------------------------------------------------------------------ S2 the model in numbers
add(r"""\section{The model in numbers}
\textbf{Signal.} PPG at 125\,Hz, windows of 10\,s, band-pass 0.5 to 8\,Hz. \textbf{Network.} A residual network with five blocks and 128 features, from our earlier study, three training runs averaged. In hospital it is used as it came from the earlier
experiment. For the forearm all weights were trained on with the readings of the development people (learning rate 0.0003, 4 epochs, both chosen by cross-validation on development people), with the pulse rate as one more input of the last layer.
\textbf{Personal model.} Table~\ref{s:numbers} gives the 14 numbers of every place, Table~\ref{s:factor} the factor of the range and Table~\ref{s:start} the start level. Each number was learned from 49 or more people. The fit uses the Adam optimizer with
300 steps and a penalty that holds every number near its start (half the squared distance; for the two averages divided by 20\mmHg{}). In the fit the squared error of one forecast counts at most 25 times its variance, in the weights of the
experts at most 16 times. The starting weights mix the weights that the volunteers give with an even start that counts as much as ten people; the twelve keep experts together get at least 10\%.
""")
if (HERE / "results" / "size_and_speed.txt").exists():
    n = lambda pattern: number("size_and_speed", pattern)
    (one, last), (three, mb), (check, nets), (each,), cpu = n(r"network: ([\d,]+) weights .*? ([\d,]+) in the last"), n(r"runs: ([\d,]+) weights, ([\d.]+) MB"), n(r"check ([\d.]+) ms, three networks ([\d.]+) ms"), n(r"intensive care: SBP and DBP at all 40 .*: (\d+) ms"), n(r"one core of: (.*)")[0]
    cpu = cpu.replace("(R)", "")
    add(rf"""\textbf{{Size and speed.}} One network has {int(one.replace(",", "")) + int(last.replace(",", "")):,} weights, the three together {three} ({mb}\,MB at 32 bits). The volunteers teach 14 numbers, 120 starting weights and 6 numbers of the
range for each pressure. On one core of a server processor ({cpu}) the filter and the check of one 10-second window took {check}\,ms and the three networks {nets}\,ms. The personal model took {each}\,ms for SBP and DBP at all 40 moments of a
person, calculated at once from the start. We did not measure it on a worn device.
""")
h, r = rows("frozen_numbers", "The 14 numbers, SBP")
_, r2 = rows("frozen_numbers", "The 14 numbers, DBP")
sym = {"average of b (mmHg)": r"average of $b$ (mmHg)$^a$", "average of m (mmHg)": r"average of $m$ (mmHg)$^a$", "sigma_A (mmHg)": r"$\sigma_A$ (mmHg)", "sigma_1 (mmHg)": r"$\sigma_1$ (mmHg)", "tau_1 (min)": r"$\tau_1$ (min)", "sigma_2 (mmHg)": r"$\sigma_2$ (mmHg)",
       "tau_2 (min)": r"$\tau_2$ (min)", "g_A": "$g_A$", "g_D": "$g_D$", "sigma_O (mmHg)": r"$\sigma_O$ (mmHg)", "sigma_E (mmHg)": r"$\sigma_E$ (mmHg)", "tau_E (min)": r"$\tau_E$ (min)", "sigma_W (mmHg)": r"$\sigma_W$ (mmHg)", "sigma_R (mmHg)": r"$\sigma_R$ (mmHg)"}
head = ["", "start: 266 surgery patients", "intensive care", "worn, 24 hours", "worn, two visits", "surgery, arm cuff"]
add(table("s:numbers", "The 14 numbers of the personal model, symbols as in the paper.", head, ["Systolic"] + [[sym[v[0]], *cells([v[1:]])[0]] for v in r] + ["Diastolic"] + [[sym[v[0]], *cells([v[1:]])[0]] for v in r2], [34, 26, 24, 24, 24, 26],
          r"$^a$ On the worn sensor both are distances from the start level and fixed at zero. $g_A$: how far the network follows the differences between people; $g_D$: how far it follows the changes inside a person. In both hospitals the network does not "
          r"follow the systolic level of people it has never seen ($g_A$ below zero), but it follows their changes."))
lines = []
for bp, name in (("SBP", "Systolic"), ("DBP", "Diastolic")):
    _, r = rows("frozen_numbers", f"Factor of the range, {bp}")
    lines += [name] + [[tex(v[0]), *[("not learned" if c == "-3.000" else tex(c)) for c in v[1:]]] for v in r]
add(table("s:factor", r"The factor $f$ of the range: $f=\max\{1,\exp(a+s\ln(1+h))\}$ with $h$ hours since the last own reading. The table gives $a$ by the number of own readings, and $s$.", ["Place", "none", "1", "2", "3 or 4", "5 or more", "$s$"], lines, [34, 20, 20, 20, 20, 22, 20],
          "Not learned: no volunteer of the two-visit group had five own readings; the factor is then 1."))
lines = []
for place, name in (("worn, 24 hours, start", "Learned from 197 development people, for question 2"), ("worn, two visits, start", "Learned from the 50 volunteers of the two-visit group, for question 3")):
    _, r = rows("frozen_numbers", place)
    nice = {"woman": "woman", "body mass index": "body mass index", "known high blood pressure": "known high BP", "medicine": "medicine for the heart or BP", "cos(2 pi h / 24)": r"$\cos(2\pi h/24)$", "sin(2 pi h / 24)": r"$\sin(2\pi h/24)$",
            "cos(4 pi h / 24)": r"$\cos(4\pi h/24)$", "sin(4 pi h / 24)": r"$\sin(4\pi h/24)$", "at the study visit": "at the study visit"}
    lines += [name] + [[nice.get(v[0], v[0]), *[tex(c) if c else "" for c in v[1:]]] for v in r if not (v[0] == "at the study visit" and "two" in place)]
add(table("s:start", r"The start level, which is also the simple guess: constant, plus for each answer (answer $-$ average) / spread $\times$ weight, plus the time of day ($h$: hour of the day). Weights in mmHg.", ["Term", "average", "spread", "SBP", "DBP"], lines, [60, 22, 22, 22, 22],
          "An answer that is missing counts as average. The same kind of formula, fitted to the network's values, is taken away from these values."))

# ------------------------------------------------------------------ S3 comparison methods
add(r"""\section{Settings of the comparison methods}
Every method got the same network, the same own readings and the same answers at the same moments as the model. Its settings were chosen on the people who taught it, by the SBP error on the schedule.
""")
add(table("s:settings", "Other ways to personalize: how they work and which settings were tried.", ["Method", "How it works", "Tried", "Chosen, worn sensor"], [
    ["offset calibration", "the last own reading plus the change of the network's value since then; without a pulse the reading is kept", "nothing to choose", "--"],
    ["own average pulled to the start level", "start level plus the average rest of the own readings; the rest is pulled to zero as if $k$ more readings had shown none", "$k$: 0.25, 0.5, 1, 2, 4", "--"],
    ["linear mixed model", "the same, with the network's value (slope inside people $\\times c$) added", "$c$: 0.5, 0.75, 1, 1.25; $k$ as above", "$c=1$, $k=1$"],
    ["last layer fine-tuned", "the same, and the last layer of the network is fitted again to the own readings by ridge regression around the general layer", "strength: 100, 300, 1000, 3000, 100000; $k$: 0.5, 1, 2", "strength 300"],
    ["whole network trained on the own readings", "all weights of the network take Adam steps on the changes inside the own readings, again after every new own reading", "rate: 0.00001, 0.00003, 0.0001; 5 or 20 steps; $k$: 0.5, 1, 2", "rate 0.00003, 5 steps, $k=1$"],
    ["gradient boosting", "learns the error of the best simple rule from the network's value, its changes, the last and the average own readings, their number, the age of the last one, pulse rate, answers and clock", "six settings: rate 0.03 to 0.1, 60 to 250 trees, 7 or 15 leaves, at least 40 or 100 readings in a leaf", "by three folds of people"],
    ["updated without true readings", "the normalization layers of the network move until its features in this person are spread like those of the training people", "1, 3 or 10 steps", "1 step"]], [30, 62, 45, 32]))

# ------------------------------------------------------------------ S4 errors by the number of own readings
add(r"""\section{Errors with no, one or many own readings}
``Schedule'': every own reading that the schedule allows. 1 to 5: only the first ones teach, and the sixth and later readings judge. 0: no own reading. Small print: difference from the model with its 95\% interval; above zero means worse than the model.
""")
for log, place in PLACES:
    for bp in ("SBP", "DBP"):
        h, r = rows(log, f"{bp}: mean error in mmHg")
        nice = {"own readings": "Own readings", "people": "People", "the method": "Model", "last reading kept": "Last reading kept", "mean of the last three": "Mean of the last three", "own average": "Own average", "own average and time of day": "Own average and time of day",
                "simple guess": "Simple guess" if log == W else "Average of the place"}
        add(table(f"s:readings:{'B' if log == B else 'W' if log == W else 'S'}:{bp}", f"{place}: mean error in {bp} (mmHg), one value per person.", [nice[c] for c in h], cells(r), [15, "r", "r"] + [25.5] * (len(h) - 3)))
lines = [[place.split(",")[0], bp, tex(n), tex(m), tex(g), tex(d)] for log, place in PLACES for bp in ("SBP", "DBP") for n, m, g, d in [number(log, rf"^  {bp}, (\d+) people: method ([\d.]+), simple guess ([\d.]+): (.*)$")]]
add(table("s:average", "Without an own reading: error of the person's average (mmHg).", ["Group", "", "People", "Model", "Simple guess or average of the place", "Model minus the other (95\\% interval)"], lines, [44, 12, 16, 16, 34, 44]))

# ------------------------------------------------------------------ S5 other methods and versions
add(r"""\section{Other methods, and the model with one part changed}
``Harmed'': people with a mean SBP error more than 2\mmHg{} above that of the last reading kept. Small print as before. On the worn sensor the table was made by another script than the answer of question 2, with networks trained again on the
same people; its errors differ from the registered ones by 0.01\mmHg{} or less on the schedule.
""")
h, r = rows(CO, "1. Other kinds of methods")
h2, r2 = rows(CO, "2. Other versions of the method")
point = lambda v: [*cells([v[:5]])[0], tex(f"{v[5]} ({v[6].replace(' points', '')})") if v[5] and v[6] else tex(v[5])]
order = ["whole network, last offset", "own average pulled to the simple guess", "linear mixed model with the signal", "last layer fine-tuned on own readings", "whole network taught by the own readings", "boosting that knows the age of the reading"]
lines = [point(r[0]), "Simple rules"] + [point(v) for v in r[1:6]] + ["Other ways to personalize"] + [point(next(v for v in r if v[0] == k)) for k in order] + ["The model with one part changed"] + [point(v) for v in r2[1:] if v[0] not in ("the method with a network updated without true readings",)]
add(table("s:rivals:W:SBP", "Worn sensor, 342 people: other methods and versions, SBP error (mmHg) by the own readings.", ["Version", "Schedule", "1 own reading", "3 own readings", "None", "Harmed (schedule), minus the model"], lines, [38, 25, 25, 25, 25, 28]))
h, r = rows(CO, "DBP")
add(table("s:rivals:W:DBP", "Worn sensor, 342 people: DBP error (mmHg).", ["Version", "Schedule", "1 own reading", "3 own readings", "None"], cells(r), [60, 27, 27, 27, 27]))
for log, label, title in ((B, "B", "Intensive care, 2,632 patients"), (SE, "S", "Surgery, 2,287 patients")):
    h, r = rows(log, "Other versions on the schedule")
    add(table(f"s:rivals:{label}", f"{title}: other methods and versions on the schedule (mmHg).", ["Version", "SBP", "DBP", "Harmed"], cells([v for v in r if not v[0].startswith("training run")]), [80, 32, 32, 20]))

if (HERE / "results" / "boston_rivals.txt").exists():
    add(r"""\textbf{Three more learning methods in intensive care (added after the answers, exploratory).} They need the pulse windows, which the locked run had not saved; the same recordings were read again, and every time, pressure and network
value had to be the stored one. The people and readings are those of question 1, and the estimates of the model are the stored ones. Each method was taught twice: by the 399 development patients together with the 50 volunteers, which is more
than the model got, and by the 50 volunteers alone.
""")
    for start, label, who in (("Other versions on the schedule, taught by", "many", "the 399 development patients and the 50 volunteers"), ("The same, taught by", "few", "the 50 volunteers alone")):
        h, r = rows("boston_rivals", start)
        add(table(f"s:added:{label}", f"Intensive care, 2,632 patients: learning methods taught by {who}, SBP error on the schedule (mmHg).", ["Method", "SBP", "Harmed, minus the model"], [[tex(v[0]), tex(v[1]), tex(f"{v[3]} ({v[4].replace(' points', '')})") if v[4] else tex(v[3])] for v in r], [80, 40, 44]))
    tried = {m[1]: m[2] for m in re.finditer(r"([\de.-]+, \d+ steps, [\d.]+) added ([\d.]+)", next(v for v in LOG("boston_networks") if "taught by 449: SBP error on the schedule" in v))}
    add(rf"""All settings were chosen on the people who teach, with the grids of the worn sensor. For the whole network the best amount of training lies inside its grid (449 patients: {tried['1e-05, 20 steps, 0.5']}\mmHg{{}} with 20 steps at a learning rate
of $10^{{-5}}$, {tried['1e-05, 5 steps, 0.5']} with 5 steps, {tried['3e-05, 20 steps, 0.5']} with 20 steps at $3\cdot10^{{-5}}$). Boosting took the largest number of trees of its grid (250), and the two fine-tuned methods the smallest number of readings added (0.5), so a wider
search could gain a little. The mixed model and the average pulled to the start level are calculated once more here, with a slightly different search for their settings than in the registered run (Table~\ref{{s:rivals:B}}).
""")

if (HERE / "results" / "offset_and_changes.txt").exists():
    OF, L = "offset_and_changes", LOG("offset_and_changes")
    find = lambda R, k: next(v for v in R if v[0] == k)
    icu, sur, worn = rows(OF, "QUESTION 1, intensive care")[1], rows(OF, "SURGERY (supporting)")[1], rows(CO, "1. Other kinds of methods")[1]
    add(r"""\textbf{Offset calibration in hospital (added after the answers, exploratory).} A common way to calibrate is the last own reading plus the change of the network's value since then. On the worn sensor this was one of the registered
supporting comparisons. Table~\ref{s:offset} puts it beside the same rule in the two hospitals, for the same judged people and readings as in the answers. Nothing was learned or chosen for it. In intensive care it is worse than the last
reading alone: the changes of the network's value add more error than they take away. In surgery, where BP moves far and the network was trained on patients of the same hospital, it is better than the last reading alone, but
not as good as the model.
""")
    line = lambda name, R: [name, tex(find(R, "the model")[1]), tex(find(R, "last reading kept")[1]), tex(f"{find(R, 'offset calibration')[1]} ({find(R, 'offset calibration')[2]})"), tex(find(R, "offset calibration")[5]), tex(f"{find(R, 'offset calibration')[3]} ({find(R, 'offset calibration')[4]})")]
    dbp, w = {v[0]: v[1] for v in rows(CO, "DBP")[1]}, find(worn, "whole network, last offset")
    add(table("s:offset", "Offset calibration on the schedule (mmHg). Small print: minus the model.", ["Group", "Model, SBP", "Last reading kept, SBP", "Offset calibration, SBP", "Harmed", "Offset calibration, DBP"],
              [line("Intensive care, 2,632 people", icu), ["Worn sensor, 342 people", tex(re.match(r"[\d.]+", find(worn, "the method")[1])[0]), tex(re.match(r"[\d.]+", find(worn, "last reading kept")[1])[0]), tex(w[1]), tex(w[5]), tex(dbp.get("whole network, last offset", "-"))],
               line("Surgery, 2,287 people", sur)], [44, 18, 24, 30, 14, 30], "The registered run on the worn sensor printed the DBP of fewer methods, and offset calibration was not among them."))
    add(r"""\textbf{Does the estimate go up and down with the cuff (added after the answers, exploratory)?} Table~\ref{s:inside} gives the correlation of estimate and reading over the judged readings of one person, averaged over people. People need at least ten judged readings, and
every method in the row must change within the person. In intensive care the model follows a person's changes only loosely: hardly better than the last reading kept in SBP (by 0.02) and slightly worse in DBP (by 0.01). Offset calibration
follows them even slightly better than the model (by 0.02 and 0.04), but its errors are larger. On the worn sensor the rule with the time of day alone already
reaches 0.40, the model 0.48. In surgery the model follows the changes best (0.51 against 0.24 of the last reading kept).
""")
    lines = []
    for start, place in (("QUESTION 1, intensive care", "Intensive care"), ("QUESTION 2, worn sensor", "Worn sensor, daily life"), ("SURGERY (supporting)", "Surgery")):
        at = next(i for i, v in enumerate(L) if v.startswith(start))
        for v in L[at:at + 12]:
            m = re.match(r"inside a person, (...): correlation of estimate and reading, (\d+) people", v)
            if m:
                c = {k: re.search(rf"(?:^|[:;] ){re.escape(k)} (-?[\d.]+)", v[v.index("readings): ") + 9:].replace(": ", "; ")) for k in ("the model", "last reading kept", "mean of the last three", "own average", "own average and time of day", "offset calibration")}
                lines.append([place, m[1], m[2], *[tex(x[1]) if x else "--" for x in c.values()]])
            if v.startswith("inside a person, DBP"):
                break
    add(table("s:inside", "Changes inside a person: average correlation of estimate and cuff reading.", ["Group", "", "People", "Model", "Last reading kept", "Mean of the last three", "Own average", "Own average and time of day", "Offset calibration"], lines, [34, 9, 14, 13, 17, 19, 15, 20, 18],
              "Offset calibration on the worn sensor was run for the comparison of errors only."))

# ------------------------------------------------------------------ S6 people who get worse
add(r"""\section{People who get worse}
Table~\ref{s:harm} gives the registered numbers at several limits. Chance: the two errors of every reading change places at random (200 rounds; the draws are not those of the rule in Table~III of the paper, so the share at 2\mmHg{} can differ
in the last digit). Table~\ref{s:chance} was added after the answers. It asks how chance has to be counted, since neighboring errors of a person go together: they are judged with the same own readings.
""")
lines = []
for log, place in PLACES:
    h, r = rows(log, "People who get worse than with the last reading kept")
    lines += [place] + cells(r)
add(table("s:harm", "Share of people with an SBP error more than a limit above that of the last reading kept, on the schedule; after the comma: share by chance alone.", ["", "1 mmHg", "2 mmHg", "3 mmHg", "5 mmHg", "10 mmHg"], lines, [43, 24, 24, 24, 24, 24]))
lines, txt = [], LOG(CK)
for title, place, best in (("QUESTION 1, intensive care:", "Intensive care, 2,632 people", "mean of the last three"), ("QUESTION 2, worn sensor:", "Worn sensor, 342 people", "own average and time of day"), ("SURGERY (supporting):", "Surgery, 2,287 people", "mean of the last three")):
    at = next(i for i, v in enumerate(txt) if v.startswith(title))
    part = txt[at:at + 14]
    lines.append(place)
    for v in part:
        m = re.search(r"more than (\d) mmHg worse than with the (.*?): ([\d.]+%) \(([\d.]+) to ([\d.]+)\); by chance alone, if single readings change places ([\d.]+%), blocks between two own readings ([\d.]+%), whole people ([\d.]+%)(?:; more than 2 mmHg better ([\d.]+%); any gain ([\d.]+%))?", v)
        if m:
            lines.append([f"{m[1]}, {'last reading kept' if m[2] == 'last reading kept' else 'best simple rule'}", tex(m[3]) + f" ({m[4]} to {m[5]})", *[tex(m[k]) for k in (6, 7, 8)], tex(m[9]) if m[9] else "", tex(m[10]) if m[10] else ""])
add(table("s:chance", "Three ways to count chance (added after the answers). Share of people whose SBP error is more than the limit above that of the last reading kept, or of the best simple rule; on the schedule.",
          ["Limit (mmHg), against", "Found (95\\% interval)", "Chance: single readings", "Chance: blocks", "Chance: whole people", "More than 2 mmHg better", "Any gain"], lines, [39, 30, 18, 18, 20, 20, 15],
          "Single readings: the two errors of each reading change places (registered). Blocks: all readings between two own readings change places together. Whole people: all readings of a person change places together. The model passes the registered rule with each of the three. "
          "Against the best simple rule on the worn sensor more people are harmed than single readings explain, and fewer than blocks explain."))

# ------------------------------------------------------------------ S7 training runs and volunteers
add(r"""\section{Training runs and volunteers}
The model averages three training runs of the network. Table~\ref{s:runs} shows what one run gives in place of the average, with all other numbers unchanged.
""")
a = number(W, r"run 1 ([\d.]+); run 2 ([\d.]+); run 3 ([\d.]+) mmHg")
b = number(Q3, r"run 1 ([\d.]+); run 2 ([\d.]+); run 3 ([\d.]+) mmHg")
pick = lambda log: [tex(re.match(r"[\d.]+", v[1])[0]) for v in rows(log, "Other versions on the schedule")[1] if v[0].startswith("training run")]
first = lambda log: tex(rows(log, "Other versions on the schedule")[1][0][1])
add(table("s:runs", "SBP error (mmHg) with one training run in place of the average of three.", ["Group", "Model", "Run 1", "Run 2", "Run 3", "Best simple rule or simple guess"], [
    ["Question 1, intensive care", first(B), *pick(B), "11.19"], ["Question 2, worn sensor", tex(number(W, r"own average and time of day': ([\d.]+) against")[0]), *a, "11.13"],
    ["Question 3, no own reading", tex(number(Q3, r"simple guess: SBP ([\d.]+) against")[0]), *b, tex(number(Q3, r"simple guess: SBP [\d.]+ against ([\d.]+)")[0])], ["Surgery", first(SE), *pick(SE), "18.12"]], [50, 18, 18, 18, 18, 40],
    "Question 3: one of the three runs alone is not better than the simple guess."))
if (HERE / "results" / "other_volunteers.txt").exists():
    add(r"""Fifty volunteers teach every place, and they are one random draw. After the answers we asked how much they matter (exploratory): twenty other random groups of 50 took their place, one after the other. For questions 1 and 3 they were
drawn from the judged people, and the registered volunteers were judged in their stead; for question 2 they were drawn from the 197 development people, and the same 342 locked people were judged. All else stayed the same.
""")
    L, lines = LOG("other_volunteers"), []
    for start, name in (("QUESTION 1", "Question 1, intensive care"), ("QUESTION 2", "Question 2, worn sensor"), ("QUESTION 3", "Question 3, no own reading")):
        at = next(i for i, v in enumerate(L) if v.startswith(start))
        lines.append(name)
        for v in L[at + 1:]:
            if v.startswith("QUESTION") or "DONE" in v:
                break
            m = re.match(r"    (.+?): registered ([+-]?[\d.]+); other draws ([+-]?[\d.]+) to ([+-]?[\d.]+), middle ([+-]?[\d.]+)(%| mmHg)", v)
            if m:
                u = " (\\%)" if m[6] == "%" else " (mmHg)"
                lines.append([m[1].replace("people more than 2 mmHg worse", "harmed").replace("error", "error of the model", 1 if m[1] == "error" else 0) + u, *[tex(m[k]) for k in (2, 3, 5, 4)]])
            m = re.match(r"    (all three rules hold|the rule holds) in (\d+) of (\d+) other draws", v)
            if m:
                lines.append([("all three parts of the rule hold at 98.33\\%" if m[1].startswith("all") else "the rule holds at 98.33\\%") + ", draws", "yes", rf"\multicolumn{{3}}{{l}}{{in {m[2]} of {m[3]}}}"])
    add(table("s:draws", "Other groups of 50 volunteers (added after the answers), SBP.", ["", "Registered volunteers", "Others: lowest", "middle", "highest"], lines, [74, 26, 24, 20, 20]))

if (HERE / "results" / "how_many_volunteers.txt").exists():
    add(r"""Would more volunteers make the answer to question 3 stable (exploratory)? Twenty random groups of 100, of 200 and of 300 of the 667 people of the two-visit group taught the place, and all others were judged. Before the run we had fixed that
200 volunteers may be called enough only if the 98.33\% interval lies on the right side of zero in at least 18 of the 20 groups with 200 and with 300 volunteers. It did in 8 and in 6. The gain was above zero in every group from 100 volunteers on, but it
did not grow beyond 0.3\mmHg{}. (With more teachers fewer people are left to be judged, so the intervals get wider.) The last rows belong to the 342 people of question 2, in daily life and before any own reading. This gain is stable by the same rule.
""")
    L, lines = LOG("how_many_volunteers"), ["At rest, two visits (question 3)"]
    life = next(i for i, v in enumerate(L) if v.startswith("DAILY LIFE"))
    judged = [{m[1]: m[2] for v in part if (m := re.match(r"\| (\d+) \| group 1 \| (\d+) \|", v))} for part in (L[:life], L[life:])]
    for i, v in enumerate(L):
        m = re.match(r"    (\d+) volunteers: gain over the simple guess ([+-][\d.]+) to ([+-][\d.]+), middle ([+-][\d.]+) mmHg; above 0 in (\d+) of (\d+) groups, interval below 0 in (\d+), ", v)
        if m:
            if i > life:
                lines.append("In daily life, before any own reading")
            lines.append([m[1], judged[i > life][m[1]], *[tex(m[k]) for k in (2, 4, 3)], f"{m[5]} of {m[6]}", f"{m[7]} of {m[6]}"])
    every = next(re.match(r"\| (\d+) \| all \| (\d+) \| [\d.]+ \| [\d.]+ \| -([\d.]+) \(-([\d.]+) to -([\d.]+)\)", v) for v in L if "| all |" in v)
    lines.append([f"{every[1]} (all)", every[2], rf"\multicolumn{{5}}{{l}}{{{tex('+' + every[3])} ({every[5]} to {every[4]})}}"])
    add(table("s:many", "How many volunteers without an own reading? Gain of the model over the simple guess in 20 random groups (mmHg), error of the person's average SBP (added after the answers).",
              ["Volunteers", "People judged", "Gain: lowest", "middle", "highest", "Gain above 0", "98.33\\% interval above 0"], lines, [24, 24, 22, 20, 20, 24, 28]))

# ------------------------------------------------------------------ S8 range
add(r"""\section{The 90\% range}
""")
lines = []
for log, place in PLACES:
    (_, s), (_, d) = rows(log, "SBP: share of readings inside"), rows(log, "DBP: share of readings inside")
    lines += [place] + [[tex(x[0]), x[1], *[tex(c) for c in (x[2], x[3], y[2], y[3])]] for x, y in zip(s, d)]
add(table("s:range", r"Share of the readings inside the 90\% range, and its half width (mmHg), before and after the factor $f$.", ["Own readings", "People", "SBP, before", "SBP, after", "DBP, before", "DBP, after"], lines, [56, "r", 25, 25, 25, 25]))

# ------------------------------------------------------------------ S9 display
add(r"""\section{Numbers shown, and low pressure}
Low: a reading below 90\mmHg{}. Fall: a low reading after a last own reading of 100\mmHg{} or more. Needless request: the lower end of the range is below 90\mmHg{}, but the reading is not low. These rules are not an alarm.
""")
lines = []
for log, place in PLACES:
    _, r = rows(log, "What the device shows (SBP)")
    lines += [place] + [[*[("--" if "nan" in c else tex(small(c))) for c in v]] for v in r if not (v[1] == "no rule")]
add(table("s:show", "What the device would show by the rules for the display (SBP).", ["Own readings", "Rule", "Moments with a number", "Numbers followed by a low reading", "Low readings while a number was shown", "Falls while a number was shown", "Needless requests", "Error at the numbers shown (mmHg)"],
          lines, [14, 28, 15, 22, 19, 18, 18, 24]))

# ------------------------------------------------------------------ S10 age
add(r"""\section{The age of the last own reading, day and night}
""")
lines = []
for log, place in PLACES:
    h, r = rows(log, "By the age of the last own reading")
    lines += [f"{place}; best simple rule: {h[5]}"] + cells(r)
h, r = rows(W, "Day and night, schedule (SBP)")
lines += ["Worn sensor, by the time of day; best simple rule: own average and time of day"] + [["schedule", tex(v[0]), *[tex(c) for c in v[1:]]] for v in r]
add(table("s:age", "SBP error (mmHg) by the age of the last own reading, and by the time of day.", ["Own readings", "Age or time of day", "People", "Model", "Last reading kept", "Best simple rule"], lines, [20, 42, "r", 16, 38, 38]))

# ------------------------------------------------------------------ S11 changes
add(r"""\section{When things change}
Worn sensor, people of question 2. ``One reading'', posture and exercise: one own reading, taken while sitting with the arm in the lap at the first visit, teaches. ``Schedule'': the own readings of the schedule. ``BP moved by'': average
distance from the last own reading. Negative differences mean that the model is better. While people stood, the pulse made the systolic estimate slightly worse.
""")
for bp in ("SBP", "DBP"):
    h, r = rows(CH, f"{bp}, mean error in mmHg")
    fixit = lambda s: {"walking": "right after slow cycling", "running": "right after fast cycling", "cool down 1": "after 3 minutes of rest", "cool down 2": "after 6 minutes of rest", "schedule, day (8 to 22 h)": "schedule, day (8 to 22 h)",
                       "night (0 to 6 h)": "schedule, night (0 to 6 h)", "early morning (6 to 8 h)": "schedule, early morning (6 to 8 h)"}.get(q := re.sub(r"^[A-D]\. ", "", s), f"one reading, {q} old" if re.fullmatch(r"(over \d+|\d+ to \d+) hours", q) else q)
    lines = [[fixit(v[0]), v[1].replace(", ", " / "), tex(v[2]), tex(v[3]), tex(v[4].split(" ")[0]), tex(v[5]), tex(v[6]), tex(v[8]), tex(v[9])] for v in r]
    add(table(f"s:change:{bp}", f"{bp} error (mmHg) in 16 situations.", ["Situation", "People / readings", "BP moved by", "Model", "Best simple rule", "Model minus best rule", "Last reading kept", "Without the pulse minus the model", "Inside the range"], lines, [36, 16, 12, 10, 12, 27, 11, 26, 10], size="scriptsize"))

# ------------------------------------------------------------------ S12 groups
add(r"""\section{Groups of people}
Shown without claims; groups with fewer than 20 people were not calculated.
""")
lines = []
for log, place in PLACES:
    h, r = rows(log, "Groups of people, schedule (SBP)")
    lines += [f"{place}, schedule; best simple rule: {h[4]}"] + cells([v for v in r if v[1] != "0"])
h, r = rows(Q3, "Groups of people, error of the person's average")
lines += ["Worn sensor without an own reading, question 3; best simple rule: the simple guess"] + [[tex(v[0]), v[1], tex(v[2]), "--", tex(f"{v[3]}") + rf"\newline{{\scriptsize model minus guess {tex(v[4])}}}"] for v in r]
add(table("s:groups", "SBP error (mmHg) in groups of people.", ["Group", "People", "Model", "Last reading kept", "Best simple rule"], lines, [56, "r", 16, 40, 44]))

# ------------------------------------------------------------------ S13 two visits
add(r"""\section{Two visits: with one or three own readings at rest}
""")
h, r = rows(Q3, "Mean error of single readings in mmHg")
say = {"no own reading": "none", "the first one, judged on the later ones of both visits": "the first one; the later ones of both visits judge", "the first three, judged on the later ones of both visits": "the first three; the later ones of both visits judge",
       "one reading a day old (average of the first three), judged at visit 2": "a reading that is a day old (average of the first three); visit 2 judges"}
add(table("s:visits", "Worn sensor, two visits a day apart, people at rest: mean error of single readings (mmHg).", ["Own readings", "", "People", "Model", "Last reading kept", "Own average and time of day", "Simple guess"], [[say[v[0]], *[tex(c) for c in v[1:]]] for v in r], [46, 9, "r", 13, 27, 27, 27]))

# ------------------------------------------------------------------ S14 all readings, arterial line
add(r"""\section{All readings together, and the arterial line}
This is not a validation by a standard: the reference is one cuff reading, and the people were not chosen for such a test.
""")
lines = []
for log, place in PLACES:
    _, r = rows(log, "Over all readings, not a validation")
    lines += [place] + cells(r)
add(table("s:all", "Estimate minus cuff reading over all judged readings (mmHg).", ["Own readings", "", "", "Mean, SD", "Within 5 / 10 / 15 mmHg", "SD of the people's averages"], lines, [18, 48, 10, 22, 40, 28]))
h, r = rows(B, "The arterial line as a second judge")
add(table("s:line", "Intensive care, 128 patients with an arterial line at three or more judged readings: error of the same stored estimates against the line (mmHg).", ["", "SBP", "DBP"], cells(r), [70, 40, 40]))

# ------------------------------------------------------------------ S15 checklist
add(r"""\section{TRIPOD+AI checklist}
Items of the TRIPOD+AI statement (Collins et al., BMJ 2024;385:e078378). Roman numbers: sections of the paper. S: sections of this supplement.
""")
ITEMS = [("Title and abstract", None), ("1", "Title", "The title names the method, the outcome and the setting. That the model is developed and evaluated stands in the abstract."), ("2", "Abstract", "Abstract, with the number of the registration and intervals."),
         ("Introduction", None), ("3a", "Healthcare context", "I."), ("3b", "Target population, purpose, users", "I and IV. People who wear a cuffless device between their cuff readings, and patients at a bedside monitor. The estimate does not replace a cuff reading and is no alarm."),
         ("3c", "Known health inequalities", "Not discussed in the paper. Results by sex, age, skin tone, known high BP and medicine: S12."), ("4", "Objectives", "I and II-A: development and evaluation."),
         ("Methods", None), ("5a", "Sources of data", "II-B, Table~I. Open data, or data under an agreement, with PPG and true cuff readings. How far they stand for other people: IV, limitations."),
         ("5b", "Dates", "MIMIC-III: admissions 2001 to 2012 (doi 10.1038/sdata.2016.35). VitalDB: August 2016 to June 2017 (doi 10.1038/s41597-022-01411-5). Aurora-BP: not given in the public files. People were followed for hours to a day."),
         ("6a", "Setting", "II-B. Intensive care units of one hospital in Boston, surgery in one hospital in Seoul, volunteers in the United States at a study site and in daily life."), ("6b", "Eligibility", "II-B and S1."),
         ("6c", "Treatments", "Not in the files that we used, except the answer on medicine for the heart or BP (worn sensor)."), ("7", "Data preparation", "II-B, II-C and S2; the same for everybody."),
         ("8a", "Outcome", "II-A and II-B: SBP (main) and DBP of the cuff at the moment of the reading."), ("8b", "Assessors", "Question 3: two trained observers with a stethoscope. All other cuff readings are automatic."),
         ("8c", "Blinding", "II-B: every estimate is stored before the reading is opened. The readings were taken by others before this study."), ("9a", "Choice of predictors", "II-C and II-D: the pulse, the clock, and five answers that a person can give."),
         ("9b", "Definition of predictors", "II-C, II-D and S2."), ("9c", "Assessors of predictors", "None needed; the answers are those of the volunteers."), ("10", "Sample size", "All people who count were used. Expected precision: registration, field 21."),
         ("11", "Missing data", "II-C, II-D and S1. Without a readable pulse the model uses the rest and the moment counts; a missing answer counts as average; nobody was left out for poor signals."),
         ("12a", "Use of the data", "II-A, II-B and Table~I."), ("12b", "Handling of predictors", "II-C to II-E and S2."), ("12c", "Model, tuning, internal validation", "II-C to II-E, III-A, S2 and S3; cross-validation by person on the development people."),
         ("12d", "Differences between places", "Every place has its own 14 numbers, learned from 50 volunteers; results for each place. One hospital for each hospital group."), ("12e", "Measures of performance", "II-G: absolute error with one value per person, people harmed, share inside the range; S14: mean and SD of the difference."),
         ("12f", "Model updating", "II-E: volunteers teach a new place. No other update."), ("12g", "How estimates were calculated", "II-E, S2 and the code."), ("13", "Class imbalance", "Not relevant: the outcome is a number."), ("14", "Fairness", "No special method. Results in groups: S12."),
         ("15", "Output", "II-E: SBP and DBP with a 90\\% range, and a rule that decides whether the number is shown."), ("16", "Training against evaluation", "Table~I and II-B. The development people of the worn sensor were on average 44 years old (SD 9), half of them women, BMI 30 (7), 47\\% with known high BP and 39\\% with medicine. The 1,293 surgery patients whose data trained the network or decided when to stop were on average 59 years old (SD 15), 42\\% women, BMI 22.9 (3.4), 36\\% with known high BP. For the judged people see Table~II."),
         ("17", "Ethics", "Section on data, code and ethics."), ("Open science", None), ("18a, b", "Funding, conflicts of interest", "Acknowledgment."), ("18c, d", "Protocol, registration", "Open Science Framework, osf.io/8yprc, 31 December 2026, update of 1 January 2027."),
         ("18e, f", "Data, code", "Section on data, code and ethics."), ("19", "Patients and public", "Not involved in design, conduct or report."),
         ("Results", None), ("20a", "Flow of people", "S1, Table~I."), ("20b", "Characteristics", "Table~II. Age and sex of the intensive care patients stand only in the restricted clinical tables of MIMIC-III, which we did not use."), ("20c", "Comparison with the development data", "See item 16."), ("21", "People in each analysis", "Table~I and every table of results."),
         ("22", "Full model", "II-E, S2 and the code. Networks that learned from Aurora-BP cannot be passed on because of its agreement."), ("23a", "Performance with intervals", "Tables~III and IV, Figs.~2 and 3, S4 to S14."), ("23b", "Differences between places", "III-B to III-E."),
         ("24", "Results of updating", "III-E, parts of the model; S5 and S7."), ("Discussion", None), ("25", "Interpretation", "IV."), ("26", "Limitations", "IV."), ("27a", "Poor or missing input", "II-C and II-E: no readable pulse, no answers, no own reading."),
         ("27b", "What users have to do", "Answer five questions once and take a correct cuff reading when the device asks for one. No other skill is needed."), ("27c", "Next steps", "IV, end of the limitations.")]
add(table("s:tripod", "TRIPOD+AI checklist.", ["Item", "Topic", "Where, or why not"], [v[0] if v[1] is None else list(v) for v in ITEMS], [13, 48, 110]))

HEAD = r"""\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath}
\usepackage[margin=16mm,top=18mm,bottom=18mm]{geometry}
\usepackage{array,booktabs,longtable}
\usepackage[labelfont=bf,font=small,justification=raggedright,singlelinecheck=false]{caption}
\setlength{\LTleft}{0pt}\setlength{\LTright}{0pt plus 1fill}
\usepackage[hidelinks]{hyperref}
\newcommand{\mmHg}{\,mmHg}
\newcolumntype{P}[1]{>{\raggedright\arraybackslash}p{#1}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thesection}{S\arabic{section}}
\setlength{\tabcolsep}{3.2pt}
\setlength{\LTpre}{6pt}\setlength{\LTpost}{6pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\begin{document}
\begin{center}{\large\textbf{Supplement}}\\[3pt] Adaptive Machine Learning for Non-Stationary Wearable Blood Pressure Monitoring:\\ One Model With or Without a Cuff\end{center}

All tables were made by a script from the saved logs of the runs. Errors are mean absolute errors against the cuff with one value per person, in mmHg. Intervals come from 10,000 bootstrap samples of people. Only the three questions of the paper
were tested; everything here is supporting. Results that were planned after the answers were known are marked ``added after the answers''. SBP and DBP: systolic and diastolic blood pressure.

"""
if __name__ == "__main__":
    OUT.write_text(HEAD + "\n".join(S) + "\n\\end{document}\n", encoding="utf-8")
    print(OUT, len(S))
