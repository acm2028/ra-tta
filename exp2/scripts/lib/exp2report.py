"""Experiment 2: the tables that stand beside the answers of the main questions, the same for every group of people. One row per judged moment comes from moments(); report() prints totals only.
All of it is supporting information without a rule of its own (plan, sections 2, 7, 10 and 11)."""
import numpy as np
import pandas as pd

import exp2final as Z
import exp2method as M

CASES = {"schedule": None, "1 at the start": 1, "2 at the start": 2, "3 at the start": 3, "5 at the start": 5, "no own reading": 0}
METHOD, GUESS, KEPT = "the method", "simple guess", M.RULES[0]
WAYS = [METHOD, *M.RULES, GUESS]
AGES = [(0, 60, "under 1 h"), (60, 120, "1 to 2 h"), (120, 240, "2 to 4 h"), (240, 480, "4 to 8 h"), (480, 1e9, "over 8 h")]


def moments(F, P, values, place, cases=CASES):
    """F: the frozen method. One row per person, case, pressure (0 = SBP, 1 = DBP) and judged moment."""
    out = []
    for i, (d, v) in enumerate(zip(P, values)):
        t, guess = d["t"] - d["t"][0], F.guess(d)
        for c, k in enumerate(cases.values()):
            teach, judge = M.schedule(place, t, d.get("clock"), d.get("home"), k)
            if not judge.any():
                continue
            est, half, n, show = F.run(d, v, teach)
            age = Z.age_of(t, teach, n)
            simple = F.simple(d, teach) if k != 0 else np.full((4, len(t), 2), np.nan)
            q = np.flatnonzero(judge)
            for j in (0, 1):
                raw = half[:, j] / np.where(n >= 0, F.factor[j](n, age), 1)
                out.append(np.c_[np.full((len(q), 3), (i, c, j)), q, n[q], age[q], d["clock"][q] if "clock" in d else np.full(len(q), np.nan), show[q], np.isfinite(v[q, j]), half[q, j], raw[q], d["y"][q, j], est[q, j], simple[:, q, j].T, guess[q, j]])
    return pd.DataFrame(np.concatenate(out), columns=["person", "case", "bp", "moment", "n", "age", "clock", "shown", "pulse", "half", "raw", "truth", *WAYS])


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(str(x) for x in v) + " |")


few = lambda n: "fewer than 10" if 0 < n < 10 else str(n)


def report(A, names, best, seed=20261230, groups=None):
    """A: moments(). names: the cases in the order of moments(). best: the best simple rule. groups: name -> people (True or False for each)."""
    rng, case = np.random.default_rng(seed), {n: i for i, n in enumerate(names)}
    WAYS = [w for w in globals()["WAYS"] if w != M.RULES[3] or np.isfinite(A.clock).any()]                          # without a clock (hospital) the fourth simple rule is the same as the third
    E = A[["person", "case", "bp", "age", "clock", "n"]].copy()
    for w in WAYS:
        E[w] = (A[w] - A.truth).abs()
    per = lambda q, w: q.groupby("person")[w].mean()
    people = np.sort(A[(A.case == 0) & (A.bp == 0)].person.unique())
    boot = M.redraws(rng, len(people))

    def cells(q, ways, ref=METHOD, who=people, b=None):
        """Mean error of every way, and the difference from `ref` with its interval."""
        b, r = boot if b is None else b, per(q, ref).reindex(who).values
        out = []
        for w in ways:
            v = per(q, w).reindex(who).values
            out.append("-" if np.isnan(v).all() else f"{np.nanmean(v):.2f}" + ("" if w == ref else f" ({M.say(v - r, b)})"))
        return out

    print(f"\n{len(people)} people judged on the schedule, {len(A[(A.case == 0) & (A.bp == 0)])} readings")
    for j, bp in ((0, "SBP"), (1, "DBP")):
        print(f"\n{bp}: mean error in mmHg, one value per person; in brackets: minus the method (95% interval)")
        table(["own readings", *WAYS], [[c, *cells(E[(E.case == i) & (E.bp == j)], WAYS)] for c, i in case.items() if ((E.case == i) & (E.bp == j)).any()])
    if "no own reading" in case:
        q = A[A.case == case["no own reading"]]
        print("\nWithout an own reading: error of the person's average in mmHg")
        for j, bp in ((0, "SBP"), (1, "DBP")):
            m, g = (((q[q.bp == j][w] - q[q.bp == j].truth).groupby(q[q.bp == j].person).mean()).abs().reindex(people).values for w in (METHOD, GUESS))
            print(f"  {bp}: method {np.nanmean(m):.2f}, simple guess {np.nanmean(g):.2f}: {M.say(m - g, boot)}")

    # the 90% range and what the device would show
    inside, S = (A[METHOD] - A.truth).abs(), A[A.bp == 0]
    one = lambda s, q: s.groupby(q.person).mean()
    parts = {**{c: A.case == i for c, i in case.items()}, **{f"last own reading {n}": (A.age > a) & (A.age <= b) for a, b, n in AGES}, "moments without a pulse (schedule)": (A.case == 0) & (A.pulse == 0)}
    for j, bp in ((0, "SBP"), (1, "DBP")):
        lines = []
        for g, f in parts.items():
            q = f & (A.bp == j)
            if A.person[q].nunique() >= 20:
                lines.append([g, A.person[q].nunique(), f"{one((inside[q] <= A.raw[q]).astype(float), A[q]).mean():.1%}, {one(A.raw[q], A[q]).mean():.0f}", f"{one((inside[q] <= A.half[q]).astype(float), A[q]).mean():.1%}, {one(A.half[q], A[q]).mean():.0f}"])
        print(f"\n{bp}: share of readings inside the 90% range, and half width in mmHg")
        table(["group", "people", "before the repair", "after"], lines)
    print("\nWhat the device shows (SBP), and low pressure (below 90)")
    lines = []
    some = lambda show, f, q: f"{show[f].mean():.0%} of {f.sum()}" if q.person[f].nunique() >= 10 else "fewer than 10 people"
    for c in ("schedule", "1 at the start", "3 at the start"):
        if c in case:
            q = S[S.case == case[c]]
            low, fall, wide, limit = q.truth < 90, (q.truth < 90) & (q[KEPT] >= 100), q[METHOD] - q.half >= Z.LOWEST, q.half <= Z.WIDEST
            for name, show in (("no rule", wide | True), ("lower end 90 or higher", wide), (f"and at most {Z.WIDEST:.0f} to each side", wide & limit)):
                lines.append([c, name, f"{one(show.astype(float), q).mean():.0%}", f"{(q.truth[show] < 90).mean():.1%} of {show.sum()}", some(show, low, q), some(show, fall, q),
                              "-" if name == "no rule" else f"{1 - low[~wide].mean():.0%} of {(~wide).sum()}", f"{(q[METHOD] - q.truth).abs()[show].mean():.1f}, last kept {(q[KEPT] - q.truth).abs()[show].mean():.1f}"])
    table(["schedule", "rule", "moments with a number", "numbers followed by a reading below 90", "low readings while a number was shown", "real falls while a number was shown", "needless requests because of low pressure", "error at the numbers shown"], lines)

    # harm at every limit, on the schedule
    q = E[(E.case == 0) & (E.bp == 0)].sort_values(["person", "age"], kind="stable")
    q = q[q.person.isin(people)]
    print("\nPeople who get worse than with the last reading kept, by more than a limit (SBP, schedule): share, and what chance alone gives")
    lines = []
    for w in [v for v in WAYS if v not in (KEPT, GUESS)]:
        row = [w]
        for lim in (1, 2, 3, 5, 10):
            raw, chance = M.harm((q[w] - q[KEPT]).values[:, None], q.person.values.astype(int), np.random.default_rng(seed), limit=float(lim))
            row.append(f"{raw:.1%}, {chance:.1%}")
        lines.append(row)
    table(["", *[f"{v} mmHg" for v in (1, 2, 3, 5, 10)]], lines)

    # age of the reading, day and night
    print("\nBy the age of the last own reading (SBP): mean error, one value per person")
    lines = []
    for c in ("schedule", "1 at the start"):
        if c in case:
            for a, b, n in AGES:
                q = E[(E.case == case[c]) & (E.bp == 0) & (E.age > a) & (E.age <= b)]
                who = np.sort(q.person.unique())
                if len(who) >= 20:
                    lines.append([c, n, len(who), *cells(q, [METHOD, KEPT, best], who=who, b=M.redraws(np.random.default_rng(seed), len(who)))])
    table(["own readings", "age", "people", METHOD, KEPT, best], lines)
    if np.isfinite(A.clock).any():
        lines = []
        for n, f in (("day, 8 to 22 h", (E.clock >= 8) & (E.clock < 22)), ("night, 0 to 6 h", E.clock < 6), ("early morning, 6 to 8 h", (E.clock >= 6) & (E.clock < 8))):
            q = E[f & (E.case == 0) & (E.bp == 0)]
            who = np.sort(q.person.unique())
            if len(who) >= 20:
                lines.append([n, len(who), *cells(q, [METHOD, KEPT, best], who=who, b=M.redraws(np.random.default_rng(seed), len(who)))])
        print("\nDay and night, schedule (SBP)")
        table(["", "people", METHOD, KEPT, best], lines)

    # what a reader from device testing asks for
    lines = []
    for c in ("schedule", "1 at the start"):
        if c in case:
            for w in (METHOD, KEPT, best):
                for j, bp in ((0, "SBP"), (1, "DBP")):
                    q = A[(A.case == case[c]) & (A.bp == j)]
                    d = q[w] - q.truth
                    lines.append([c, w, bp, f"{d.mean():+.1f}, {d.std():.1f}", " / ".join(f"{(d.abs() <= v).mean():.0%}" for v in (5, 10, 15)), f"{d.groupby(q.person).mean().std():.1f}"])
    print("\nOver all readings, not a validation: mean and spread (SD) of the difference, share within 5 / 10 / 15 mmHg, and spread of the person's average difference")
    table(["own readings", "", "", "mean, SD", "within", "SD of the averages"], lines)
    if groups:
        lines = []
        q = E[(E.case == 0) & (E.bp == 0)]
        for g, f in groups.items():
            who = people[f[people.astype(int)]]
            if len(who) >= 20:
                lines.append([g, len(who), *cells(q[q.person.isin(who)], [METHOD, KEPT, best], who=who, b=M.redraws(np.random.default_rng(seed), len(who)))])
            else:
                lines.append([g, few(len(who)), "too few people", "", ""])
        print("\nGroups of people, schedule (SBP): shown, without claims")
        table(["group", "people", METHOD, KEPT, best], lines)


def groups_of(answers, more=None):
    """Groups by sex, age, known high pressure, medicine and skin tone, from the answers (people, 5) and the three descriptions."""
    age, woman, _, high, med = answers.T
    out = {"women": woman == 1, "men": woman == 0, "age under 45": age < 45, "45 to 64": (age >= 45) & (age < 65), "65 and older": age >= 65, "known high blood pressure": high == 1, "none known": high == 0,
           "takes heart or pressure medicine": med == 1, "takes none": med == 0}
    if more is not None:
        out |= {"skin tone 1 to 3 (light)": more <= 3, "skin tone 4 to 7 (dark)": more >= 4}
    return out
