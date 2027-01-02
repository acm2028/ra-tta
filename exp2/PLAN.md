# Experiment 2: the plan (version 3)

1 January 2027 · Chandra Manikanta

> Copy of the working document (claude.ai, "Experiment 2: the plan (version 3)", revision 140), kept here so that the history of the plan stands in git.
> Changes since the approval: [CHANGES.md](CHANGES.md). Diary: [log.md](log.md).

**One model follows blood pressure on a worn sensor for people with no, one or many cuff readings of their own, and says when it should not show a number.**

**State on 1 January 2027: all three main questions are answered with yes.** Each locked group was opened once, after the public registration and the second yes. With own cuff readings the model follows systolic pressure better than the best simple rule, in hospital and on the worn sensor. Fewer people get worse than chance alone would give. Without an own reading the pulse helps too, but by 0.17 mmHg only. This is of no practical use, and it does not hold with every group of volunteers. The supporting test in surgery is done as well, so no locked group is left. In intensive care the model is also more accurate than every other learning method we tested and than the usual offset calibration (exploratory). More results are in the tab Evidence so far.

| Main question, tested once | People judged | Model | Best simple rule | Last cuff reading kept | Worse by more than 2 mmHg (by chance) | Answer |
| --- | --- | --- | --- | --- | --- | --- |
| 1. In hospital, with cuff readings | 2,632 | **10.20** | 11.19 | 11.62 | 1.7% (5.6%) | **yes** |
| 2. Worn in daily life, with cuff readings | 342 | **10.31** | 11.13 | 13.43 | 4.4% (10.8%) | **yes** |
| 3. Worn, without any own cuff reading | 617 | **11.35** | 11.52 | – | – | **yes,** but too small to matter |

Errors are systolic, in mmHg, one value per person. In question 3 it is the error of the person’s average. Every answer holds at the strictest level of the correction for three tests (98.333%).

The rules were registered on 31 December 2026 (osf.io/8yprc, under embargo), with one update on 1 January 2027 before any error of question 2 was calculated (tab What changed). The registered text: [Experiment 2: text for the public registration](https://claude.ai/artifact/GuZgwYMxrzCKMvHX4KJyFS).

| Who | What | Answer |
| --- | --- | --- |
| **You** | The random split of the 548 people of Aurora-BP into 200 for development and 348 locked, and the start of the work on the 200 | **Yes,** 30 December 2026 |
| **Your guide** | The agreement for Aurora-BP covers this second experiment | **Yes,** 30 December 2026 |
| **Your guide** | Can the department pay a publication fee? | No, 31 December 2026. So we register, test and then submit to a journal without a fee (section 14) |
| **You and your guide** | The second yes: opening the locked people | Yes: your guide on 31 December 2026, you on 1 January 2027 |

**The first two answers did not cover the locked people:** the 348 of the 24-hour group, the 672 of the two visits, Boston and Seoul. They were opened on 1 January 2027, after the registration and the second yes.

## 1. Goal and title

**Adaptive Machine Learning for Non-Stationary Wearable Blood Pressure Monitoring: One Model With or Without a Cuff**

A person can start without a cuff, add one reading from a pharmacy next week, and stay in the same model. The model learns only from true cuff readings. Between two readings it only predicts, because learning without a true reading harmed people in experiment 1.

- **“Wearable” stays in the title** only if main question 2 is answered with yes and the pulse signal helps on the worn sensor (section 8). Both hold since 1 January 2027, so it stays.
- **Words that are not used:** calibration-free, continuous, safe, alarm, private, federated.
- **Your thesis title:** if the university has registered the words “IoT Healthcare Systems”, ask your guide whether the thesis needs a short chapter on it. The paper does not.

## 2. Three main questions

Three questions decide the experiment. All errors are systolic, in mmHg, one average value per person.

| Main question | Tested once on | “Yes” means |
| --- | --- | --- |
| **1. In hospital, with cuff readings.** Does the model follow blood pressure better than the best simple rule? | about 2,000 new patients in Boston, not counting the 50 who teach | the three rules below |
| **2. Worn in daily life, with cuff readings.** Does the same hold on a worn sensor? | 348 people of Aurora-BP, 24 hours | the three rules below |
| **3. Worn, without any own cuff reading.** Does the pulse signal tell more than a few questions and the clock? | about 616 people of Aurora-BP, never opened | error of the person’s average lower than the simple guess, interval below zero |

**Yes to question 1 or 2** needs all three:

1. a lower error than the **best simple rule**, with an interval below zero;
2. an error at least 0.5 mmHg lower than keeping the last reading, again with an interval below zero;
3. people who get more than 2 mmHg worse than with the last reading kept: at most 5 points more than chance alone would give.

The best simple rule is what a person could do without us: keep the last reading, average the last three, average all own readings, or add the time of day to that average. The one with the lowest error on development people is named before the test, once for hospital and once for daily life.

**Why this rival is fair and hard.** On the people of Aurora-BP, none of four signal models was clearly better than calibration readings plus time of day ([Mukkamala et al. 2023](https://doi.org/10.1161/HYPERTENSIONAHA.122.20410)). A “yes” would be news. A clear “no” is a result too, and section 14 says how it is published.

**Supporting questions**, without a success rule of their own: What does each further reading buy? Does it hold when things change? Does the model know when it is unsure? Is anything personal learned?

## 3. What “without a cuff” means

**It always means: without a cuff reading of this person.** The model has still learned from cuffs, but from the cuffs of other people.

| Case | Cuff readings of other people | Cuff readings of this person | Where it is tested |
| --- | --- | --- | --- |
| No reference anywhere | none | none | not our case: without any true pressure a model cannot learn what a pulse means |
| **No own reading** | yes: development people and 50 volunteers | none | main question 3 |
| One or a few | yes | the first 1, 2, 3 or 5 | supporting |
| Regular | yes | about one an hour in hospital, one every four hours while awake in daily life | main questions 1 and 2 |

**In main question 3 the people do have cuff readings, but the model never gets them.** Each estimate is stored first. Only then is the cuff reading opened, and only to judge. The paper will write “without an own cuff reading” everywhere, never “without calibration”.

## 4. The method

A frozen network gives a rough value from the pulse. A small personal model joins this value, the time and any cuff readings into one estimate with a range.

```mermaid
flowchart LR
  A["Worn sensor<br/>PPG, pulse rate, time of day"] --> N["Frozen network<br/>signal check, then a rough value every 10 seconds"]
  Q["A few questions<br/>age, sex, body size, high pressure, medicine"] --> S["Start level<br/>best guess before any own reading"]
  V["50 volunteers with a cuff<br/>teach each new place or device once"] --> P
  C["Own cuff reading, at any time"] --> P
  N --> P["Personal model: 120 small experts<br/>108 follow how pressure moves, 12 keep the last reading"]
  S --> P
  P --> R["90% range<br/>grows with the age of the last own reading"]
  R --> D1["No own reading yet:<br/>range, and the request for a first reading"]
  R --> D2["Range is fine:<br/>number, range, age of the last reading"]
  R --> D3["Range too low or too wide:<br/>range, no number, please measure now"]
```

A number without an own reading appears only if main question 3 is answered with yes.

| Part | What it does | Where its settings come from |
| --- | --- | --- |
| Signal check | Leaves out 10-second pieces whose pulses do not look alike | experiment 1 |
| Frozen network | Gives one rough value for each good piece, from PPG alone | experiment 1: trained on surgery patients in Seoul, three training runs averaged. For the forearm the whole network is trained on with the cuff readings of the development people, with the pulse rate as one more feature (section 8) |
| Start level | The best guess before any own reading: the average of the place, moved by the answers and the time of day. A question that is not answered is left out | a small formula. Question 2: learned on the development people. Question 3: from the 50 volunteers of that group (change 12) |
| Numbers of the place | How much people differ, how fast pressure moves, how noisy the cuff is, how far the network can be believed | 14 numbers from 50 volunteers |
| 108 moving experts | Each assumes another kind of person: six levels of restlessness, three speeds, three levels of trust in the signal, two levels of cuff noise | the 14 numbers, moved up or down in fixed steps |
| 12 keep experts | Hold the last reading, with doubt that grows with time | the 14 numbers. Together they start with at least 10% of the weight |
| Personal weights | After each own reading, the experts that predicted it well gain weight | only this person’s cuff readings |
| Range and display | Decide what is shown, section 7 | volunteers who were left out while the others taught |

**Only the past is used.** An estimate knows the signals and readings up to its own moment and nothing later.

**What is new, and what is not.** New, as far as our searches show, is one model for people with no, one and many own readings, whose settings are taught by volunteers and then weighted by the person’s own readings: how fast a reading ages, how far the signal is trusted, how wide the range must be. The building blocks are known: Gaussian processes, mixtures of experts, and ranges learned from left-out people.

**What the 120 experts are for.** They do not lower the average error: one expert alone, with one trust for everybody, is just as accurate. But with them fewer people get worse than with the last reading kept. Systolic: 5.0% instead of 6.3% in daily life, and 4.9% instead of 6.9% in intensive care. Systolic or diastolic: 8 to 9% instead of 15% in intensive care. That is why they stay, and the paper will say it in this way.

## 5. People and data

Worn sensors carry two of the three main questions. Signals from hospital monitors are never called wearable data.

| Group | People | What is new here | Reference | Role |
| --- | --- | --- | --- | --- |
| [Aurora-BP](https://doi.org/10.5281/zenodo.19099166), 24 hours, worn on the forearm | 548 | all 548 opened in experiment 1, and 524 of them scored, for another question | automatic arm cuff, every 30 minutes by day, every 60 at night | 200 for development, 50 of them teach the device; **348 locked: question 2** |
| Aurora-BP, two visits, same device | 672 | never opened | two trained observers, people at rest | 50 teach, **about 616 locked: question 3** |
| [Boston, intensive care](https://doi.org/10.13026/c2294b) | about 2,490 | new patients of a hospital known from development | real cuff | 50 teach and are never judged. The others are locked, and about 2,000 of them can be judged: **question 1** |
| [Seoul, surgery](https://doi.org/10.1038/s41597-022-01411-5) | 2,351 | new patients of the hospital where the network was trained | real cuff, about every 2.5 minutes | 50 teach. Supporting: pressure that moves fast |

**What each number counts.** People, not operations or recordings, each with at least one hour of signals and a cuff in the hospital groups. Seoul is an exact count of people without an arterial line. Boston is an estimate from the file headers of 2,000 people drawn at random, so the true number may be 170 higher or lower. The 50 who teach are drawn at random and taken out first. Of the others, about 2,000 should have enough cuff readings to be judged: a script counted the readings of 60 people without showing a pressure, and 55 had at least five in 24 hours. About 270 of the Boston people also have an arterial line, which serves only as a second judge (section 6). Nobody from experiment 1 is in the hospital groups.

**The 348 people are not unseen, and the paper says so in its summary.** Experiment 1 opened the recordings of all 548 people and ran another method on them once. 524 could be scored; the other 24 had too few clean pulse signals for that method. For experiment 2 all 548 count as already used, and all 548 go into the random draw. We know totals of the group, for example that a new cuff reading kept until the next one errs by 12.3 mmHg. No setting of experiment 2 was chosen on them. The unseen check of question 2 comes from the 616 others: the model gets the first resting readings of visit 1 and is judged at visit 2, 24 to 30 hours later. Six people of that group are in the public sample of the dataset. Their files were used to try the reading code, so they are taken out before the draw.

**What Aurora-BP can show, and what it cannot.** There is no continuous signal. The public files hold only a short piece of pulse for each cuff reading: 15 seconds in daily life, 30 seconds in the visits of the 24-hour group, and about 19 seconds in the two-visit group (measured in the public sample of 12 people). In daily life one person has about 31 such moments, each during a short measurement procedure. So the paper can say how well pressure is estimated at these moments with a worn sensor. It cannot say anything about the time in between, about walking around, or about continuous monitoring. The title stays, and the summary of the paper names this limit.

**If their owners agree,** three more worn sets join: [CAS-BP](https://github.com/zdzdliu/CAS-BP) (1,272 people, smartwatch, four days in three weeks), the [Shanghai rings](https://doi.org/10.3390/s26247848) (86 people, many weeks) and [HEART-Watch](https://doi.org/10.1371/journal.pdig.0001647) (40 people, a watch from a shop). The plan does not depend on them. Every worn set was checked with ten questions in [version 2](https://claude.ai/artifact/RyBm5cQJdw1R6PviAAEQ8o), tab Wearable data check.

**A small ring dataset (CRHE, 29 people) was taken out on 30 December.** Its public files hold what look like the real names of the patients. It was a small extra without a rule of its own, and it is not used.

**Rules for the split**

1. A random draw by person comes before the work on a group. The list of coded numbers goes into the public registration with a fingerprint (hash).
2. Volunteers who teach a place or a device are never judged.
3. Settings, limits and comparison methods come from development people only: the 200 of Aurora-BP and the 775 intensive care patients who are already used.
4. Sets are not joined, because the agreements forbid it. Only settings move from one set to the next.
5. Each locked group runs once. Every result is reported.

## 6. Which cuff reading teaches and which one judges

**No reading judges an estimate that it helped to make.** For every judged reading the order is fixed: the estimate is stored, then the reading is opened and compared, and only then may it teach the model, if the schedule allows it.

| Case | Readings the model gets | Readings that judge |
| --- | --- | --- |
| No own reading (question 3) | none, at no time | all resting readings of both visits, as one average per person |
| 1, 2, 3 or 5 own readings | the first 1, 2, 3 or 5 | the sixth and all later ones; the model never gets them |
| One reading a day old | the average of the first resting set of visit 1 | the resting readings of visit 2 |
| Regular (questions 1 and 2) | one at the start, then about one an hour in hospital, or one every four hours while awake in daily life. The exact rule is in the next table | every reading from the second on. Those between two teaching readings are never given to the model |
| Volunteers | all of theirs | none |

Readings are left out on purpose to imitate rarer cuffs. Their real times stay, so the gaps are as irregular as in real life. People with poor signals stay in the test, and for them the model works without signals.

**The exact schedule.** This table goes into the registration word for word.

| Group | Readings that teach | Readings that judge | Pulse used for the estimate |
| --- | --- | --- | --- |
| Boston | the first valid one, then always the next one that comes at least 60 minutes after the last teaching reading | every valid one from the second on, at most 40 readings in the first 16 hours | 30 seconds that end 90 seconds before the value appears on the monitor |
| Aurora-BP, 24 hours | “sitting, arm in the lap” of the first visit, then always the next one at least 4 hours after the last teaching reading, between 8:00 and 22:00 | every valid one of daily life. The visits are judged only in section 10 | the 15 seconds recorded with this reading |
| Aurora-BP, two visits | none for question 3. For “one reading a day old”: the average of the first three readings of visit 1 | all resting readings of both visits. For “a day old”: only those of visit 2 | the 15 to 27 seconds recorded with this reading |
| Seoul | the first valid one, then always the next one at least 15 minutes after the last teaching reading | every valid one from the second on | as in Boston |

A reading is valid if the upper value lies between 60 and 220 mmHg, the lower one between 30 and 130, and they differ by at least 10.

- **Given to the model:** only the teaching readings of this table.
- **Withheld:** all the others. They only judge.
- **When does a withheld reading become available for learning?** Never, also not after it has judged.
- **A teaching reading judges first.** The estimate is stored and compared with it. Only then does it teach.
- **With 1, 2, 3 or 5 own readings** the count starts with the same first reading. In Aurora-BP the next ones are the first readings of daily life.
- **One piece of code makes this schedule** for the model and for every rival. Its list of teaching and judging readings is saved with a fingerprint before any error is calculated, and a test compares it with this table.

**The arterial line is a second judge and never a teacher.** In about 270 Boston patients the same stored estimates are also compared with the arterial line at the same moment. This result stands apart, because a cuff itself differs from the line: in our data by about 12 mmHg (standard deviation within one person).

**No look ahead.** A test cuts off everything after a moment and must get exactly the same estimate. It has passed on artificial people and runs again before the locked test. One point stays open on Aurora-BP: the pulse was recorded during the same measurement, on the arm without the cuff, but the documents do not say whether these seconds lie before or after the cuff value. So there the paper writes “at the time of the reading”, not “before the reading”.

## 7. When the device shows no number

**The 90% range is always shown. The number is added only when the range allows it.**

| Moment | The device shows |
| --- | --- |
| No own cuff reading yet | the range, and the request for a first reading. A number only if question 3 is answered with yes and the gain is at least 0.5 mmHg |
| Own reading, lower end of the range at 90 mmHg or higher, at most 25 mmHg to each side | the number, its range, and the age of the last reading |
| Lower end below 90 mmHg | the range and “low pressure is possible, please measure”. In other words: the model sees more than a 5% chance of a pressure below 90 |
| More than 25 mmHg to each side | the range and “too uncertain, please measure” |

The last two rows answer the question with which experiment 2 began: when should the device ask for a new cuff reading?

**The range is repaired.** It was too narrow. Now its width is multiplied by a factor that depends on the number of own readings and on the age of the last one. Volunteers teach this factor: each of them is predicted by a model that the others taught. The factor never makes the range narrower. The repair was chosen on 376 used patients and checked once on 399 others. The limits, 85 to 95% in every group, were fixed before.

| 399 used intensive care patients, PPG alone | Readings inside, before | Readings inside, after | Width to each side, after |
| --- | --- | --- | --- |
| No own reading | 91.3% | 93.4% | 37 mmHg |
| 1 reading at the start, none later | 87.1% | 92.9% | 35 mmHg |
| 3 readings at the start, none later | 88.8% | 92.4% | 30 mmHg |
| 5 readings at the start, none later | 89.1% | 92.5% | 28 mmHg |
| One reading every four hours | 87.6% | 92.5% | 30 mmHg |
| One reading an hour | 88.8% | 92.3% | 26 mmHg |
| Last reading more than four hours old | 89.3% | 93.0% | 33 mmHg |

**The rule for low pressure removes most wrong numbers, and it costs a lot.** With one reading an hour, 2.7% of the numbers shown were followed by a cuff reading below 90 mmHg, against 10.5% without the rule. Our limit was 5%. The price: no number in 54% of the moments, because pressure is often low in intensive care. For patients whose usual pressure is 120 to 130 mmHg it was 18%, and above 130 it was 5 to 6%. With both rules together, counted with a width limit of 30 mmHg, the number is missing in 63% of the moments, and in 96% after one single reading at the start. In intensive care one reading is not enough for a number.

**It is not an alarm, and no clinical safety is claimed.** The 2.7% describe only the numbers that are shown. The same 399 patients, looked at from the other side:

- Of all cuff readings below 90 mmHg, 12% came while a number was shown. With the rule on the width as well it was 10%.
- At a real fall, from 100 or more to below 90, it was 40%, and with both rules 33%. The device then showed 124 mmHg on average, while the cuff said 82.
- Only 17% of the requests because of low pressure were followed by a reading below 90. About five of six were needless.

In patients whose usual pressure is below 100 mmHg the rule hid 95% of the moments, and of the few numbers left 29% were followed by a reading below 90. For such people the device is not suitable, and the paper will say so. After one single reading at the start the share of shown numbers followed by low pressure was 5.3%, just above the limit.

**In every test four numbers are reported together:** shown numbers followed by low pressure, low readings missed, real falls missed, and needless requests.

**The width tells how good a number is.** Where the range reached at most 30 mmHg to each side, the mean error was 10.8 mmHg, elsewhere 14.6.

**The two limits.** The limit of 90 mmHg stays, because it is the usual border of low pressure. The limit on the width is 25 mmHg to each side. The rule was: the smallest of 25, 30 and 35 that still leaves a number in at least half of the moments of the 200 development people. With 25 it is 84%. Neither limit can change the answers to the three main questions: there every estimate counts, also a hidden one.

**On the worn sensor the range holds as well** (194 development people, 30 December 2026). After the repair it holds 91.1 to 92.5% of the readings in all nine groups. With one reading every four hours a number is shown in 72% of the moments, after one single reading in 53%. The four numbers: 0.4% of the numbers shown were followed by a reading below 90 mmHg, 13% of the low readings came while a number was shown, so did 17% of the real falls, and 89% of the requests because of low pressure were needless.

## 8. The signal has to prove itself on the forearm

**The network learned from finger clips in surgery. For a green light on the forearm nothing may be assumed.**

Experiment 1 already ran it on Aurora-BP. The pulse signal was good in about 90% of the recordings, and 524 of the 548 people could be scored. The error was 16.8 mmHg, against 19.0 for one fixed value taken from the training patients. So the network runs on this sensor, but nobody has shown that it follows the changes inside a person.

This is therefore the first test after the approval, on the 200 development people:

1. **Does it follow?** Inside each person, the network’s value has to rise and fall with the cuff: average correlation above zero, interval above zero.
2. **Does it help?** The model with the signal has to beat the same model without it, interval below zero.
3. **Which version?** Three compete: the network as it is, the network with a new last layer, and heart rate alone. The choice is made by five-fold checks, by person.

The new last layer is learned with a closed formula from the cuff readings of the development people. In hospital it lowered the error by 0.28 and 0.26 mmHg in two groups, just below our limit of 0.3, so it was not adopted there. On a new sensor it is the natural repair, and everything below it stays frozen.

**If no version helps,** the paper says that time and cuff readings do the work, and “Wearable” leaves the title.

### Result on the 200 people, 30 December 2026

**The signal has proved itself: it follows, and it helps a little.** The rules stood in the diary before the run. 194 people had enough readings to be judged.

| Question | Answer |
| --- | --- |
| Does it follow? | **Yes.** Average correlation inside a person 0.26 (0.22 to 0.29), and 0.30 when the time of day is taken away |
| Does it help? | **Yes.** The error falls by 0.34 mmHg (0.24 to 0.44) |
| Which version? | **New last layer, with the pulse rate as one more feature.** The network as it was trained in surgery does not help on the forearm: 0.03 mmHg (−0.01 to 0.07). The pulse rate alone gives 0.18 |

With about four own readings in 24 hours the error of the method is 10.1 mmHg. The best simple rule, own average and time of day, has 11.0, and the last reading kept 13.5. **Without an own reading** the method is no better than the simple guess: 9.38 against 9.46 mmHg for the person’s average, a gain of 0.08 (−0.09 to 0.24). So the device shows a range and asks for one reading, as planned for this case. All numbers with intervals are in the tab Evidence so far.

### Two improvements tried on 30 December 2026

**Neither was taken, by rules that stood in the diary before the runs.**

| Idea | Result on the 194 people | Decision |
| --- | --- | --- |
| The usual level of a person from the pulse, for people without an own reading | At rest the error of the person’s average changes by −0.17 mmHg (−0.49 to 0.15). The pulse explains only 5 to 8% of what the questions leave open | **Not taken.** The start level stays as it is |
| Arm position, movement and steps beside the pulse | 9.99 against 10.09 mmHg on the schedule, a change of −0.10 (−0.18 to −0.02) | **Not taken.** The limit was a gain of 0.1, and it was missed by a hair |

**A step counter says as much as the pulse.** With arm position, movement and steps instead of the pulse the error is 10.11 mmHg, against 10.09 with the pulse and 10.44 with neither. On top of arm and steps the pulse still takes off 0.12 mmHg (0.07 to 0.17). The paper has to say this, so the step counter becomes one more comparison method (section 9). With the stronger signal below, the pulse is better again, by 0.15 mmHg (0.04 to 0.26).

### The whole network learns from the worn sensor, 30 December 2026

**All weights are now trained on with the cuff readings of the development people, not only a new last layer (change 8).** This network was built as the start of a comparison method. It gave the better signal, and by the rule that stood in the diary before the run it became the signal of our method.

| Systolic error in mmHg, 194 people, first of four repeats | New last layer | Whole network | Change |
| --- | --- | --- | --- |
| About four own readings in 24 hours | 10.12 | 9.96 | −0.16 (−0.24 to −0.08) |
| One own reading at the start | 11.32 | 11.12 | −0.20 (−0.32 to −0.07) |
| Three own readings at the start | 10.99 | 10.74 | −0.25 (−0.37 to −0.12) |
| No own reading, single values | 13.10 | 12.79 | −0.31 (−0.43 to −0.19) |
| No own reading, the person’s average | 9.43 | 9.19 | −0.24 (−0.41 to −0.08) |

The simple guess has 13.38 in the fourth row and 9.51 in the last. Every comparison method now gets the same signal.

**The whole comparison was then calculated again,** with four repeats and the same 194 people:

- **Error:** our method has 9.96 mmHg, and every other kind of method has more. The best simple rule has 11.03 (1.07 more, 0.81 to 1.33) and the last reading kept 13.51. The three methods that learn from the own readings have 10.11 to 10.14 (0.15 to 0.18 more, every interval above zero), boosting 10.36.
- **Harm:** 5.0% of the people get more than 2 mmHg worse than with the last reading kept, against 8 to 9% with the methods that learn. In intensive care the gap is wider: 4.9% against 19% with a mixed model that gets the same signal and readings, and its error is 0.72 mmHg higher (0.47 to 0.98).
- **Worth of the pulse:** 0.47 mmHg (0.36 to 0.59).
- **Without an own reading** the answer stays no: 9.29 against 9.46 mmHg for the person’s average (−0.17, −0.37 to 0.03). At rest the gain is 0.09 mmHg (−0.02 to 0.20).

## 9. What the method must beat

All methods get the same readings, signals and answers at the same moments. Each is tuned on the same development people with the same number of tries.

| Method | Used | Why it is here |
| --- | --- | --- |
| **Last reading kept** | with own readings | the simplest device. Harm is counted against it |
| **Average of the last three** | with own readings | calms a noisy cuff. The best simple rule in intensive care so far |
| **Average of all own readings** | with own readings | beat fine-tuned networks in all 65 comparisons with 1 to 21 days of readings in [PPGBP-Bench 2026](https://doi.org/10.3390/s26247848) |
| **That average and the time of day** | with own readings | the baseline that no signal model clearly beat on Aurora-BP ([Mukkamala et al. 2023](https://doi.org/10.1161/HYPERTENSIONAHA.122.20410)) |
| **Simple guess:** age, sex, body size, known high blood pressure, medicine, time of day | without | what a questionnaire knows. The rival in question 3 |
| Simple guess and heart rate | without | a watch without a blood pressure network |
| One value for everybody | without | the weakest guess |
| Network and last offset | with own readings | the usual calibration of a watch |
| Fixed trust in each reading | with own readings | one setting for everybody, as in [Lee et al. 2026](https://doi.org/10.3390/diagnostics16223713) |
| Boosting that knows the age of the reading | with own readings | ordinary machine learning, as in [Adewumi and Oladunni 2026](https://arxiv.org/abs/2610.29091) |
| Network taught by the same cuff readings | with own readings | the usual deep learning answer: [Jo et al. 2024](https://arxiv.org/abs/2411.17785), [RECAST 2026](https://arxiv.org/abs/2608.28271) |
| Update without true readings | both | the method that harmed people in experiment 1 |
| The method with a step counter instead of the pulse: arm position, movement and steps | both | a reader will ask whether the pulse sensor is needed. On the development people the pulse is better by 0.15 mmHg |

The four simple rules in bold compete to be the rival in questions 1 and 2. The model and the simple guess learn from the same people and get the same answers, so that only the pulse signal makes the difference in question 3.

## 10. Does it hold when things change?

This section earns the word “Non-Stationary”. The European Society of Hypertension names six tests for cuffless devices ([Stergiou et al. 2023](https://doi.org/10.1097/HJH.0000000000003483), abstract only). Our data can ask five of these questions. Only the sixth, blood pressure under a new medicine, is not possible.

| Change | Data | What is compared | Closest test of the Society |
| --- | --- | --- | --- |
| Age of the reading | all groups | error after minutes, hours and one day; after 7, 14 and 21 days if CAS-BP is granted | recalibration |
| Day and night | Aurora-BP 24 hours | reading by day, judged at night | awake and asleep |
| Posture and arm | Aurora-BP 24 hours, first visit | reading while sitting, judged lying, standing, and with the arm that wears the sensor hanging, in the lap or at heart height | device position |
| Exercise | Aurora-BP 24 hours, first visit | before, right after the bike, after 3 and 6 minutes of rest | exercise |
| Rest against two observers | Aurora-BP, two visits | size of the error, with no reading and with one | static |
| New device or place | Boston, Aurora-BP | numbers of the old place against 50 volunteers of the new one | none |

- **Passed** means: in no row is the model more than 0.5 mmHg worse than the best simple rule.
- **Does it adapt?** The same model with fixed weights runs beside it. Only a smaller error after the change counts as adaptation.
- **Not a validation.** The questions are borrowed, not the approval. No accuracy standard is claimed.
- **Forearm and finger come with different devices.** So nothing is claimed about the place of the sensor.

In intensive care the first row is already measured. From under 20 to over 150 minutes after a reading, the error of the kept reading grows from 10.3 to 14.8 mmHg, and that of the model from 9.4 to 12.5.

### Result on the development people

**Passed: in none of 16 situations is the method more than 0.5 mmHg worse than the best simple rule.** The gain is largest where the pressure moves most. Systolic pressure in mmHg, one value per person, 157 to 194 people (30 December 2026):

| Situation | Pressure moved by | The method | Best simple rule | Difference (95% interval) | Inside the 90% range |
| --- | --- | --- | --- | --- | --- |
| One reading, under 4 hours old | +2.9 | 10.2 | 11.2 | −0.99 (−1.53 to −0.44) | 92% |
| One reading, 12 to 18 hours old | −14.6 | 11.6 | 13.7 | −2.05 (−2.81 to −1.28) | 90% |
| Night, 0 to 6 h | −18.5 | 11.1 | 12.8 | −1.66 (−2.25 to −1.09) | 92% |
| Early morning, 6 to 8 h | −14.2 | 11.0 | 12.7 | −1.72 (−2.42 to −1.04) | 92% |
| Lying | −2.7 | 6.8 | 7.4 | −0.56 (−1.05 to −0.06) | 96% |
| Standing, arm down | +1.9 | 7.5 | 7.3 | +0.24 (−0.19 to +0.68) | 96% |
| Right after walking on the bike | +15.2 | 14.6 | 15.6 | −1.01 (−1.52 to −0.51) | **73%** |
| Right after running on the bike | +31.0 | 28.4 | 30.9 | −2.52 (−3.11 to −1.92) | **30%** |
| After 3 minutes of rest | +8.3 | 9.8 | 11.4 | −1.56 (−2.11 to −1.01) | 88% |
| After 6 minutes of rest | +4.8 | 7.2 | 8.2 | −1.09 (−1.64 to −0.52) | 96% |

- **The personal weights are not what adapts.** With fixed weights the error is the same in all 16 situations. What adapts is the level of the person: each own reading moves it, and an old reading loses weight with time. The mixed model gets the same signal and readings but never forgets a reading, and it is 0.18 mmHg worse (0.04 to 0.32). The paper must say this plainly.
- **Right after exercise the 90% range is wrong.** It was tried whether a fast pulse can hide the number. It cannot: when the cuff measured, the pulse had already fallen again. So the device needs about five minutes of rest before a number, as every cuff does. This goes into the limits.

## 11. Statistics

**The person is the unit.** Ten thousand readings of 29 people count as 29 people.

1. **One value per person:** the average size of the systolic error over all judged readings, and in question 3 the size of the error of the person’s average. People count equally.
2. **Paired comparison:** both methods on the same readings of the same person. The interval comes from 10,000 redraws of people.
3. **Three main questions:** Holm’s correction keeps the chance of any false “yes” at 5% in total. All other results are supporting and marked as such.
4. **Every estimate counts,** also those the device would hide (section 7). Hiding can therefore not make the error look smaller.
5. **Who is judged:** people who did not teach, with at least four valid cuff readings in hospital, eight in the 24 hours of Aurora-BP, and three at rest in the two visits. Poor signals are no reason to leave somebody out.
6. **Luck of the draw:** the three training runs of the network are averaged and also shown one by one. In development the volunteers are drawn 20 times, to show how much depends on who teaches.
7. **Groups of people** by sex, age, skin tone and known high blood pressure: shown with intervals, without claims, and only from 20 people on.

**Is the number of people large enough?** The half widths use the strictest step of Holm’s correction. The spread between people was measured on development people: used patients of intensive care for question 1, the 200 of Aurora-BP for questions 2 and 3.

| Test, against the best simple rule or guess | People | Spread of the gain between people | Half width of the interval | Gain that is found in 4 of 5 cases |
| --- | --- | --- | --- | --- |
| Question 1, Boston | 2,000 | 3.0 mmHg | 0.16 mmHg | 0.22 mmHg |
| Question 2, Aurora-BP, 24 hours | 338 of the 348 | 1.9 mmHg | 0.25 mmHg | 0.34 mmHg |
| Question 3, Aurora-BP, two visits | 616 | 0.7 to 1.4 mmHg | 0.07 to 0.14 mmHg | 0.09 to 0.19 mmHg |

Question 3 can find even a gain of 0.1 to 0.2 mmHg. On the development people the gain at rest was 0.03 to 0.09 mmHg and could be zero, so a “no” is likely. A gain that small would not justify a number without a cuff. The device therefore shows one only if the gain is at least 0.5 mmHg as well.

The rule of at least 0.5 mmHg against the last reading kept is harder than this table. If the true gain is exactly 0.5, it is met only every second time. If the true gain is 0.75, the 348 people meet it in 91% of cases, and Boston practically always. On the development people the gain was 1.1 to 1.4 mmHg in intensive care and 3.6 in daily life.

**How harm is counted.** A person is harmed if the error is more than 2 mmHg larger than with the last reading kept, because that is what the person would have without the device. Reading noise alone makes some people look harmed. Two numbers therefore stand beside the raw share: the share that chance would give, and the share left after the noise is taken out. The limit is a choice: a usual pressure 2 mmHg higher goes with about 7% more deaths from stroke and heart disease at ages 40 to 69, our calculation from [one million adults](https://doi.org/10.1016/S0140-6736%2802%2911911-8) (abstract only). The paper shows every limit from 1 to 10 mmHg.

## 12. Steps, time and stop rules

**Every step starts as soon as the one before is finished; nobody waits for a week in a calendar.** Only two points wait for people: the public registration, which you make in your own name, and the second yes. The locked runs themselves take about one day of computing.

If a journal reviews the plan first (section 14), its review comes between the freeze and the locked runs. A worn set that arrives after the locked runs waits for the revision of the paper.

Each rule is fixed before the run that it judges. A stop is written into the diary and reported. During development the method may then be changed and tested again, as the end of this section explains.

| Step | Go on if | Otherwise | Result |
| --- | --- | --- | --- |
| Signal | the signal follows and helps on the forearm (section 8) | “Wearable” leaves the title, and the paper says that time and cuff readings do the work | **Go** |
| With own readings | lower error than the best simple rule and at least 0.5 mmHg below the last reading kept, both intervals below zero, on development people who did not teach | question 2 is still tested once, probably with a “no”, and the hospital test carries the paper | **Go** |
| No own reading | lower error than the simple guess, interval below zero | the device shows a range and asks for one reading. Question 3 is still tested once | **No** |
| Other methods | no other method of section 9 is better than the model | the better one becomes the method, and the plan is rethought before anything is locked | **Go,** after a second look. One expert alone was as accurate as the 120, but in intensive care 15% instead of 8 to 9% of the people got worse with it (systolic or diastolic), so the 120 stay |
| Range | the 90% range holds 85 to 95% of the readings in every group of section 7, on worn people | it is widened and checked again. No registration before | **Go:** 91 to 93% |
| Changes (section 10) | in no situation more than 0.5 mmHg worse than the best simple rule | the paper names the situations | **Passed** |
| Rehearsal | the whole run repeats the development numbers exactly, and the look-ahead test passes | find the error first | **Passed:** the same errors for all 194 people; nothing looks ahead in 1,551 people; the raw files give the same data |
| Freeze | all rows above are answered | – | **Done** on 30 December 2026 |
| Registration | it is public or under embargo, with its date | no locked run | **Done:** osf.io/8yprc, 31 December 2026, under embargo; one update on 1 January 2027 |
| Second yes | you and your guide say yes, with a date | no locked run | **Given:** your guide on 31 December 2026, you on 1 January 2027 |
| Counts | at least 1,500 people to judge in Boston, 300 and 500 in the two groups of Aurora-BP, never counting those who teach | the paper states the lower power. No group is topped up with used people | **Met:** 2,632 in Boston, 342 and 617 in the two groups of Aurora-BP |
| Locked runs | none: one run for each group, always reported | – | **Done** on 1 January 2027, one run each: three times yes (table at the top) |

**Each part of the model was also taken out once:** signal, questions, time of day, personal weights, and volunteers (0, 10, 25, 50 and 100). The locked test repeats this list for information only.

**Computing** fits into Kaggle’s free hours: about 65 processor hours and at most 20 GPU hours in the whole study, estimated from the runs so far.

### When may the plan change?

**During development it may change whenever a problem shows up. For the one final test on locked people it is fixed.**

| When | What may change | What is written down |
| --- | --- | --- |
| **Development,** now until the freeze: only the 200 people and patients who are already used | Everything that a problem calls for: the signal, the last layer, the experts, the range, the limits, the rivals, even a question | The date, the change, the reason, and what we had already seen |
| **After the freeze,** before a locked group is opened | Only what cannot wait: an error, missing data, a new dataset | A dated amendment in the public registration, before anybody looks |
| **After a locked group is opened** | Nothing in the main result. A real error in the code is repaired, and both results are shown. New ideas are marked “exploratory” | All of it, in the paper |

Two things stay fixed from today: who is locked, and that every version we try stays in the diary, also the bad ones.

**Why not change until the very end?** The more often a method is changed on the same 200 people, the better it looks on them, even if nothing has improved. Only people who were never used for a choice can show whether a change was real.

**How others do it**

- **Medicine:** the statistical plan may be updated until the moment when the results are uncovered. Then it is final ([ICH E9](https://database.ich.org/sites/default/files/E9_Guideline.pdf), the guideline for drug trials).
- **Psychology:** plans that are followed perfectly are the exception. A change is accepted if it is reported openly ([Willroth and Atherton 2024](https://doi.org/10.1177/25152459231213802), abstract only), and it can even make a result more valid ([Lakens 2024](https://doi.org/10.1525/collabra.117094), abstract only).
- **Machine learning:** the development people may be used as often as needed, the test people once. Choosing again and again on test people creates findings that are not true ([Dwork et al. 2015](https://doi.org/10.1126/science.aaa9375), abstract only). Test data that leaked into the training made results look too good in 294 papers from 17 fields ([Kapoor and Narayanan 2023](https://doi.org/10.1016/j.patter.2023.100804), abstract only).

## 13. What can go wrong

1. **The agreement for Aurora-BP has limits.** Your guide has confirmed that it covers this experiment. But the data may not be passed on or joined with other sets, and the paper may show only totals.
2. **The signal may add little.** In intensive care it was worth only 0.3 mmHg, on the worn development people 0.5 (section 8). In the locked tests it was 0.24 and 0.52 mmHg, and 2.49 in surgery, in the hospital where the network was trained.
3. **Without an own reading there may be nothing to show.** In two groups of intensive care patients the model was no better than one fixed value: 16.8 against 17.0 mmHg, and 18.1 against 18.1. On the worn development people it was no better than the simple guess either. Reports on the algorithm Alysis-001 say otherwise, in [78 treated patients](https://doi.org/10.1038/s41440-026-02728-z) and in a [preprint of December 2026](https://doi.org/10.64898/2026.12.15.26370506) (abstract only). Their data are not open. Question 3 tests the same claim on open data.
4. **The device may stay silent too often.** In intensive care the rules of section 7 hide the number in 63% of the moments, even with one reading an hour. On the development people in daily life it was 28%, with one reading every four hours and a limit of 25 mmHg.
5. **A sudden fall can be missed.** In intensive care the device still showed a number at a third of the real falls, even with both rules of section 7. The rules are for the display only. They are never called an alarm.
6. **Both worn main tests use one study device.** CAS-BP would be the second. Without it the paper says “one device”.
7. **Aurora-BP holds only short pieces of pulse,** 15 seconds for each cuff reading in daily life (section 5). Nothing can be said about the time in between.
8. **Extremes are pulled to the middle.** People far from the average are shown too close to it until they have several readings.
9. **The cuff is a noisy judge.** Errors look larger than they are, for every method alike.
10. **Hospital is not daily life.** Results from intensive care are never used as proof for a watch.
11. **Others are fast.** Several close papers appeared in 2026. The public registration and a preprint protect the idea.

## 14. How this gets published

**Nobody can promise a top journal. But this plan leads to a paper whatever the answers are.**

| Answers | What the paper says | First choice |
| --- | --- | --- |
| 1 and 2 yes | One model for everybody: what each own cuff reading buys, how fast it ages, and when a watch must not show a number | IEEE Journal of Biomedical and Health Informatics: no fee up to 8 pages. npj Digital Medicine only if it waives its fee |
| Only 1 or only 2 yes | The model helps in hospital but not in daily life, or the other way round. Where it does not help, a simple average does as well, shown on open data | IEEE Journal of Biomedical and Health Informatics. It has a route without a fee |
| 1 and 2 no | How fast a cuff reading ages, and how many people a model makes worse | a journal that judges the method and not the direction of the result, and that has a route without a fee. Still to be found: PLOS ONE charges one |

The answer to question 3, yes or no, is part of each of these papers.

**Both drafts are complete, and all tests are done since 1 January 2027.** Still missing are the names, the funding statements, a public address for the code, the ethics statement of experiment 1, and your guide’s approval. You and your guide can now choose. **Two papers** give two publications: experiment 2 fills the 8 pages that cost nothing at the IEEE journal, and experiment 1 (10 pages) goes online as a preprint before it, because experiment 2 cites it. **One joint paper** is the stronger single paper, because it shows the problem and the answer. It needs 12 to 14 pages, so a journal without this limit. Experiment 1 alone has the smallest chance, because between hospitals its models were no better than one fixed value.

**Of two routes, the usual one was chosen on 31 December 2026.** Once the locked data are open, the other route is closed, because most journals that review the plan first ask that the authors have not had access to the data.

|  | Usual route | Plan first (Registered Report) |
| --- | --- | --- |
| Order | rules registered in public (OSF, free), locked test, then submission | the journal reviews the plan and accepts it in principle, then comes the locked test |
| If the answers are “no” | a top journal will hardly take it | published all the same, if the plan was followed |
| Where | IEEE, or another journal with a route without a fee | [Nature Communications](https://www.nature.com/ncomms/submit/registered-reports), [PNAS Nexus](https://academic.oup.com/pnasnexus/pages/registered-reports-guidelines), or a [JMIR journal](https://support.jmir.org/hc/en-us/articles/360003450852-What-is-a-Registered-Report) that the editor chooses |
| Data that exist already | no condition | the first two allow them only if the authors had no access before; JMIR marks the plan “data existing”. The 348 people would be shown beside the registered tests, and the editor must be told what was counted so far in Boston and Seoul |
| Cost | none at IEEE up to 8 pages; pages 9 and 10 cost [250 US dollars each](https://embs.org/jbhi/prepare-and-submit-your-manuscript) | [JMIR](https://jmir.org/about-journal/article-processing-fees): 1,900 US dollars for the plan and 3,150 for the results in JMIR mHealth and uHealth. The other two charge fees as well |
| Time | no waiting | some months between the freeze and the locked runs |

**Reason:** the department does not pay a fee, and every journal we found for “plan first” charges one. India’s national programme ONOS pays the fee for a list of leading open access journals, for students too, but only at its member institutions ([guidelines](https://www.onos.gov.in/public/docs/APC-Guidelines.pdf)). As far as we found, private universities are not members yet. Your library knows.

**On every route:** the TRIPOD+AI checklist, open code, a preprint on the day of submission, and an open statement on the use of AI tools, which journals ask for.
