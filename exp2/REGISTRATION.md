# Experiment 2: text for the public registration

> Copy of the working document (claude.ai, revision 12, 31 December 2026).

This text fixes the three questions, the method and the rules before anybody opens the locked people. It follows the 25 fields of the form “Secondary Data Preregistration” on osf.io.

## What you do with this text

1. Read it with your guide. Fill in the names, ORCID and department under 2.
2. Make a free account on osf.io in your own name and confirm the mail.
3. Open [osf.io/registries/osf/new](https://osf.io/registries/osf/new). No project is needed: answer “No” to the question about an existing project. Choose the form “Secondary Data Preregistration” and create the draft.
4. Copy the first page and the answers into the form. The plain text file with one block for each field is the easiest source. Attach the zip file with the code at the field “Codebook”.
5. Read everything once more on the last page. Register, choose public or embargo, and submit.
6. Approve the registration with the link in the mail from OSF. Without an answer it is approved by itself after 48 hours. Every administrator of the registration gets this mail and can also cancel.
7. Send me the address of the registration and the yes of your guide, with its date. The scripts of the locked runs refuse to work without these two.

**After step 5 nothing below may be changed, except by a dated update that says why.** The attached file can never be exchanged.

## The first page of the form

- **Title:** the title under 1.
- **Description:** Cuffless blood pressure devices need cuff readings of the wearer from time to time. We test one frozen model that works with no, one or many own cuff readings. Three questions are answered once, on people who had no part in its development: patients in intensive care (MIMIC-III, Boston) and people with a sensor worn on the forearm (Aurora-BP). Method, code and rules are fixed here before the test.
- **Contributors:** you as administrator. Your guide by name and mail address, with “read” permission. An account is not needed.
- **License:** CC-By Attribution 4.0 International.
- **Subjects:** Biomedical Engineering and Bioengineering; Artificial Intelligence and Robotics.
- **Tags:** blood pressure, cuffless, photoplethysmography, wearable, calibration, personalisation.

## Study information

**1. Title.** Adaptive machine learning for non-stationary wearable blood pressure monitoring: one model with or without a cuff. Three tests on locked data.

**2. Authors.** Chandra Manikanta \[ORCID\]; \[name of the guide, ORCID\], \[department, university\].

**3. Research questions.** Cuffless devices estimate blood pressure from a pulse signal (photoplethysmography, PPG) and need cuff readings of the wearer from time to time. We built one model that works with no, one or many own cuff readings. All its settings are frozen. We ask:

1. *In hospital, with cuff readings:* does the model follow systolic pressure better than the best simple rule a person could use without a device?
2. *Worn in daily life, with cuff readings:* does the same hold on a worn sensor?
3. *Worn, without any own cuff reading:* does the pulse signal tell more about a person’s systolic pressure than a few questions and the time of day?

**4. Hypotheses.** All are directional and tested with paired differences between methods, one value per person (null hypothesis testing with bootstrap intervals).

| Question | “Yes” means, for systolic pressure |
| --- | --- |
| 1 and 2 | All three: (a) the mean absolute error is lower than that of the best simple rule, interval below 0; (b) it is at least 0.5 mmHg lower than with the last cuff reading kept, interval below 0; (c) the share of people who get more than 2 mmHg worse than with the last reading kept is at most 5 percentage points above the share that chance alone gives |
| 3 | The absolute error of the person’s average pressure is lower than that of the simple guess (questions and time of day), interval below 0 |

The best simple rule was named on development people. In hospital it is the *mean of the last three own readings*, in daily life the *average of all own readings plus the usual effect of the time of day*. From the development data we expect “yes” for questions 1 and 2. For question 3 we expect no useful effect: on development people the gain was not different from zero.

## Data

**5. Datasets.**

| Question | Dataset | People | Reference |
| --- | --- | --- | --- |
| 1 | MIMIC-III Waveform Database Matched Subset 1.0, Boston, intensive care | about 2,500 who were not used before; 50 teach, about 2,000 are judged | arm cuff of the monitor |
| 2 | Aurora-BP, 24-hour group: a sensor worn on the forearm, 15 seconds of PPG with every cuff reading | 548; 200 for development, **348 locked** | automatic arm cuff, every 30 minutes by day, every 60 at night |
| 3 | Aurora-BP, two-visit group: the same sensor, people at rest, two visits about a day apart | 672 in the documentation; 50 teach, about 616 are judged | two trained observers with a stethoscope |

Supporting, without a rule of its own: surgery patients of VitalDB (Seoul) without an arterial line, 2,351 people never used before; 50 teach, the others are judged.

**6. Openness.** MIMIC-III Waveform Database Matched Subset: open licence. Aurora-BP: files on Zenodo under a data use agreement (research only, no passing on, no joining with other data). VitalDB: open.

**7. Access.** MIMIC: [10.13026/c2294b](https://doi.org/10.13026/c2294b). Aurora-BP: [10.5281/zenodo.19099166](https://doi.org/10.5281/zenodo.19099166). VitalDB: [10.1038/s41597-022-01411-5](https://doi.org/10.1038/s41597-022-01411-5).

**8. Dates of access.**

- *Aurora-BP, 24-hour group:* downloaded on 25 December 2026 for an earlier experiment of ours. The table of answers (age, sex, body size, known high blood pressure, medicine) was read on 30 December 2026, and only the lines of the 200 development people were kept. A table with arm position and steps was read for the same 200. Lines of locked people of this group passed through the program, but only their coded number was looked at.
- *Boston:* names of the files, and the file headers of 2,000 never-used people, on 29 December 2026.
- *Seoul:* the table of operations and the index of recordings, on 22 December 2026.
- *Counting:* to estimate how many people can be judged, a script counted the cuff readings of 60 never-used people in Boston and of a sample of never-used people in Seoul. No pressure was printed, summarised or saved.
- **Not downloaded at the time of registration:** the cuff readings and recordings of the two-visit group, and those of all other never-used people in Boston and Seoul.

**9. How the data were collected.** By others, before this study: monitors in intensive care (Boston); a study of cuffless sensors with volunteers in the United States, balanced for sex and known high blood pressure (Aurora-BP). Boston are very ill people, Aurora-BP are volunteers with a study device. Neither group stands for all users of a watch.

**10. Codebooks.** The web pages of the datasets under 7. Our code reads the files as described there.

## Variables

**11. Manipulated variables.** None. We decide which cuff readings the model gets (table below), in the same way for every method.

**12. Measured variables.**

- *Outcome:* systolic pressure of the cuff reading in mmHg (diastolic as a supporting outcome).
- *Input:* 10-second windows of PPG and the pulse rate, time of day, answers to five questions (Aurora-BP), and the own cuff readings that the schedule gives.
- *Valid reading:* systolic 60 to 220, diastolic 30 to 130, difference at least 10 mmHg.

**Schedule: which readings teach and which judge.** An estimate is stored before the reading is compared with it. Withheld readings are never given to the model.

| Group | Readings that teach | Readings that judge | PPG used |
| --- | --- | --- | --- |
| Boston | the first valid one, then always the next one that comes at least 60 minutes after the last teaching reading | every valid one from the second on, at most 40 readings in the first 16 hours | 30 seconds that end 90 seconds before the value appears on the monitor |
| Aurora-BP, 24 hours | “sitting, arm in the lap” of the first visit, then always the next one at least 4 hours after the last teaching reading, between 8:00 and 22:00 | every valid one of daily life | the 15 seconds recorded with this reading |
| Aurora-BP, two visits | none | all valid resting readings of both visits (all but those after the exercise bike) | the 15 to 27 seconds recorded with this reading |
| Seoul (supporting) | as in Boston, with 15 instead of 60 minutes | every valid one from the second on | as in Boston |

If “sitting, arm in the lap” is missing: “sitting, arm up”, then “sitting, arm down”, then the first valid reading of daily life.

**13. Unit of analysis, who counts, expected number.** The unit is the person.

- *Boston:* everybody not used in our earlier experiment, not from the newborn unit, with at least one hour of PPG and at least four valid cuff readings, at least 5 minutes apart. The coded numbers of all never-used people are sorted and put into random order (numpy, seed 20261230). The first 50 who count teach the place. All others are judged, about 2,000.
- *Aurora-BP, 24 hours:* the 348 people whom a random draw set aside on 30 December 2026 (list with fingerprint below), if they have at least 8 valid readings in daily life: about 338.
- *Aurora-BP, two visits:* everybody with at least three valid resting readings, without the six people of the public sample of the dataset. The first 50 of a random order (same rule) teach the place. All others are judged, about 616.

If a group turns out smaller, it is judged all the same and the lower power is stated.

**14. Missing data.** At a moment without a readable pulse the model estimates from time, answers and own readings, and the moment counts. An unanswered question is set to the average. People with poor signals stay in the analysis.

**15. Outliers.** None are removed apart from the limits of a valid reading.

**16. Weights.** None. Every person counts equally.

## What we know already

**17. Earlier work on these data.** An earlier experiment of ours (manuscript in preparation) tested another method, updating a network without true readings. It used 1,492 patients of the Boston database, who are left out here, and all 548 people of the 24-hour group, once.

**18. What we know about the locked people.**

- *24-hour group:* **not unseen.** The earlier experiment opened all 548 recordings and scored 524 people. We know totals of the whole group: the frozen network of that experiment had an error of 16.8 mmHg (19.0 for one fixed value), and a new cuff reading kept until the next one errs by 12.3 mmHg. No setting of the present model was chosen on the 348 people. The model was developed on the other 200.
- *Boston:* we know from file headers how many never-used people have PPG and a cuff. For 60 of them a script counted the readings (a median of 33 in 24 hours). No pressure of any of them was seen. The same holds for Seoul.
- *Two-visit group:* never opened by us, except that the public sample of the dataset holds six people of this group. We used their files to try our reading code and left them out. Published papers give totals of this group, for other questions (for example arXiv:2610.29091).
- *The public sample* also holds six people of the 24-hour group. We looked at their files for the same reason.
- *Development results* that shaped our expectations are listed under 20.

## Analysis

**19. Statistical models.** The method is frozen. Nothing in it depends on the locked people except the numbers that the 50 volunteers of Boston and of the two-visit group teach.

1. *Network:* a convolutional network trained on surgery patients (VitalDB), PPG alone, three training runs averaged. For Aurora-BP all its weights were trained on with the cuff readings of the 200 development people. It does not change during the test.
2. *Start level:* a linear formula of the five answers and the time of day (two harmonics, and a term for the study visit). For question 2 it was learned from the development people, for question 3 it is learned from the 50 volunteers of that group. In Boston, where the answers are not known, it is the average of the 50 volunteers.
3. *Personal model:* 120 Gaussian process experts, 108 that follow the pressure and 12 that keep the last reading. Fourteen numbers of the place are learned from the volunteers; they start at values learned earlier from 266 surgery patients (arterial line with noise added in place of a cuff). After each own reading the experts that predicted it well gain weight.
4. *Range:* a 90% range whose width was corrected on volunteers. A number is shown only if its lower end is at least 90 mmHg and it is at most 25 mmHg wide to each side. The display does not touch the three main questions: every estimate counts.

*Tests.* For each person the absolute errors are averaged over the judged readings (question 3: the absolute error of the average of all estimates against the average of all readings). The paired difference between two methods is averaged over people. The interval comes from 10,000 bootstrap samples of people (percentile method, seed 20261230). Harm by chance: the two errors of every reading are swapped at random, 200 times.

**20. Effect sizes.** The smallest gain that matters is 0.5 mmHg against the last reading kept. On development people (cross-validated, not independent of our choices) we saw:

| Question, development people | Against the best simple rule | Against the last reading kept | People more than 2 mmHg worse (share by chance alone) |
| --- | --- | --- | --- |
| 1: 376 used patients, on whom the settings were chosen | −0.99 (−1.24 to −0.75) | −1.09 (−1.35 to −0.84) | 7.2% (8.7%) |
| 1: 349 other used patients, after 50 others had taught the place | −1.35 (−1.67 to −1.05) | −1.43 (−1.73 to −1.14) | 4.9% (9.1%) |
| 2: 194 people with the worn sensor | −1.07 (−1.32 to −0.81) | −3.55 (−4.02 to −3.07) | 5.2% (10.8%) |
| 3: 189 people at rest in both study visits, after 50 others had taught the group | −0.06 (−0.18 to +0.05) against the simple guess; diastolic −0.36 (−0.66 to −0.06) | – | – |

Differences of the systolic error in mmHg with 95% intervals; negative means that the model is better.

**21. Precision.** With the spread between people measured on development people and the strictest step of Holm’s correction:

| Question | People | Spread of the gain between people (SD) | Half width of the interval | True gain that is found in 4 of 5 cases |
| --- | --- | --- | --- | --- |
| 1, against the best simple rule | 2,000 | 3.0 | 0.16 | 0.22 |
| 2, against the best simple rule | 338 | 1.9 | 0.25 | 0.34 |
| 2, against the last reading kept | 338 | 3.4 | 0.45 | a true gain of 0.75 meets the second part of the rule in 91% of cases |
| 3, against the simple guess | 616 | 0.7 to 1.4 (four repeats) | 0.07 to 0.14 | 0.09 to 0.19 |

All in mmHg. Question 3 can therefore find a gain that is too small to be of use to a person. A “yes” there is an answer about the signal. The device would show a number without an own reading only if the gain is at least 0.5 mmHg as well.

**22. Inference criteria.** Holm’s correction over the three main questions: a question is answered “yes” if its rule holds with 98.333% intervals; once one question is “yes”, the remaining ones are tested with 97.5%, and then with 95% intervals. For questions 1 and 2 all three parts of the rule must hold at that level. Everything else is supporting: 95% intervals, no claim of a test.

**23. If something goes wrong.** Each locked group is run once. If a run stops for a technical reason before a result is printed, it is started again unchanged and this is reported. If a real error in the code is found after a result is known, both results are published. The numbers of a new place are fitted with a fixed number of steps, as in development, so there is no choice to make if the fit has not settled.

**24. Robustness.** Reported beside the main results, whatever they show:

- *Every group:* diastolic pressure; each of the three training runs alone; coverage and width of the range; no own reading, and several numbers of own readings.
- *Questions 1 and 2:* the method without the pulse signal, without personal weights, without the 12 keep experts, and with one expert; harm at limits from 1 to 10 mmHg; the four numbers on low pressure; the age of the last own reading.
- *Worn sensor:* a step counter in place of the pulse; other methods with the same signal and readings (mixed model, fine-tuned last layer, network trained on the own readings, boosting, update without true readings); day and night, posture, exercise; groups by sex, age, skin tone, known high blood pressure and medicine (from 20 people on).
- *Two visits:* the error after one and after three own readings, and with a reading that is a day old.
- *Boston:* a mixed model with the same signal and readings; 0, 10 and 25 volunteers; groups by usual pressure; the arterial line as a second judge.

**25. Exploratory analyses.** Anything not listed here is marked “exploratory” in the paper.

## Fingerprints

| What | sha256 |
| --- | --- |
| Frozen numbers of the worn sensor (start level, 14 numbers, start weights, range) | `7c6e18073f22bfbb4f05c0cca269558aaae3bf04c3f316f1bf760cfe30ba90bc` |
| Three final networks of the worn sensor | `fbc189a3b7bc9d741fd1cd9f3450e4bb920c036ed6816d21b7691a5db155a57f` |
| List of the 348 locked people, 24-hour group, drawn order | `a5eb4b8ee2a49675e2041a40e0f8a55bb2d930a6006db702136ecbdd407eeee1` |
| List of the 200 development people, drawn order | `b3ce33b01c0948302f5dcc5811ae1fc82b38c0a1eb221c0fc75484f13548d22b` |
| Boston: 8,607 never-used people, drawn order | `26d33a81eacc1ed001dcc8ae96c770ba36a4969732b8bc7047c669220c2ca5eb` |
| Seoul: 2,351 never-used people, drawn order | `aa662df24c5cce8c61e2d5d34b7c1d275367fde5b560aea18b9f8e7a8f5a0763` |
| Code: the file experiment-2-registration-code.zip that goes with this text (commit f1de10acf194838e1eb47dc447b8dc4f64bea399) | 806eeb021b48056e4b1a709b2b5773c4080b5441b3433e718d00b85bbc135bd4 |

The scripts of the locked runs calculate the fingerprints that concern them again and stop if one is different. The two-visit group is drawn by the rule under 13, with the same seed.

## What is still open

- Names, ORCID and department under 2.
- The yes of your guide, with its date.

Decided on 31 December 2026: register now, run the locked tests, then submit to a journal without a fee. No change to the answers. No waiver of an ethics committee is asked for: the data were collected by others under their own approvals and carry no names, and the paper says so in one sentence.
