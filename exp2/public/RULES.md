# Rules of the checks that were added after the answers

These checks are exploratory. They were not registered. No answer and no stored estimate is changed by them. The rules below are copied from our dated diary (`exp2/log.md` in the scripts and logs); each was written down before its run.

## Three more learning methods in intensive care (1 January 2027, 14:50 IST; scripts 77, 79, 80)

1. *People and readings:* the 2,632 judged patients of main question 1, the same teaching and judging readings (fingerprint `00b917ed...`), and the stored estimates of the model (`9515f2c9...`). The model does not run again.
2. *Methods, as on the worn sensor (`45_comparison_again.py`, `exp2net.py`), SBP:* (a) gradient boosting that learns the error of the best simple rule and knows the last three own readings and their ages, the averages, the number of
   readings and the network's value now and at the own readings; (b) the last layer of the network fine-tuned on the own readings; (c) the whole network trained on the own readings; (d) the linear mixed model again.
   All four start from the same frozen networks, whose output is scaled to the place (one slope for changes inside people).
3. *Who teaches them:* the 399 development patients of step J together with the 50 volunteers, 449 people. This is more than the model got (50). All settings are chosen on these people by the SBP error on the schedule, with the grids of the
   worn sensor. As a second table each method is taught by the 50 volunteers alone, the same people as the model.
4. *What is calculated:* mean SBP error, one value per person, minus that of the model, with a 95% interval from 10,000 redraws of people; and the share of people who get more than 2 mmHg worse than with the last reading kept.
5. *What may be written:* everything goes into the paper, whatever comes out, marked as exploratory. "More accurate than every other method tested in intensive care" only if all intervals lie above 0. If a method has a lower error, with an
   interval below 0, the paper says that this method was more accurate. The registered answers do not change in any case.

## Other groups of volunteers (1 January 2027, 15:20 IST; script 81)

1. Twenty other random groups of 50 volunteers, one after the other (numpy, seeds 20270101 to 20270120). Question 1: drawn from the 2,632 judged patients; the first 50 take their places among the judged. Question 3: the same with the 617
   judged people. Question 2: 50 of the 197 development people with a stream; the start level comes from all 197, as before; the same 342 locked people are judged. The networks, the method and the code stay as they are.
2. Printed for every question: the lowest, middle and highest value of the error, of the gain over the opponents, and of the share of people who get worse; and in how many of the 20 draws the rule of the question holds at 98.333%.
   For question 3 also each training run alone.
3. Everything goes into the paper or its supplement, whatever comes out. The registered answers stay the answers. If the rule of a question fails in more than one of the 20 draws, the paper says in its main text and its discussion that the
   answer depends on the volunteers.

## The number of volunteers without an own reading (1 January 2027, 16:45 IST; script 84)

1. *At rest, two visits:* 50, 100, 200 and 300 of the 667 people teach, twenty random groups for each size (the groups of 50 are those of `81`); all others are judged. Error of the person's average SBP, model against the simple guess, both taught by the same
   volunteers. Everything else as in question 3.
2. *In daily life, before any own reading:* the 342 locked people of question 2; the twenty other groups of 50 development people of `81`, and all 197 together. The simple guess comes from all 197 and does not change.
3. *What may be written:* "fifty volunteers are too few, 200 are enough" only if with 200 volunteers and with 300 the interval of 98.333% lies below 0 in at least 18 of 20 groups. Otherwise the paper says that the gain is not stable with more volunteers either.
   The gain in daily life is called stable only if its interval lies below 0 in at least 18 of 20 groups. No further check on question 3 follows.

## Offset calibration in hospital, and changes inside a person (1 January 2027, 23:39 IST; script 86)

1. *Offset calibration:* the last own reading plus the change of the network's value since then; without a pulse the reading is kept. It needs no training and has no setting. On the worn sensor it was one of the registered supporting comparisons. Here: the 2,632 judged
   patients of question 1 and the 2,287 judged surgery patients, with the stored values of the network, the same own readings and the stored estimates of the model.
2. *Changes inside a person:* correlation of estimate and reading over the judged moments of a person (at least ten), averaged over people; model, best simple rule, last reading kept.
3. Nothing in the model and in the three answers changes. All numbers are reported, whatever they are. "More accurate than every other method tested in intensive care" is written only if offset calibration also lies above the model with its whole interval. A correlation that is not
   higher than that of the best simple rule is said as plainly as one that is.
