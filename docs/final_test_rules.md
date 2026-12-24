# Final test: draft rules

**Draft of 24 December 2026, not agreed yet.** Nothing runs on the kept-apart patients before the student
and the supervisor agree. No remedy tried on development patients removed the harm (24 December), so none is added here.

| | Test A (main) | Test B |
|---|---|---|
| Model | ICU model, seeds 0, 1, 2 | surgery model, seeds 0, 1, 2 |
| Patients | 240 surgery test patients (split c6a9016f) | the 1,300 MIMIC training patients, never seen by the surgery model |
| Method | SSA on the adapter: lr 0.0003, 30 steps, variance share 0.99 | SSA on normalization layers: lr 0.0003, 1 step, variance share 0.95 |

*Harmed:* the patient's error change, averaged over the three seeds, is above 2 mmHg in SBP or DBP.

| Question | Confirmed if |
|---|---|
| Are patients harmed? | exact 95% lower limit of the harmed share above 10% (at least 34 of 240, or 153 of 1,300) |
| Does the average hide it? | mean SBP and DBP errors rise by less than 1 mmHg, upper 95% limit included |
| Is it the patients far from the average? | AUROC of the distance from the source mean for SBP harm, lower 95% limit above 0.5 |

Test B counts only if the first question holds in test A. There is one run, nothing changes after it starts,
and every result is reported. Everything else is reported as extra, not as confirmation.
