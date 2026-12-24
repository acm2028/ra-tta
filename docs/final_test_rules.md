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

## Additions being rehearsed (24 December, fixed before the rehearsal ran)

Same code for the rehearsal (development patients) and the final test: `scripts/21_final_test.py`.

1. **Second architecture.** An inception network trained like the residual one, updated with the same settings, no new tuning. Question: is the
   harm specific to one network? It is not if question 1 also holds for it in test A.
2. **Fourth update method,** the simplest in use: only the statistics of the normalization layers are replaced (`bn`). Its weight (0.1, 0.3 or 1)
   is the one with the lowest SBP + DBP error on development patients, residual network, mean of the three seeds.
3. **One cuff reading as a check** (`gate`): an update is used only if it is closer to the reading than the frozen model, for SBP and DBP
   separately. It works if it harms fewer patients than always updating (paired 95% interval below 0) and its SBP + DBP error is not above the
   frozen model's (upper 95% limit at most 0). Margin 0 or 5 mmHg: the one that harms fewer patients with the primary updates, 0 if equal. It
   becomes question 4 of the final test only if it works for the primary update of test A in the rehearsal; otherwise it is reported as extra.
4. **Clinical meaning, descriptive:** the mean SBP error while the true SBP is below 90 or at least 140 mmHg, before and after updating.
