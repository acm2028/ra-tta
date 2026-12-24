# Results so far

As of 24 December 2026. **Development patients only**; the 240 surgery test patients have not been used.
Brackets are 95% intervals over patients. Changes are error after updating minus error of the frozen
model, in mmHg; negative is better. *Harmed / improved*: a patient's error changes by more than 2 mmHg in
SBP or DBP.

## Data (phase 1, 4a, test extension)

- PulseDB's VitalDB ids are VitalDB patients (98.1% agreement on age, sex, height and weight).
- Training: 1,300 MIMIC (ICU) and 1,143 VitalDB (surgery) patients. Development: 192 MIMIC patients and
  40 usable raw VitalDB cases. Test: 240 usable raw VitalDB cases out of 300.

## Does PAT follow SBP? (phases 2, 3) Yes, moderately

Median correlation between minute-to-minute PAT and SBP changes 0.40 (0.32 to 0.54), 34 of 40 patients;
heart rate alone 0.31 (0.22 to 0.38). Checkpoint 3 passed. RT and PW50 added nothing.

## Frozen models (phase 4b; chosen settings; three training seeds)

| Model | Scored on | SBP error (always guessing the median) | DBP error (median) | Follows changes within a patient? |
|---|---|---|---|---|
| Surgery | 40 surgery patients | 14.7, 14.3, 14.7 (17.3) | 9.3, 9.2, 9.2 (10.2) | yes |
| Surgery | 192 ICU patients | 19.1, 19.3, 19.0 (19.3) | 12.4, 12.1, 11.9 (10.6) | no |
| ICU | 192 ICU patients, also used for early stopping | 16.0, 15.2, 15.7 (18.8) | 9.5, 9.3, 9.4 (10.4) | no |
| ICU | 40 surgery patients | 19.7, 20.6, 18.1 (18.3) | 14.7, 15.9, 15.8 (10.4) | hardly |

The ICU model fails the usability rule in every seed. At the other hospital, neither model clearly beats
the median for SBP, and both are worse for DBP.

## Who gets worse after an update? (phase 5, S1b, seeds)

Best setting of each seed; seeds 0, 1, 2.

| Case | Method | harmed | improved | SBP change |
|---|---|---|---|---|
| ICU model, 40 surgery patients (S1a) | SSA, adapter (stage B) | 22, 30, 28% | 50, 60, 45% | -1.89, -1.99, -0.34 |
| | SSA, normalization layers (stage A) | 28, 28, 28% | 62, 68, 68% | -1.04, -2.03, -0.06 |
| | reconstruction | 5, 20, 20% | 28, 45, 38% | -0.49, -1.70, -0.94 |
| Surgery model, 192 ICU patients (S1b) | SSA, adapter | 0, 0, 1% | 0, 1, 2% | +0.01, +0.03, -0.05 |
| | SSA, normalization layers | 14, 15, 15% | 28, 30, 24% | -0.33, -0.23, -0.12 |
| | reconstruction | 7, 12, 8% | 21, 17, 10% | -0.21, -0.12, -0.20 |
| Surgery model, 40 surgery patients | SSA, adapter | 0, 0, 0% | 0, 0, 0% | 0.00, +0.01, 0.00 |
| | SSA, normalization layers | 12, 20, 18% | 18, 20, 20% | -0.08, -0.10, -0.18 |
| | reconstruction | 8, 0, 0% | 5, 2, 2% | +0.03, -0.02, -0.10 |

- In S1a the average improves while about one patient in four is harmed. The same 9 (stage B) or 11
  (stage A) patients are harmed in all three seeds, mostly those with the lowest BP.
- In S1b stage A harms mostly patients with high BP.
- What the harmed patients share is distance from the training hospital's average BP (AUROC 0.82 to 0.90
  for stage A). This idea came from these patients, so only unused patients can confirm it.
- **Not as predicted:** at its best setting stage B changes nothing in S1b, so the main hypothesis could
  not be tested there. With S1a's setting it harms 17, 48 and 12% of ICU patients.

## Can PAT find harmful updates? (phase 6) No

ICU model on surgery patients, stage B, 384 updates, 42 harmful, seed 0.

| Score | AUROC for a harmful update |
|---|---|
| PAT (primary) | 0.42 (0.28 to 0.56) |
| Dropout disagreement | 0.64 (0.49 to 0.75) |
| Source disagreement | 0.71 (0.54 to 0.83) |
| Anchor shift | 0.81 (0.74 to 0.86) |

The model-internal checks find large updates, not bad ones: among large updates none separates harm from
help. The harm is in the BP level, and PAT carries no level information.

## Limits

- 40 surgery development patients; the ICU model is weak.
- ICU patients are 300 separate 10-second segments, about 100 seconds apart, not a continuous recording.
- Settings were chosen with BP labels of development patients, which a label-free system would not have.
- All signals come from hospital monitors. Nothing here supports a claim about wearables.
