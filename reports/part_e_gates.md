# Part E - Quality Gates

- PASS: ETA MAE below 12 (value = 11.0)
- PASS: ETA R2 above 0 (value = 0.094)
- PASS: Cancel AUC above 0.60 (value = 0.646)
- PASS: Cancel Recall above 0.40 (value = 0.447)
- PASS: Cancel F1 above 0.15 (value = 0.179)
- PASS: Orders above 10000 (value = 12000)
- PASS: Cancel rate below 0.15 (value = 0.0653)
- PASS: Missing city = 0 (value = 0)

## Verdict
ALL GATES PASS - model ready to deploy

Neural model was rejected by these gates: AUC 0.550 and F1 0.128 fail.