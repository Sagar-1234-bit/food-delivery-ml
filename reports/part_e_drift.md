# Part E - Data Drift Check

First half of orders vs second half. PSI below 0.1 = stable, 0.1 to 0.2 = watch, above 0.2 = drift.

- order_value_inr: old mean 1023.04, new mean 1013.72, PSI 0.0028 -> STABLE
- delivery_time_min: old mean 53.84, new mean 53.9, PSI 0.0034 -> STABLE
- distance_km: old mean 4.16, new mean 4.17, PSI 0.0022 -> STABLE

Cancel rate old 0.0678, new 0.0628

If drift is detected, the model must be retrained on recent data.