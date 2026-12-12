# Waist Circumference vs. BMI for Type 2 Diabetes: A Replication (CIS 661, Group B)

Replication of Nam & Lee (2026) using NHANES 2017-2018.

## Files
- `CIS661_v2_run.R`: full analysis. Downloads the NHANES files from the CDC,
  runs every analysis in the report, and saves the log, figures and
  100-split results. About 11 minutes.
- `CIS661_python_check.py`: rebuilds the original paper's Python split.
  Needs pandas, numpy and scikit-learn. Put the three .xpt files
  downloaded by the R script in the same folder, then run
  `python CIS661_python_check.py`.

## Authors
Mahdi Bedoui, Yassine Hakiri, Duc Phan, Maurice Ochieng, Pranavi Lokam
