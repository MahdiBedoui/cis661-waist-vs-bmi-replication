"""
CIS 661 Group Project B: Python check of the original paper's split.

Nam & Lee (2026) used Python/scikit-learn with an 80/20 stratified split
(random_state = 42) and survey-weighted test AUROC. This script rebuilds their
logistic regression exactly that way, to test whether the gap between our R
results and the published AUROCs comes from the split and the evaluation choice.

Usage: put DEMO_J.xpt, BMX_J.xpt and DIQ_J.xpt (downloaded by CIS661_v2_run.R)
in the same folder as this script, then run:  python CIS661_python_check.py
Requires: pandas, numpy, scikit-learn
"""
import os
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda f: pd.read_sas(os.path.join(HERE, f), format="xport")

df = read("DEMO_J.xpt").merge(read("BMX_J.xpt"), on="SEQN").merge(read("DIQ_J.xpt"), on="SEQN")
df = df[df.RIDAGEYR >= 18]
df = df[df.BMXBMI.notna() & df.BMXWAIST.notna()]
df = df[df.DIQ010.isin([1, 2])]
y = (df.DIQ010 == 1).astype(int).to_numpy()
X = df[["RIDAGEYR", "BMXBMI", "BMXWAIST"]].to_numpy()
w = df.WTMEC2YR.to_numpy()
print(f"Cohort: n = {len(y)}, diabetes = {y.sum()} ({y.mean():.1%})")

# The original paper's split: stratified 80/20, random_state = 42
X_tr, X_te, y_tr, y_te, w_tr, w_te = train_test_split(
    X, y, w, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_tr)
model = LogisticRegression().fit(scaler.transform(X_tr), y_tr, sample_weight=w_tr)  # default C = 1
p = model.predict_proba(scaler.transform(X_te))[:, 1]
print(f"Paper's split, logistic regression:")
print(f"  unweighted test AUROC      = {roc_auc_score(y_te, p):.4f}")
print(f"  survey-weighted test AUROC = {roc_auc_score(y_te, p, sample_weight=w_te):.4f}"
      f"   (Nam & Lee 2026 report 0.8402)")

# Same pipeline over 100 other random splits, for comparison with our R analysis
res = []
for seed in range(1, 101):
    a, b, c, d, e, f = train_test_split(X, y, w, test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler().fit(a)
    m = LogisticRegression().fit(sc.transform(a), c, sample_weight=e)
    q = m.predict_proba(sc.transform(b))[:, 1]
    res.append(roc_auc_score(d, q, sample_weight=f))
res = np.array(res)
print(f"Weighted AUROC over 100 Python splits: mean {res.mean():.3f}, "
      f"middle 95% {np.quantile(res, .025):.3f}-{np.quantile(res, .975):.3f}, "
      f"share >= 0.8402: {(res >= 0.8402).mean():.2f}")
print(f"Python {'.'.join(map(str, __import__('sys').version_info[:3]))}, "
      f"scikit-learn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}")
