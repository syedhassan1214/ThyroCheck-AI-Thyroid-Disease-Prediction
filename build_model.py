"""
Train the thyroid models exactly like the Colab notebook and export everything the
web dashboard needs (XGBoost trees, scaler, encoders, metrics, charts data) to JSON.

Usage:  python build_model.py data/thyroidDF.csv out/model.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

src, out = sys.argv[1], sys.argv[2]
raw = pd.read_csv(src)
df = raw.copy()

# ---------- dataset facts (before cleaning) ----------
missing_raw = {c: int(v) for c, v in raw.isna().sum().items() if v > 0}

# ---------- same preprocessing as the notebook ----------
df = df.drop(columns=["patient_id", "TBG"], errors="ignore")
for col in ["TSH", "T3", "TT4", "T4U", "FTI"]:
    df[col] = df[col].fillna(df[col].median())
df["sex"] = df["sex"].fillna(df["sex"].mode()[0])
medians = {c: float(df[c].median()) for c in ["age", "TSH", "T3", "TT4", "T4U", "FTI"]}

target_encoder = LabelEncoder()
df["target"] = target_encoder.fit_transform(df["target"].astype(str))
no_disease = int(target_encoder.transform(["-"])[0])

encoders = {}
for col in df.select_dtypes(include=["object", "string"]).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = {str(k): int(i) for i, k in enumerate(le.classes_)}

X = df.drop("target", axis=1)
y = (df["target"] != no_disease).astype(int)
columns = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, random_state=42),
}
metrics, rocs, cms, reports, xgb_test_prob = {}, {}, {}, {}, None
for name, m in models.items():
    m.fit(X_train_s, y_train)
    p = m.predict(X_test_s)
    pr = m.predict_proba(X_test_s)[:, 1]
    metrics[name] = dict(
        accuracy=round(accuracy_score(y_test, p), 4),
        precision=round(precision_score(y_test, p), 4),
        recall=round(recall_score(y_test, p), 4),
        f1=round(f1_score(y_test, p), 4),
        auc=round(roc_auc_score(y_test, pr), 4),
    )
    fpr, tpr, _ = roc_curve(y_test, pr)
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int))
    rocs[name] = [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in idx]
    cms[name] = confusion_matrix(y_test, p).tolist()
    rep = classification_report(y_test, p, output_dict=True)
    reports[name] = {k: {m: round(float(v), 4) for m, v in rep[k].items()} for k in ["0", "1", "macro avg", "weighted avg"]}
    if name == "XGBoost":
        xgb_test_prob = pr
    print(name, metrics[name])

cv = {}
for name in ["Random Forest", "XGBoost"]:
    s = cross_val_score(models[name].__class__(**models[name].get_params()), X_train_s, y_train, cv=5, scoring="f1")
    cv[name] = [round(float(v), 4) for v in s]
print("cv", cv)

# ---------- export the XGBoost trees ----------
xgb = models["XGBoost"]
booster = xgb.get_booster()
bj = json.loads(booster.save_raw("json"))
learner = bj["learner"]
base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
base_margin = float(np.log(base_score / (1 - base_score)))
trees = []
for t in learner["gradient_booster"]["model"]["trees"]:
    trees.append(dict(
        l=t["left_children"], r=t["right_children"], f=t["split_indices"],
        c=t["split_conditions"],
        w=[round(v, 7) for v in t["base_weights"]],
    ))

importance = sorted(zip(columns, xgb.feature_importances_.tolist()), key=lambda z: -z[1])

# quick self-check values for the JS port
check_rows = X_test.iloc[:25]
check = dict(rows=check_rows.values.tolist(),
             prob=[round(float(v), 6) for v in xgb.predict_proba(scaler.transform(check_rows))[:, 1]])

# ---------- dataset charts ----------
work = raw.copy()
work["has_disease"] = (work["target"].astype(str) != "-").astype(int)
bins = list(range(0, 101, 10))
ages = work[work["age"].between(1, 100)]
age_hist = {}
for k, lab in [(0, "healthy"), (1, "disease")]:
    h, _ = np.histogram(ages[ages.has_disease == k]["age"], bins=bins)
    age_hist[lab] = h.tolist()
sex_counts = {}
for s in ["F", "M"]:
    sub = work[work["sex"] == s]
    sex_counts[s] = dict(healthy=int((sub.has_disease == 0).sum()), disease=int((sub.has_disease == 1).sum()))
lab_by_class = {}
for c in ["TSH", "T3", "TT4", "T4U", "FTI"]:
    lab_by_class[c] = dict(healthy=round(float(work[work.has_disease == 0][c].median()), 3),
                           disease=round(float(work[work.has_disease == 1][c].median()), 3))

# ---------- extra insights for the dashboard ----------
CATS = [("Hyperthyroid", "ABCD"), ("Hypothyroid", "EFGH"), ("Binding protein", "IJ"), ("General health", "K"),
        ("Replacement therapy", "LMN"), ("Antithyroid treatment", "OPQ"), ("Miscellaneous", "RST")]
codes = raw["target"].astype(str)
categories = [[n, int(codes.map(lambda c: c != "-" and c[0] in letters).sum())] for n, letters in CATS]
categories.append(["No condition", int((codes == "-").sum())])
num = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
fstats = []
for c in num:
    col = raw[c]
    fstats.append(dict(name=c, missing=int(col.isna().sum()), mean=round(float(col.mean()), 3), std=round(float(col.std()), 3),
                       min=round(float(col.min()), 3), median=round(float(col.median()), 3), max=round(float(col.max()), 3)))
cd = df.copy(); cd["Disease"] = y.values
cd = cd[cd["age"] <= 100]
corr_cols = num + ["Disease"]
corr = cd[corr_cols].corr().round(3).values.tolist()
sample = raw.sample(8, random_state=3)[["age", "sex", "on_thyroxine", "TSH", "T3", "TT4", "T4U", "FTI", "referral_source", "target"]]
sample = sample.astype(object).where(pd.notna(sample), None).values.tolist()
total_cells = raw.shape[0] * raw.shape[1]
quality = dict(completeness=round(1 - raw.isna().sum().sum() / total_cells, 4),
               completeness_no_tbg=round(1 - raw.drop(columns=["TBG"]).isna().sum().sum() / (raw.shape[0] * (raw.shape[1] - 1)), 4),
               duplicates=int(raw.drop(columns=["patient_id"]).duplicated().sum()),
               age_outliers=int((raw["age"] > 100).sum()))
risk = dict(low=int((xgb_test_prob < 0.3).sum()), moderate=int(((xgb_test_prob >= 0.3) & (xgb_test_prob <= 0.7)).sum()),
            high=int((xgb_test_prob > 0.7).sum()), avg=round(float(xgb_test_prob.mean()), 4))
flag_rates = {}
for f in ["on_thyroxine", "query_hypothyroid", "query_hyperthyroid", "thyroid_surgery", "goitre", "pregnant", "sick", "I131_treatment"]:
    t = raw[f].astype(str) == "t"
    flag_rates[f] = dict(healthy=round(float(t[codes == "-"].mean()), 4), disease=round(float(t[codes != "-"].mean()), 4))

bundle = dict(
    reports=reports, categories=categories, fstats=fstats, corr=dict(cols=corr_cols, m=corr), sample=sample,
    quality=quality, risk=risk, flag_rates=flag_rates,
    columns=columns, encoders=encoders, medians=medians,
    scaler=dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist()),
    xgb=dict(base_margin=base_margin, trees=trees),
    metrics=metrics, roc=rocs, confusion=cms, cv=cv,
    importance=[[k, round(v, 5)] for k, v in importance],
    data=dict(rows=int(len(raw)), cols=int(raw.shape[1]), train=int(len(X_train)), test=int(len(X_test)),
              positive=int(y.sum()), negative=int((y == 0).sum()), missing=missing_raw,
              age_bins=[f"{b}-{b + 9}" for b in bins[:-1]], age_hist=age_hist, sex=sex_counts,
              lab_by_class=lab_by_class),
    check=check,
)
with open(out, "w") as f:
    json.dump(bundle, f, separators=(",", ":"))
print("saved", out, "trees", len(trees))
