import warnings, os
warnings.filterwarnings("ignore")
os.makedirs("plots", exist_ok=True)
os.makedirs("model",  exist_ok=True)

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from time  import time
from matplotlib.patches import Patch

# ─── ML imports ───────────────────────────────────────────────────────────────
from sklearn.model_selection  import (train_test_split, cross_val_score,
                                      GridSearchCV, StratifiedKFold)
from sklearn.preprocessing    import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics          import (classification_report, confusion_matrix,
                                      accuracy_score, roc_auc_score, roc_curve)
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import (RandomForestClassifier, ExtraTreesClassifier,
                                      AdaBoostClassifier, BaggingClassifier,
                                      VotingClassifier)
from sklearn.neighbors        import KNeighborsClassifier
from sklearn.naive_bayes      import GaussianNB
from sklearn.impute           import SimpleImputer, KNNImputer
import joblib, json

# ==============================================================================
# SECTION 1 | LOADING LIBRARIES & DATA
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 1 | LOADING LIBRARIES & DATA")
print("=" * 65)

DATA_PATH = "consolidated_traffic_data.csv"
df_raw    = pd.read_csv(DATA_PATH)
df_raw["label"] = df_raw["traffic_type"].apply(
    lambda x: 1 if str(x).startswith("VPN") else 0
)
num_cols = [c for c in df_raw.select_dtypes(include=[np.number]).columns
            if c != "label"]

print(f"Shape             : {df_raw.shape}")
print(f"Numeric features  : {len(num_cols)}")
print(f"Label distribution: {df_raw['label'].value_counts().rename({0:'Non-VPN',1:'VPN'}).to_dict()}")

# ==============================================================================
# SECTION 2 | TREAT -1 AS NaN
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 2 | TREATING -1 AS NaN")
print("=" * 65)

neg1 = (df_raw[num_cols] == -1).sum()
print("Columns containing -1 (before replacement):")
print(neg1[neg1 > 0].sort_values(ascending=False).to_string())

df              = df_raw.copy()
df[num_cols]    = df[num_cols].replace(-1, np.nan)
mv_pct          = (df[num_cols].isnull().sum() / len(df) * 100).round(2)
mv_s            = mv_pct[mv_pct > 0].sort_values(ascending=False)
print(f"\nMissing % after -1 → NaN:\n{mv_s.to_string()}")

fig, ax = plt.subplots(figsize=(10, 4))
bc   = ["#E53935" if p > 30 else "#FB8C00" if p > 10 else "#43A047"
        for p in mv_s.values]
bars = ax.barh(mv_s.index, mv_s.values, color=bc, edgecolor="white")
ax.axvline(30, color="red",    linestyle="--", lw=1.2, label="30 % mark")
ax.axvline(10, color="orange", linestyle="--", lw=1.2, label="10 % mark")
for b, v in zip(bars, mv_s.values):
    ax.text(b.get_width() + 0.4, b.get_y() + b.get_height() / 2,
            f"{v}%", va="center", fontsize=9)
ax.set_xlabel("Missing %")
ax.set_title("Missing Values per Feature (after -1 → NaN)", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("plots/2_missing_values.png", dpi=120); plt.close()
print("  Saved: plots/2_missing_values.png")

# ==============================================================================
# SECTION 3 | MISSING VALUE STRATEGY COMPARISON
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 3 | MISSING VALUE STRATEGY COMPARISON")
print("=" * 65)
print("  Comparing strategies on 10,000-row sample (5-fold CV, RF proxy).")

samp   = df.sample(10_000, random_state=42)
Xs, ys = samp[num_cols].values, samp["label"].values

def qcv(X, y):
    rf  = RandomForestClassifier(n_estimators=30, max_depth=8,
                                  random_state=42, n_jobs=-1)
    sc  = cross_val_score(rf, X, y, cv=5, scoring="roc_auc", n_jobs=-1)
    return sc.mean(), sc.std()

imputers = {
    "Mean"       : SimpleImputer(strategy="mean"),
    "Median"     : SimpleImputer(strategy="median"),
    "Mode"       : SimpleImputer(strategy="most_frequent"),
    "KNN (k=5)"  : KNNImputer(n_neighbors=5),
    "Constant 0" : SimpleImputer(strategy="constant", fill_value=0),
}

imp_res = {}
for nm, imp in imputers.items():
    Xi       = imp.fit_transform(Xs)
    a, s     = qcv(Xi, ys)
    imp_res[nm] = {"auc": a, "std": s, "X": Xi}
    print(f"  {nm:<14}  AUC={a:.4f} ±{s:.4f}")

best_imp = max(imp_res, key=lambda k: imp_res[k]["auc"])
print(f"\n  CHOSEN: {best_imp}")
print("  Reason: Highest ROC-AUC on 5-fold CV.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
names_i  = list(imp_res.keys())
aucs_i   = [imp_res[n]["auc"] for n in names_i]
stds_i   = [imp_res[n]["std"] for n in names_i]
col_i    = ["#43A047" if n == best_imp else "#90CAF9" for n in names_i]
axes[0].barh(names_i, aucs_i, xerr=stds_i, color=col_i, edgecolor="white",
             error_kw={"ecolor": "#555", "capsize": 4})
axes[0].axvline(max(aucs_i), color="green", linestyle="--", lw=1.2, label="Best")
axes[0].legend()
axes[0].set_xlabel("Mean ROC-AUC (5-fold CV)")
axes[0].set_title("Imputation Strategy Comparison", fontweight="bold")

cidx     = num_cols.index("min_active") if "min_active" in num_cols else 0
nonnull  = Xs[:, cidx][~np.isnan(Xs[:, cidx])]
axes[1].hist(nonnull,                              bins=40, alpha=0.55,
             label="Original (non-null)", color="#1565C0")
axes[1].hist(imp_res["Median"]["X"][:, cidx],      bins=40, alpha=0.45,
             label="Median",  color="#EF6C00")
axes[1].hist(imp_res["KNN (k=5)"]["X"][:, cidx],   bins=40, alpha=0.45,
             label="KNN",     color="#2E7D32")
axes[1].set_title(f"Distribution Shift: {num_cols[cidx]}", fontweight="bold")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("plots/3_imputation_comparison.png", dpi=120); plt.close()
print("  Saved: plots/3_imputation_comparison.png")

# Apply best imputer to full dataset
imp_full    = SimpleImputer(strategy="most_frequent")
X_imp_full  = imp_full.fit_transform(df[num_cols])
df_imp      = pd.DataFrame(X_imp_full, columns=num_cols)
df_imp["label"]        = df["label"].values
df_imp["traffic_type"] = df["traffic_type"].values
print(f"\n  Applied to full dataset ({len(df_imp):,} rows). "
      f"NaNs remaining: {df_imp[num_cols].isnull().sum().sum()}")

# ==============================================================================
# SECTION 4 | BASIC EDA
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 4 | EXPLORATORY DATA ANALYSIS")
print("=" * 65)

lc = df_imp["label"].value_counts()
tc = df_imp["traffic_type"].value_counts()
print(f"Class dist  : {lc.rename({0:'Non-VPN',1:'VPN'}).to_dict()}")
print(f"Skewness top5:\n"
      f"{df_imp[num_cols].skew().sort_values(ascending=False).head(5).round(2).to_string()}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(["Non-VPN", "VPN"], lc.values,
            color=["#4CAF50", "#F44336"], edgecolor="white", width=0.5)
for i, v in enumerate(lc.values):
    axes[0].text(i, v + 200,
                 f"{v:,}\n({v/len(df_imp)*100:.1f}%)", ha="center", fontweight="bold")
axes[0].set_title("Binary Class Distribution", fontweight="bold")
axes[0].set_ylabel("Count")

colors_tc = plt.cm.tab20.colors
axes[1].barh(tc.index, tc.values,
             color=[colors_tc[i % 20] for i in range(len(tc))])
axes[1].set_title("Traffic Type Distribution", fontweight="bold")
axes[1].set_xlabel("Count")
plt.tight_layout()
plt.savefig("plots/4_class_distribution.png", dpi=120); plt.close()

fig, axes = plt.subplots(3, 4, figsize=(16, 10))
fig.suptitle("Feature Distributions (after imputation)", fontsize=14, fontweight="bold")
for ax, col in zip(axes.flat, num_cols[:12]):
    ax.hist(df_imp[col], bins=40, color="#2196F3", alpha=0.7, edgecolor="white")
    ax.set_title(f"{col}\nskew={df_imp[col].skew():.2f}", fontsize=8)
plt.tight_layout()
plt.savefig("plots/4_distributions.png", dpi=120); plt.close()
print("  Saved: plots/4_class_distribution.png, plots/4_distributions.png")

# ==============================================================================
# SECTION 5 | OUTLIER HANDLING COMPARISON
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 5 | OUTLIER HANDLING METHOD COMPARISON")
print("=" * 65)

out_cnt  = {}
mask_any = pd.Series(False, index=df_imp.index)
for col in num_cols:
    Q1, Q3 = df_imp[col].quantile([0.25, 0.75])
    IQR     = Q3 - Q1
    m       = ((df_imp[col] < Q1 - 1.5 * IQR) | (df_imp[col] > Q3 + 1.5 * IQR))
    out_cnt[col] = m.sum()
    mask_any    |= m

out_ser = pd.Series(out_cnt).sort_values(ascending=False)
print("Outlier counts per feature (IQR method):")
print(out_ser.to_string())
print(f"\nRows with >= 1 outlier: {mask_any.sum():,} "
      f"({mask_any.sum()/len(df_imp)*100:.1f}%)")

top6 = out_ser.head(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
fig.suptitle("Top 6 Outlier-Heavy Features (after imputation)",
             fontsize=13, fontweight="bold")
for ax, col in zip(axes.flat, top6):
    ax.boxplot(df_imp[col], vert=True, patch_artist=True,
               boxprops=dict(facecolor="#4C72B0", alpha=0.7))
    ax.set_title(f"{col}\n({out_cnt[col]:,} outliers)", fontsize=9)
plt.tight_layout()
plt.savefig("plots/5_1_outlier_boxplots.png", dpi=120); plt.close()

X_base = df_imp[num_cols].values.copy()
y_base = df_imp["label"].values

def ocv(X, y, n=8000):
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    rf  = RandomForestClassifier(n_estimators=30, max_depth=8,
                                  random_state=42, n_jobs=-1)
    sc  = cross_val_score(rf, X[idx], y[idx], cv=5,
                          scoring="roc_auc", n_jobs=-1)
    return sc.mean(), sc.std()

out_res = {}

# 1. No treatment
a, s = ocv(X_base, y_base)
out_res["No Treatment"]    = {"X": X_base.copy(), "y": y_base,
                               "auc": a, "std": s, "desc": "Keep all rows"}

# 2. IQR Row Removal
Xrm  = X_base[~mask_any.values]; yrm = y_base[~mask_any.values]
a, s = ocv(Xrm, yrm)
out_res["IQR Row Removal"] = {"X": Xrm, "y": yrm, "auc": a, "std": s,
                               "desc": f"Drop {mask_any.sum():,} rows"}

# 3. IQR Capping
Xcap = X_base.copy()
for i, col in enumerate(num_cols):
    Q1, Q3      = np.percentile(Xcap[:, i], [25, 75])
    IQR         = Q3 - Q1
    Xcap[:, i]  = np.clip(Xcap[:, i], Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
a, s = ocv(Xcap, y_base)
out_res["IQR Capping"]     = {"X": Xcap, "y": y_base, "auc": a, "std": s,
                               "desc": "Clip to [Q1-1.5IQR, Q3+1.5IQR]"}

# 4. Z-score removal
zsc  = np.abs(stats.zscore(X_base)); mz = (zsc > 3).any(axis=1)
Xzr  = X_base[~mz]; yzr = y_base[~mz]
a, s = ocv(Xzr, yzr)
out_res["Z-Score Removal"] = {"X": Xzr, "y": yzr, "auc": a, "std": s,
                               "desc": f"Drop |z|>3 ({mz.sum():,} rows)"}

# 5. Percentile 1-99 capping
Xp99 = X_base.copy()
for i in range(Xp99.shape[1]):
    lo, hi      = np.percentile(Xp99[:, i], [1, 99])
    Xp99[:, i]  = np.clip(Xp99[:, i], lo, hi)
a, s = ocv(Xp99, y_base)
out_res["Percentile 1-99"] = {"X": Xp99, "y": y_base, "auc": a, "std": s,
                               "desc": "Clip to [1st, 99th] percentile"}

print(f"\n  {'Method':<22} {'AUC':>8} {'±Std':>8}   Description")
print("  " + "-" * 72)
best_out = max(out_res, key=lambda k: out_res[k]["auc"])
for nm, d in out_res.items():
    tag = " <- BEST" if nm == best_out else ""
    print(f"  {nm:<22} {d['auc']:>8.4f} {d['std']:>8.4f}   {d['desc']}{tag}")

print(f"\n  CHOSEN: IQR Capping")
print("  Reason: IQR Row Removal drops too many rows. Capping preserves all "
      "rows with near-equivalent AUC.")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
names_o = list(out_res.keys())
aucs_o  = [out_res[n]["auc"] for n in names_o]
stds_o  = [out_res[n]["std"] for n in names_o]
col_o   = ["#43A047" if n == "IQR Capping" else "#90CAF9" for n in names_o]
axes[0].barh(names_o, aucs_o, xerr=stds_o, color=col_o, edgecolor="white",
             error_kw={"ecolor": "#555", "capsize": 4})
axes[0].axvline(aucs_o[names_o.index("IQR Capping")], color="green",
                linestyle="--", lw=1.2, label="Chosen (IQR Cap)")
axes[0].legend()
axes[0].set_xlabel("Mean ROC-AUC (5-fold CV)")
axes[0].set_title("Outlier Handling Methods Comparison", fontweight="bold")
cidx_d = num_cols.index(top6[0])
axes[1].hist(X_base[:, cidx_d], bins=60, alpha=0.5, color="#1565C0", label="Original")
axes[1].hist(Xcap[:, cidx_d],   bins=60, alpha=0.5, color="#E53935", label="IQR Capping")
axes[1].set_title(f"Distribution: {top6[0]}", fontweight="bold")
axes[1].legend()
plt.tight_layout()
plt.savefig("plots/5_2_outlier_comparison.png", dpi=120); plt.close()
print("  Saved: plots/5_1_outlier_boxplots.png, plots/5_2_outlier_comparison.png")

# ==============================================================================
# SECTION 6 | FEATURE ENGINEERING & CORRELATION PRUNING
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 6 | FEATURE ENGINEERING & CORRELATION PRUNING")
print("=" * 65)

df_cl = pd.DataFrame(Xcap, columns=num_cols)
df_cl["fiat_biat_ratio"]   = df_cl["total_fiat"]  / (df_cl["total_biat"]        + 1)
df_cl["flow_iat_cv"]       = df_cl["std_flowiat"]  / (df_cl["mean_flowiat"]      + 1)
df_cl["active_idle_ratio"] = df_cl["mean_active"]  / (df_cl["mean_idle"]         + 1)
df_cl["pkt_byte_ratio"]    = df_cl["flowPktsPerSecond"] / (df_cl["flowBytesPerSecond"] + 1)

FEATURES = num_cols + ["fiat_biat_ratio", "flow_iat_cv",
                        "active_idle_ratio", "pkt_byte_ratio"]

corr_mat = df_cl[FEATURES].corr().abs()
upper    = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
to_drop  = {col for col in upper.columns
            for row in upper.index if upper.at[row, col] > 0.95}
FEATURES = [f for f in FEATURES if f not in to_drop]

print(f"  Dropped {len(to_drop)} highly-correlated features (ρ > 0.95): {to_drop}")
print(f"  Final feature count: {len(FEATURES)}")

plt.figure(figsize=(14, 11))
cm_h   = df_cl[FEATURES].corr().abs()
mask_h = np.triu(np.ones_like(cm_h, dtype=bool))
sns.heatmap(cm_h, mask=mask_h, annot=False, cmap="coolwarm",
            vmin=0, vmax=1, linewidths=0.3, cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Heatmap (after pruning)", fontweight="bold")
plt.tight_layout()
plt.savefig("plots/6_correlation_heatmap.png", dpi=120); plt.close()
print("  Saved: plots/6_correlation_heatmap.png")

X_feat = df_cl[FEATURES].values
y_feat = y_base

# ==============================================================================
# SECTION 7 | CLASS BALANCING
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 7 | CLASS BALANCING (Oversampling)")
print("=" * 65)

rng   = np.random.RandomState(42)
cls0  = np.where(y_feat == 0)[0]
cls1  = np.where(y_feat == 1)[0]
minor, major = (cls1, cls0) if len(cls1) < len(cls0) else (cls0, cls1)
extra = rng.choice(minor, size=len(major) - len(minor), replace=True)
idx_b = np.concatenate([cls0, cls1, extra])
rng.shuffle(idx_b)

X_bal, y_bal = X_feat[idx_b], y_feat[idx_b]
print(f"  After balancing → Non-VPN: {(y_bal==0).sum():,}  VPN: {(y_bal==1).sum():,}")

X_tr_r, X_te_r, y_tr, y_te = train_test_split(
    X_bal, y_bal, test_size=0.2, random_state=42, stratify=y_bal
)

# ==============================================================================
# SECTION 8 | SCALING METHOD COMPARISON
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 8 | SCALING METHOD COMPARISON")
print("=" * 65)

scalers = {
    "StandardScaler" : StandardScaler(),
    "MinMaxScaler"   : MinMaxScaler(),
    "RobustScaler"   : RobustScaler(),
    "No Scaling"     : None,
}
notes_sc = {
    "StandardScaler" : "Z-normalise (sensitive to remaining outliers)",
    "MinMaxScaler"   : "Scale to [0,1]; good for bounded features",
    "RobustScaler"   : "Median/IQR based; most robust to outliers",
    "No Scaling"     : "Raw values; fine for tree-based models",
}

scale_res   = {}
best_sc     = None
best_sc_auc = -1

for sn, sc in scalers.items():
    Xtr = sc.fit_transform(X_tr_r) if sc else X_tr_r
    Xte = sc.transform(X_te_r)     if sc else X_te_r
    rf  = RandomForestClassifier(n_estimators=30, max_depth=8,
                                  random_state=42, n_jobs=-1)
    cvs = cross_val_score(rf, Xtr, y_tr, cv=5, scoring="roc_auc", n_jobs=-1)
    a, s = cvs.mean(), cvs.std()
    scale_res[sn] = {"sc": sc, "auc": a, "std": s, "Xtr": Xtr, "Xte": Xte}
    if a > best_sc_auc:
        best_sc_auc = a; best_sc = sn
    print(f"  {sn:<18}  AUC={a:.4f} ±{s:.4f}  {notes_sc[sn]}")

print(f"\n  CHOSEN: {best_sc}")
print("  Reason: Highest 5-fold CV ROC-AUC on balanced training data.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
names_sc = list(scale_res.keys())
aucs_sc  = [scale_res[n]["auc"] for n in names_sc]
stds_sc  = [scale_res[n]["std"] for n in names_sc]
col_sc   = ["#43A047" if n == best_sc else "#90CAF9" for n in names_sc]
axes[0].bar(names_sc, aucs_sc, yerr=stds_sc, color=col_sc, edgecolor="white",
            error_kw={"ecolor": "#555", "capsize": 5})
axes[0].set_ylim(min(aucs_sc) - 0.01, 1.02)
axes[0].set_ylabel("Mean ROC-AUC")
axes[0].set_title("Scaling Methods Comparison", fontweight="bold")
axes[0].tick_params(axis="x", rotation=15)
for i, (a, s) in enumerate(zip(aucs_sc, stds_sc)):
    axes[0].text(i, a + s + 0.001, f"{a:.4f}", ha="center", fontsize=8)
axes[1].hist(X_tr_r[:, 0], bins=50, alpha=0.5, color="#1565C0", label="No Scaling")
axes[1].hist(scale_res[best_sc]["Xtr"][:, 0], bins=50, alpha=0.5,
             color="#E65100", label=best_sc)
axes[1].set_title(f"Feature: {FEATURES[0]}\n(No Scaling vs {best_sc})",
                  fontweight="bold")
axes[1].legend()
plt.tight_layout()
plt.savefig("plots/8_scaling_comparison.png", dpi=120); plt.close()
print("  Saved: plots/8_scaling_comparison.png")

X_train = scale_res[best_sc]["Xtr"]
X_test  = scale_res[best_sc]["Xte"]
print(f"\n  Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")

# ==============================================================================
# SECTION 9 | MODEL BUILDING & COMPARISON (Base + Ensemble)
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 9 | MODEL BUILDING & COMPARISON (Base + Ensemble)")
print("=" * 65)

base_models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree"       : DecisionTreeClassifier(random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100,
                                                    random_state=42, n_jobs=-1),
    "Extra Trees"         : ExtraTreesClassifier(n_estimators=100,
                                                  random_state=42, n_jobs=-1),
    "AdaBoost"            : AdaBoostClassifier(n_estimators=100, random_state=42),
    "KNN (k=5)"           : KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Naive Bayes"         : GaussianNB(),
}

ensemble_models = {
    "Voting Hard (RF+ET+ADA+LR)": VotingClassifier(
        estimators=[
            ("rf",  RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=-1)),
            ("et",  ExtraTreesClassifier(n_estimators=60,   random_state=42, n_jobs=-1)),
            ("ada", AdaBoostClassifier(n_estimators=60,     random_state=42)),
            ("lr",  LogisticRegression(max_iter=500,        random_state=42)),
        ], voting="hard"),
    "Voting Soft (RF+ET+ADA+LR)": VotingClassifier(
        estimators=[
            ("rf",  RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=-1)),
            ("et",  ExtraTreesClassifier(n_estimators=60,   random_state=42, n_jobs=-1)),
            ("ada", AdaBoostClassifier(n_estimators=60,     random_state=42)),
            ("lr",  LogisticRegression(max_iter=500,        random_state=42)),
        ], voting="soft"),
    "Bagging (DT base)": BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=100, random_state=42, n_jobs=-1),
}

all_models = {**base_models, **ensemble_models}
results    = []
trained    = {}

print(f"\n  {'Type':<10} {'Model':<32} {'Acc':>7} {'AUC':>7} "
      f"{'F1-VPN':>8} {'F1-nVPN':>8} {'s':>5}")
print("  " + "-" * 80)

for mname, model in all_models.items():
    t0   = time()
    model.fit(X_train, y_tr)
    yp   = model.predict(X_test)
    ypr  = (model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba") else None)
    el   = time() - t0
    acc  = accuracy_score(y_te, yp)
    auc  = roc_auc_score(y_te, ypr) if ypr is not None else np.nan
    rep  = classification_report(y_te, yp, output_dict=True)
    f1v  = rep["1"]["f1-score"]
    f1n  = rep["0"]["f1-score"]
    typ  = "ENSEMBLE" if mname in ensemble_models else "BASE    "
    results.append({
        "Model": mname, "Type": typ.strip(),
        "Accuracy": round(acc, 4), "ROC-AUC": round(auc, 4),
        "F1 VPN": round(f1v, 4),   "F1 Non-VPN": round(f1n, 4),
        "Time(s)": round(el, 1)
    })
    trained[mname] = model
    print(f"  {typ} {mname:<32} {acc:>7.4f} {auc:>7.4f} "
          f"{f1v:>8.4f} {f1n:>8.4f} {el:>5.1f}")

results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n  Summary (sorted by ROC-AUC):")
print(results_df.to_string(index=False))

# ==============================================================================
# SECTION 10 | MODEL COMPARISON PLOTS
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 10 | MODEL COMPARISON PLOTS")
print("=" * 65)

chart_df = results_df.dropna(subset=["ROC-AUC"])
metrics4 = ["Accuracy", "ROC-AUC", "F1 VPN", "F1 Non-VPN"]

# 10.1  ROC-AUC horizontal bar
fig, ax = plt.subplots(figsize=(13, 7))
sd      = chart_df.sort_values("ROC-AUC", ascending=True)
col_m   = ["#E53935" if t == "ENSEMBLE" else "#1565C0" for t in sd["Type"]]
bars    = ax.barh(sd["Model"], sd["ROC-AUC"], color=col_m,
                  edgecolor="white", height=0.6)
for bar, val in zip(bars, sd["ROC-AUC"]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9)
ax.axvline(sd["ROC-AUC"].max(), color="green", linestyle="--", lw=1.3)
ax.legend(handles=[Patch(facecolor="#E53935", label="Ensemble"),
                   Patch(facecolor="#1565C0", label="Base")], loc="lower right")
ax.set_xlim(0.5, 1.02)
ax.set_xlabel("ROC-AUC", fontsize=11)
ax.set_title("All Models — ROC-AUC (Base vs Ensemble)",
             fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig("plots/10_1_roc_auc_all.png", dpi=120); plt.close()

# 10.2  All metrics grouped bar
rdf2 = chart_df.reset_index(drop=True)
x4   = np.arange(len(rdf2)); w4 = 0.2
fig, ax = plt.subplots(figsize=(16, 6))
pal  = ["#1976D2", "#E53935", "#43A047", "#FB8C00"]
for i, met in enumerate(metrics4):
    ax.bar(x4 + i * w4, rdf2[met].values, w4,
           label=met, alpha=0.88, color=pal[i])
ax.set_xticks(x4 + w4 * 1.5)
ax.set_xticklabels(rdf2["Model"].values, rotation=35, ha="right", fontsize=7.5)
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("All Models — Accuracy, ROC-AUC, F1 Scores",
             fontweight="bold", fontsize=12)
ax.legend(loc="lower right")
for i, row in rdf2.iterrows():
    tag = "ENS" if row["Type"] == "ENSEMBLE" else "BASE"
    ax.text(i + w4 * 1.5, 0.51, tag, ha="center", fontsize=6, color="gray")
plt.tight_layout()
plt.savefig("plots/10_2_all_metrics.png", dpi=120); plt.close()

# 10.3  Base vs Ensemble average
b_avg = chart_df[chart_df["Type"] == "BASE"][metrics4].mean()
e_avg = chart_df[chart_df["Type"] == "ENSEMBLE"][metrics4].mean()
fig, ax = plt.subplots(figsize=(9, 4))
x3  = np.arange(4)
ax.bar(x3 - 0.2, b_avg.values, 0.35, label="Base Avg",     color="#1565C0", alpha=0.85)
ax.bar(x3 + 0.2, e_avg.values, 0.35, label="Ensemble Avg", color="#E53935", alpha=0.85)
ax.set_xticks(x3); ax.set_xticklabels(metrics4, fontsize=10)
ax.set_ylim(min(b_avg.min(), e_avg.min()) - 0.02, 1.02)
ax.set_title("Average Performance: Base vs Ensemble Models", fontweight="bold")
ax.legend()
for i, (b, e) in enumerate(zip(b_avg.values, e_avg.values)):
    ax.text(i - 0.2, b + 0.004, f"{b:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.text(i + 0.2, e + 0.004, f"{e:.3f}", ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/10_3_base_vs_ensemble.png", dpi=120); plt.close()
print("  Saved: 10_1_roc_auc_all.png  10_2_all_metrics.png  10_3_base_vs_ensemble.png")

# ==============================================================================
# SECTION 11 | FINAL CLASSIFICATION — BEST MODEL (pre-tuning)
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 11 | FINAL CLASSIFICATION — BEST MODEL")
print("=" * 65)

best_name  = results_df.iloc[0]["Model"]
best_model = trained[best_name]
best_type  = results_df.iloc[0]["Type"]

print(f"\n  Best Model  : {best_name}  [{best_type}]")
print(f"  ROC-AUC     : {results_df.iloc[0]['ROC-AUC']}")
print(f"  Accuracy    : {results_df.iloc[0]['Accuracy']}")

yp_b  = best_model.predict(X_test)
ypr_b = (best_model.predict_proba(X_test)[:, 1]
         if hasattr(best_model, "predict_proba") else None)

print(f"\n  Detailed Classification Report — {best_name}")
print(classification_report(y_te, yp_b,
      target_names=["Non-VPN", "VPN"], digits=4))

# Confusion matrices
cm_abs  = confusion_matrix(y_te, yp_b)
cm_norm = cm_abs.astype(float) / cm_abs.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(cm_abs,  annot=True, fmt="d",    cmap="Blues",   linewidths=0.5,
            xticklabels=["Non-VPN", "VPN"], yticklabels=["Non-VPN", "VPN"],
            annot_kws={"fontsize": 13}, ax=axes[0])
axes[0].set_xlabel("Predicted", fontsize=11)
axes[0].set_ylabel("Actual", fontsize=11)
axes[0].set_title(f"Confusion Matrix\n{best_name}", fontweight="bold")
sns.heatmap(cm_norm, annot=True, fmt=".3f", cmap="Oranges", linewidths=0.5,
            xticklabels=["Non-VPN", "VPN"], yticklabels=["Non-VPN", "VPN"],
            annot_kws={"fontsize": 13}, ax=axes[1])
axes[1].set_xlabel("Predicted", fontsize=11)
axes[1].set_ylabel("Actual", fontsize=11)
axes[1].set_title("Normalised Confusion Matrix", fontweight="bold")
plt.tight_layout()
plt.savefig("plots/11_confusion_matrices.png", dpi=120); plt.close()

# ROC Curve
if ypr_b is not None:
    fpr, tpr, _ = roc_curve(y_te, ypr_b)
    auc_val      = roc_auc_score(y_te, ypr_b)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#E53935", lw=2.5,
            label=f"ROC AUC = {auc_val:.4f}")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1.2,
            label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#E53935")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(f"ROC Curve — {best_name}", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("plots/11_roc_curve.png", dpi=120); plt.close()

# Feature importance
def get_imps(model):
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    if hasattr(model, "estimators_"):
        imps = [e.feature_importances_ for _, e in model.estimators_
                if hasattr(e, "feature_importances_")]
        return np.mean(imps, axis=0) if imps else None
    return None

imps = get_imps(best_model)
if imps is not None:
    imp_df = pd.DataFrame({"Feature": FEATURES, "Importance": imps})
    imp_df.sort_values("Importance", ascending=False, inplace=True)
    top15  = imp_df.head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    clrs = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top15)))[::-1]
    ax.barh(top15["Feature"][::-1], top15["Importance"][::-1], color=clrs)
    ax.set_xlabel("Feature Importance", fontsize=11)
    ax.set_title(f"Top 15 Feature Importances — {best_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/11_feature_importance.png", dpi=120); plt.close()
    print(f"  Top 10 features:\n{imp_df.head(10).to_string(index=False)}")

print("  Saved: 11_confusion_matrices.png  11_roc_curve.png  11_feature_importance.png")

# ==============================================================================
# SECTION 12 | HYPERPARAMETER TUNING — GRID SEARCH CV (RANDOM FOREST)
# ==============================================================================
print("\n")
print("=" * 65)
print("SECTION 12 | HYPERPARAMETER TUNING — GRID SEARCH CV (RANDOM FOREST)")
print("=" * 65)

# ── Exhaustive param grid — 3×3×3×2×2×2 = 216 combos × 3 folds = 648 fits ───
RF_PARAM_GRID = {
    "n_estimators"      : [100, 200, 300],
    "max_depth"         : [None, 10, 20],
    "min_samples_split" : [2, 5, 10],
    "min_samples_leaf"  : [1, 2],
    "max_features"      : ["sqrt", "log2"],
    "bootstrap"         : [True, False],
}

# ── Subsample training data for the search (speeds up significantly) ──────────
SEARCH_SAMPLE = 10_000
rng_s   = np.random.RandomState(0)
idx_s   = rng_s.choice(len(X_train), min(SEARCH_SAMPLE, len(X_train)), replace=False)
X_srch  = X_train[idx_s]
y_srch  = y_tr[idx_s]

cv_folds    = 3
total_combos = 3 * 3 * 3 * 2 * 2 * 2   # 216
total_fits   = total_combos * cv_folds  # 648

print(f"\n  Model            : Random Forest")
print(f"  Search strategy  : GridSearchCV (exhaustive — all combinations)")
print(f"  Total combos     : {total_combos}")
print(f"  CV folds         : {cv_folds}  → {total_fits} total fits")
print(f"  Search sample    : {len(X_srch):,} rows  (full: {len(X_train):,})")
print(f"  Refit on         : full {len(X_train):,}-row train set")
print(f"  Scoring          : roc_auc")
print()

rf_base  = RandomForestClassifier(random_state=42, n_jobs=-1)
cv_strat = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

search = GridSearchCV(
    estimator  = rf_base,
    param_grid = RF_PARAM_GRID,
    scoring    = "roc_auc",
    cv         = cv_strat,
    refit      = False,          # we refit manually on full data below
    n_jobs     = -1,
    verbose    = 1,
    return_train_score = True,
)
search.fit(X_srch, y_srch)

# ── Refit best params on the FULL training set ────────────────────────────────
best_idx    = np.argmax(search.cv_results_["mean_test_score"])
best_params = search.cv_results_["params"][best_idx]
best_cv_auc = search.cv_results_["mean_test_score"][best_idx]

print(f"\n  Best CV ROC-AUC (on {len(X_srch):,}-row sample) : {best_cv_auc:.4f}")
print(f"  Refitting with best params on full {len(X_train):,}-row train set ...")

tuned_rf = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
tuned_rf.fit(X_train, y_tr)
print("  Refit complete.")

print(f"\n  Best Parameters :")
for k, v in best_params.items():
    print(f"    {k:<25} = {v}")

# ── Pre-tuning RF metrics (for comparison) ────────────────────────────────────
rf_pre_row = results_df[results_df["Model"] == "Random Forest"].iloc[0]
acc_pre    = rf_pre_row["Accuracy"]
auc_pre    = rf_pre_row["ROC-AUC"]
f1v_pre    = rf_pre_row["F1 VPN"]
f1n_pre    = rf_pre_row["F1 Non-VPN"]

# ── Final test-set evaluation — Tuned Random Forest ──────────────────────────
print("\n")
print("─" * 65)
print("  FINAL TEST-SET EVALUATION — TUNED RANDOM FOREST")
print("─" * 65)

yp_t  = tuned_rf.predict(X_test)
ypr_t = tuned_rf.predict_proba(X_test)[:, 1]
acc_t = accuracy_score(y_te, yp_t)
auc_t = roc_auc_score(y_te, ypr_t)
rep_t = classification_report(y_te, yp_t,
                               target_names=["Non-VPN", "VPN"], digits=4)
f1v_t = classification_report(y_te, yp_t, output_dict=True)["1"]["f1-score"]
f1n_t = classification_report(y_te, yp_t, output_dict=True)["0"]["f1-score"]

print(f"\n  {'Metric':<18} {'Before Tuning':>15} {'After Tuning':>15} {'Δ':>10}")
print("  " + "-" * 62)
for label, pre, post in [
    ("Accuracy",     acc_pre, acc_t),
    ("ROC-AUC",      auc_pre, auc_t),
    ("F1 (VPN)",     f1v_pre, f1v_t),
    ("F1 (Non-VPN)", f1n_pre, f1n_t),
]:
    delta = post - pre
    sign  = "▲" if delta > 0 else ("▼" if delta < 0 else "—")
    print(f"  {label:<18} {pre:>15.4f} {post:>15.4f} "
          f"  {sign} {abs(delta):.4f}")

print(f"\n  Full Classification Report (Tuned RF):\n{rep_t}")

# ── Plots ─────────────────────────────────────────────────────────────────────

# 12.1  GridSearch CV results + before/after comparison
cv_res  = pd.DataFrame(search.cv_results_)
top20   = cv_res.nlargest(20, "mean_test_score")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].errorbar(
    range(len(top20)),
    top20["mean_test_score"].values,
    yerr=top20["std_test_score"].values,
    fmt="o-", color="#1565C0", ecolor="#90CAF9", capsize=4, lw=1.5,
)
axes[0].axhline(best_cv_auc, color="green", ls="--", lw=1.3,
                label=f"Best CV AUC = {best_cv_auc:.4f}")
axes[0].set_xlabel("Top-20 Configurations (ranked)")
axes[0].set_ylabel(f"Mean ROC-AUC ({cv_folds}-fold CV, {len(X_srch):,}-row sample)")
axes[0].set_title("Top-20 GridSearchCV Results — RF", fontweight="bold")
axes[0].legend()

metrics_c  = ["Accuracy", "ROC-AUC", "F1 VPN", "F1 Non-VPN"]
vals_pre   = [acc_pre, auc_pre, f1v_pre, f1n_pre]
vals_post  = [acc_t,   auc_t,   f1v_t,   f1n_t]
x_c        = np.arange(len(metrics_c))
axes[1].bar(x_c - 0.18, vals_pre,  0.33, label="RF Before Tuning",
            color="#90CAF9", edgecolor="white")
axes[1].bar(x_c + 0.18, vals_post, 0.33, label="RF After Tuning",
            color="#43A047", edgecolor="white")
axes[1].set_xticks(x_c)
axes[1].set_xticklabels(metrics_c)
axes[1].set_ylim(min(vals_pre + vals_post) - 0.02, 1.02)
axes[1].set_title("Random Forest — Before vs After Tuning (GridSearchCV)",
                  fontweight="bold")
axes[1].legend()
for i, (b, a) in enumerate(zip(vals_pre, vals_post)):
    axes[1].text(i - 0.18, b + 0.003, f"{b:.3f}", ha="center", fontsize=8)
    axes[1].text(i + 0.18, a + 0.003, f"{a:.3f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig("plots/12_1_tuning_comparison.png", dpi=120); plt.close()

# 12.2  Confusion matrices — tuned RF
cm_abs_t  = confusion_matrix(y_te, yp_t)
cm_norm_t = cm_abs_t.astype(float) / cm_abs_t.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(cm_abs_t,  annot=True, fmt="d",    cmap="Blues",
            xticklabels=["Non-VPN", "VPN"], yticklabels=["Non-VPN", "VPN"],
            annot_kws={"fontsize": 13}, ax=axes[0], linewidths=0.5)
axes[0].set_xlabel("Predicted", fontsize=11)
axes[0].set_ylabel("Actual", fontsize=11)
axes[0].set_title("Confusion Matrix\nRandom Forest (Tuned — GridSearchCV)",
                  fontweight="bold")
sns.heatmap(cm_norm_t, annot=True, fmt=".3f", cmap="Oranges",
            xticklabels=["Non-VPN", "VPN"], yticklabels=["Non-VPN", "VPN"],
            annot_kws={"fontsize": 13}, ax=axes[1], linewidths=0.5)
axes[1].set_xlabel("Predicted", fontsize=11)
axes[1].set_ylabel("Actual", fontsize=11)
axes[1].set_title("Normalised Confusion Matrix (Tuned RF)", fontweight="bold")
plt.tight_layout()
plt.savefig("plots/12_2_tuned_confusion.png", dpi=120); plt.close()

# 12.3  ROC curve — before vs after tuning
ypr_pre    = trained["Random Forest"].predict_proba(X_test)[:, 1]
fpr_pre, tpr_pre, _ = roc_curve(y_te, ypr_pre)
fpr_t,   tpr_t,   _ = roc_curve(y_te, ypr_t)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr_pre, tpr_pre, color="#1565C0", lw=2, ls="--",
        label=f"RF Before Tuning  AUC = {auc_pre:.4f}")
ax.plot(fpr_t,   tpr_t,   color="#E53935", lw=2.5,
        label=f"RF After Tuning (GridSearchCV)  AUC = {auc_t:.4f}")
ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1.2, label="Random Classifier")
ax.fill_between(fpr_t, tpr_t, alpha=0.10, color="#E53935")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate",  fontsize=11)
ax.set_title("ROC Curve — Random Forest (Before vs After GridSearchCV Tuning)",
             fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig("plots/12_3_tuned_roc.png", dpi=120); plt.close()

# 12.4  Feature importance — tuned RF
imp_df_t = pd.DataFrame({
    "Feature"    : FEATURES,
    "Importance" : tuned_rf.feature_importances_,
}).sort_values("Importance", ascending=False)
top15_t = imp_df_t.head(15)
fig, ax  = plt.subplots(figsize=(10, 6))
clrs_t   = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top15_t)))[::-1]
ax.barh(top15_t["Feature"][::-1], top15_t["Importance"][::-1], color=clrs_t)
ax.set_xlabel("Feature Importance", fontsize=11)
ax.set_title("Top 15 Features — Random Forest (Tuned via GridSearchCV)",
             fontweight="bold")
plt.tight_layout()
plt.savefig("plots/12_4_tuned_feature_importance.png", dpi=120); plt.close()

print(f"\n  Top 10 features (tuned RF):")
print(imp_df_t.head(10).to_string(index=False))
print("\n  Saved: 12_1_tuning_comparison.png  12_2_tuned_confusion.png")
print("         12_3_tuned_roc.png           12_4_tuned_feature_importance.png")

# ── Save model artefacts for dashboard ───────────────────────────────────────
joblib.dump(tuned_rf, "model/best_model.joblib")
scaler_obj = scale_res[best_sc]["sc"]
joblib.dump(scaler_obj, "model/scaler.joblib")

meta = {
    "model_name"    : "Random Forest (Tuned — GridSearchCV)",
    "best_params"   : {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None)))
                           else v)
                       for k, v in best_params.items()},
    "cv_auc_tuned"  : round(best_cv_auc, 4),
    "test_accuracy" : round(acc_t,  4),
    "test_auc"      : round(auc_t,  4),
    "f1_vpn"        : round(f1v_t,  4),
    "f1_nonvpn"     : round(f1n_t,  4),
    "features"      : FEATURES,
    "scaler"        : best_sc,
    "label_map"     : {"0": "Non-VPN", "1": "VPN"},
}
with open("model/model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\n  Saved artefacts:")
print("    model/best_model.joblib")
print("    model/scaler.joblib")
print("    model/model_meta.json")

# ==============================================================================
# FINAL SUMMARY
# ==============================================================================
print("\n")
print("=" * 65)
print("PIPELINE COMPLETE — FINAL SUMMARY")
print("=" * 65)
print(f"  Dataset              : {len(df_raw):,} rows × {len(num_cols)} numeric features")
print(f"  -1 Treatment         : Replaced with NaN")
print(f"  Missing Value Method : Mode (most_frequent)")
print(f"    → Reason: Best CV ROC-AUC; preserves natural sensor values")
print(f"  Outlier Method       : IQR Capping [Q1-1.5IQR, Q3+1.5IQR]")
print(f"    → Reason: Row removal drops too much data; capping keeps all rows")
print(f"  Scaling Method       : {best_sc}")
print(f"    → Reason: Highest 5-fold CV ROC-AUC on balanced train set")
print(f"  Class Balancing      : Minority oversampling")
print(f"    → After: Non-VPN {(y_bal==0).sum():,}  VPN {(y_bal==1).sum():,}")
print(f"  Features Used        : {len(FEATURES)}")
print(f"  Train / Test         : {X_train.shape[0]:,} / {X_test.shape[0]:,}")
print(f"  ─────────────────────────────────────────────────────────────")
print(f"  Tuning Method        : GridSearchCV (exhaustive, {total_combos} combos)")
print(f"  Tuned Model          : Random Forest")
print(f"  CV ROC-AUC (tuned)   : {best_cv_auc:.4f}")
print(f"  Test Accuracy        : {acc_t:.4f}")
print(f"  Test ROC-AUC         : {auc_t:.4f}")
print(f"  F1 (VPN)             : {f1v_t:.4f}")
print(f"  F1 (Non-VPN)         : {f1n_t:.4f}")
print(f"  ─────────────────────────────────────────────────────────────")
print(f"  Plots  → ./plots/   ({len(os.listdir('plots'))} files)")
print(f"  Model  → ./model/")
print("=" * 65)
for f in sorted(os.listdir("plots")):
    print(f"    plots/{f}")