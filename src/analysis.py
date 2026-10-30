"""Exploratory analysis, leakage check, models, lift and charts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CH = ROOT / "charts"
CH.mkdir(exist_ok=True)
SEED = 42

CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
NUM_CLIENT = ["age", "campaign", "previous", "previously_contacted"]
NUM_MACRO = ["emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
NUM = NUM_CLIENT + NUM_MACRO
TARGET = "subscribed"


def preprocessor(num):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), num),
    ])


def make_lr(num):
    return Pipeline([("prep", preprocessor(num)), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])


def make_gbm(num):
    return Pipeline([("prep", preprocessor(num)), ("clf", LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=SEED, verbose=-1))])


def gains(y, p):
    order = np.argsort(-p)
    ys = np.asarray(y)[order]
    frac_called = np.arange(1, len(ys) + 1) / len(ys)
    frac_caught = np.cumsum(ys) / ys.sum()
    return frac_called, frac_caught


def main():
    df = pd.read_csv(PROC / "bank_clean.csv")
    out = {"rows": int(len(df)), "base_rate": round(df[TARGET].mean(), 4)}

    # ---------- EDA ----------
    roll = df[TARGET].rolling(2000, center=True).mean()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df.row_order, roll * 100, color="#1f77b4", label="Subscription rate (rolling 2,000 calls)")
    ax.set_xlabel("Calls in date order (May 2008 to Nov 2010)"); ax.set_ylabel("Subscribed (%)", color="#1f77b4")
    ax2 = ax.twinx(); ax2.plot(df.row_order, df.euribor3m, color="#d62728", alpha=.7, label="3-month Euribor (%)")
    ax2.set_ylabel("3-month Euribor (%)", color="#d62728")
    ax.set_title("Success rate rose as interest rates collapsed after 2008")
    fig.tight_layout(); fig.savefig(CH / "01_rate_vs_euribor.png", dpi=150); plt.close(fig)

    first, last = df.iloc[: len(df) // 2], df.iloc[len(df) // 2:]
    out["rate_first_half"] = round(first[TARGET].mean(), 4)
    out["rate_last_20pct"] = round(df.iloc[int(len(df) * .8):][TARGET].mean(), 4)
    out["euribor_first_half_mean"] = round(first.euribor3m.mean(), 2)
    out["euribor_last_20pct_mean"] = round(df.iloc[int(len(df) * .8):].euribor3m.mean(), 2)
    df["euribor_band"] = pd.cut(df.euribor3m, [0, 1, 2, 4, 6], labels=["<1%", "1-2%", "2-4%", ">4%"])
    eb = df.groupby("euribor_band", observed=True)[TARGET].agg(["mean", "size"])
    out["rate_by_euribor_band"] = {k: {"rate": round(v["mean"], 4), "n": int(v["size"])} for k, v in eb.iterrows()}

    pout = df.groupby("poutcome")[TARGET].agg(["mean", "size"]).sort_values("mean")
    out["rate_by_poutcome"] = {k: {"rate": round(v["mean"], 4), "n": int(v["size"])} for k, v in pout.iterrows()}
    job = df.groupby("job")[TARGET].agg(["mean", "size"]).sort_values("mean")
    out["rate_by_job"] = {k: {"rate": round(v["mean"], 4), "n": int(v["size"])} for k, v in job.iterrows()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(job.index, job["mean"] * 100, color="#4c72b0"); axes[0].set_title("Subscription rate by job"); axes[0].set_xlabel("%")
    axes[1].barh(pout.index, pout["mean"] * 100, color="#55a868"); axes[1].set_title("By outcome of previous campaign"); axes[1].set_xlabel("%")
    fig.tight_layout(); fig.savefig(CH / "02_rate_by_segment.png", dpi=150); plt.close(fig)

    camp = df.assign(c=df.campaign.clip(upper=10)).groupby("c")[TARGET].agg(["mean", "size"])
    out["rate_by_calls_this_campaign"] = {int(k): {"rate": round(v["mean"], 4), "n": int(v["size"])} for k, v in camp.iterrows()}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(camp.index.astype(int), camp["mean"] * 100, color="#8172b2")
    ax.set_xticks(range(1, 11)); ax.set_xticklabels([str(i) for i in range(1, 10)] + ["10+"])
    ax.set_xlabel("Number of calls to this client in the campaign"); ax.set_ylabel("Subscribed (%)")
    ax.set_title("Diminishing returns from calling the same person again")
    fig.tight_layout(); fig.savefig(CH / "03_repeat_calls.png", dpi=150); plt.close(fig)

    # ---------- Time-ordered split ----------
    cut = int(len(df) * .8)
    tr, te = df.iloc[:cut], df.iloc[cut:]
    ytr, yte = tr[TARGET], te[TARGET]
    out["train_rows"], out["test_rows"] = int(len(tr)), int(len(te))

    # Leakage check: call duration is only known after the call ends
    leak = make_gbm(NUM + ["duration"]).fit(tr, ytr)
    out["auc_with_duration_leak"] = round(roc_auc_score(yte, leak.predict_proba(te)[:, 1]), 4)

    models = {"Logistic regression": make_lr(NUM), "LightGBM": make_gbm(NUM)}
    preds = {}
    for name, m in models.items():
        m.fit(tr, ytr)
        p = m.predict_proba(te)[:, 1]
        preds[name] = p
        out[f"{name}_test_auc"] = round(roc_auc_score(yte, p), 4)
        out[f"{name}_test_pr_auc"] = round(average_precision_score(yte, p), 4)
    out["test_base_rate"] = round(yte.mean(), 4)

    # Random-split comparison (shows how much a shuffled split flatters the model)
    rs = df.sample(frac=1, random_state=SEED)
    rtr, rte = rs.iloc[:cut], rs.iloc[cut:]
    rg = make_gbm(NUM).fit(rtr, rtr[TARGET])
    out["LightGBM_random_split_auc"] = round(roc_auc_score(rte[TARGET], rg.predict_proba(rte)[:, 1]), 4)

    # Client-only model (no macro features)
    co = make_gbm(NUM_CLIENT).fit(tr, ytr)
    out["LightGBM_client_only_test_auc"] = round(roc_auc_score(yte, co.predict_proba(te)[:, 1]), 4)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in preds.items():
        f, t, _ = roc_curve(yte, p); axes[0].plot(f, t, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
        pr, rc, _ = precision_recall_curve(yte, p); axes[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(yte, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=.8); axes[0].set_title("ROC, time-ordered test set"); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].legend()
    axes[1].axhline(yte.mean(), color="k", ls="--", lw=.8, label=f"Base rate {yte.mean():.1%}"); axes[1].set_title("Precision-recall"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend()
    fig.tight_layout(); fig.savefig(CH / "04_roc_pr.png", dpi=150); plt.close(fig)

    best = max(models, key=lambda n: out[f"{n}_test_auc"])
    out["best_model"] = best
    pb = preds[best]
    fc, fk = gains(yte, pb)
    for pct in (10, 20, 30, 50):
        i = int(len(fc) * pct / 100) - 1
        out[f"gains_top{pct}"] = round(float(fk[i]), 4)
        out[f"precision_top{pct}"] = round(float(np.sort(pb)[::-1][: i + 1].size and yte.values[np.argsort(-pb)][: i + 1].mean()), 4)
    out["lift_top10"] = round(out["precision_top10"] / yte.mean(), 2)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fc * 100, fk * 100, label=best); ax.plot([0, 100], [0, 100], "k--", lw=.8, label="Random calling")
    ax.set_xlabel("% of clients called (highest score first)"); ax.set_ylabel("% of all subscribers reached")
    ax.set_title("Cumulative gains on the time-ordered test set"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(CH / "05_gains.png", dpi=150); plt.close(fig)

    # Decile table
    dec = pd.DataFrame({"y": yte.values, "p": pb})
    dec["decile"] = pd.qcut(dec.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
    dt = dec.groupby("decile", observed=True).agg(clients=("y", "size"), subscribers=("y", "sum"), rate=("y", "mean"), mean_score=("p", "mean")).reset_index()
    dt.to_csv(PROC / "test_deciles.csv", index=False)

    # Permutation importance on raw columns
    pi = permutation_importance(models[best], te[CAT + NUM], yte, scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=CAT + NUM).sort_values()
    imp.to_csv(PROC / "permutation_importance.csv", header=["auc_drop"])
    out["top_features"] = {k: round(v, 4) for k, v in imp.sort_values(ascending=False).head(5).items()}
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.index, imp.values, color="#c44e52"); ax.set_xlabel("Drop in test AUC when shuffled")
    ax.set_title(f"Permutation importance ({best})")
    fig.tight_layout(); fig.savefig(CH / "06_importance.png", dpi=150); plt.close(fig)

    # Save scored test set and final model trained on all data for the app
    te_out = te[CAT + NUM + [TARGET, "row_order"]].copy(); te_out["score"] = pb
    te_out.to_csv(PROC / "test_scored.csv", index=False)
    final = (make_gbm if best == "LightGBM" else make_lr)(NUM).fit(df, df[TARGET])
    joblib.dump(final, PROC / "model.joblib")

    (PROC / "key_findings.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
