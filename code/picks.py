"""What kind of features SHAP and LIME put in their top 10 (seed 42): share at the most common training value, share that are zero TCP flag counts, share per tier. Usage: python picks.py"""
import glob; from common import *; from tiers import tier
rows = []
for ds in DATASETS:
    q, feat, cl, tr = sample(ds); X = q[feat].values; mode = tr[feat].mode().iloc[0].values; T = np.array([tier(f) for f in feat]); fl = np.array(["flag" in f and "ip_flags" not in f for f in feat]); r = np.arange(len(X))[:, None]
    for m in ("LR", "DT", "RF", "XGB", "Transformer", "BiLSTM"):
        for me in ("SHAP", "LIME"):
            A = np.full(X.shape, np.nan)
            for f in glob.glob(str(RUN/f"explanations/{ds}_{m}_{me}_42_*of*.npz")): z = np.load(f); A[z["ids"]] = z["A"]
            t = np.argsort(-np.abs(A), 1)[:, :10]; assert not np.isnan(A).any()
            rows.append(dict(dataset=ds, model=m, method=me, at_mode=(X[r, t] == mode[t]).mean(), zero_flag=(fl[t] & (X[r, t] == 0)).mean(), **{f"tier{k}": (T[t] == k).mean() for k in (1, 2, 3)}))
D = pd.DataFrame(rows); D.to_csv(RUN/"results/T_picks.csv", index=False); print(D.groupby("method")[["at_mode", "zero_flag", "tier1"]].agg(["min", "max"]).round(3))
