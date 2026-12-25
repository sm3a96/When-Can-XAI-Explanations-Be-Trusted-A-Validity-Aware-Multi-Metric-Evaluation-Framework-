"""Which predicted classes carry the strongest interaction pairs. Usage: python inter_class.py   Writes results/T_inter_class.csv"""
import json, shap; from common import *
rows = []
for ds in ("cic", "ids"):
    q, feat, classes, _ = sample(ds); X = q[feat].values.astype(np.float32); M = get_model(ds, "XGB", 42, "cpu"); c = M.proba(X).argmax(1)
    V = np.asarray(shap.TreeExplainer(M.m).shap_interaction_values(X)); V = V[np.arange(len(X)), :, :, c] if V.ndim == 4 else V
    for r, pr in enumerate(json.load(open(RUN/f"results/interactions_{ds}.json"))["pairs"][:5], 1):
        a, b = feat.index(pr["a"]), feat.index(pr["b"]); s = np.abs(V[:, a, b]); f = pr["strength"]/s.mean()
        for k in np.unique(c): rows.append(dict(dataset=ds, rank=r, a=pr["a"], b=pr["b"], pred=classes[k], flows=int((c == k).sum()), mean=s[c == k].mean()*f, share=s[c == k].sum()/s.sum(), factor=f))
t = pd.DataFrame(rows); t.to_csv(RUN/"results/T_inter_class.csv", index=False); print(t.pivot_table(index=["dataset", "rank", "a", "b"], columns="pred", values="share").round(2).to_string()); print(t.factor.unique())
