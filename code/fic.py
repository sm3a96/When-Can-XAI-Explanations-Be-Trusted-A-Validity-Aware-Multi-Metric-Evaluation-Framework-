"""Agreement between methods, and with permutation importance (validation part) and MDI. Usage: python fic.py <ds> <model> <seed> <device>"""
import sys, glob, json; from itertools import combinations; from scipy.stats import spearmanr; from sklearn.metrics import f1_score
from common import *
ds, kind, seed, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; d, feat, _ = load(ds); q, *_ = sample(ds); n, p = len(q), len(feat); RM = [m for m in expected(kind, seed) if m != "Anchors"]
G, I = {}, {}
for m in RM:
    A = np.full((n, p), np.nan)
    for f in glob.glob(str(RUN/f"explanations/{ds}_{kind}_{m}_{seed}_*of*.npz")): z = np.load(f); A[z["ids"]] = z["A"]
    assert not np.isnan(A).any(), (m, "incomplete"); I[m] = np.abs(A); G[m] = I[m].mean(0)
rho = lambda a, b: float(spearmanr(a, b)[0]); r = dict(dataset=ds, model=kind, seed=seed, methods=list(G)); rng = np.random.default_rng(0)
top = lambda v, k=10: set(np.argsort(-v)[:k])
r["pairs"] = {f"{a}-{b}": dict(rho=rho(G[a], G[b]), top10=len(top(G[a]) & top(G[b])), flow_rho=float(np.nanmean([rho(x, y) for x, y in zip(I[a], I[b])]))) for a, b in combinations(G, 2)}
# control: the same two methods on two DIFFERENT flows of one predicted class (what class-level habit alone gives)
yh = np.empty(n, int); z_ = [np.load(f) for f in glob.glob(str(RUN/f"explanations/{ds}_{kind}_SHAP_{seed}_*of*.npz"))]
for z in z_: yh[z["ids"]] = z["yhat"]
j1 = lambda a, b: len(a & b)/len(a | b)
def control(a, b, reps=5):
    A, B_ = [top(x) for x in I[a]], [top(x) for x in I[b]]; keep = [i for i in range(n) if (yh == yh[i]).sum() > 1]
    other = [[rng.choice(np.setdiff1d(np.flatnonzero(yh == yh[i]), [i])) for _ in range(reps)] for i in keep]
    return dict(n=len(keep), same_flow=float(np.mean([j1(A[i], B_[i]) for i in keep])), other_flow=float(np.mean([j1(A[i], B_[o]) for i, os in zip(keep, other) for o in os])))
r["top10_jaccard"] = {f"{a}-{b}": control(a, b) for a, b in combinations(G, 2)}
gi = list(q.reset_index(drop=True).groupby("group").indices.values()); bi = [np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))]) for _ in range(1000)]   # whole captures or flow groups
r["shap_lime_ci"] = np.percentile([rho(I["SHAP"][i].mean(0), I["LIME"][i].mean(0)) for i in bi], [2.5, 97.5]).tolist()
null = [rho(rng.permutation(G["SHAP"]), G["LIME"]) for _ in range(2000)]; r["null95"] = float(np.percentile(null, 95))
M = get_model(ds, kind, seed, dev); X, y = part(d, feat, "val")
b0 = f1_score(y, M.proba(X).argmax(1), average="macro"); PI = np.zeros(p)
for j in range(p):
    for _ in range(5): Z = X.copy(); Z[:, j] = rng.permutation(Z[:, j]); PI[j] += (b0-f1_score(y, M.proba(Z).argmax(1), average="macro"))/5
r["perm_importance"] = {m: rho(G[m], PI) for m in G}; r["perm_top10"] = {m: len(top(G[m]) & top(PI)) for m in G}
if kind in ("DT", "RF", "XGB"): r["mdi"] = {m: rho(G[m], M.m.feature_importances_) for m in G}
r["top10"] = {m: [feat[j] for j in np.argsort(-G[m])[:10]] for m in G}
json.dump(r, open(RUN/f"results/fic_{ds}_{kind}_{seed}.json", "w"), indent=1); print(ds, kind, seed, {k: round(v["rho"], 3) for k, v in r["pairs"].items()}, "perm", {k: round(v, 2) for k, v in r["perm_importance"].items()}, flush=True)
