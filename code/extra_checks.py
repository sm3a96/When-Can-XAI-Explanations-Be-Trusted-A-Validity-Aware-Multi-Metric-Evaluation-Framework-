"""Checks on existing explanations (seed 42). Usage: python extra_checks.py act|near|rules
act:   ACT when a flag count that is zero in the flow scores 0 (random baseline computed per flow in the same way), and when flag counts are Tier 2.
near:  EP of the flow's own list minus the list of its class, for flows that are close to and far from other flows of the same predicted class.
rules: detection rules (depth-3 trees, one attack class against the rest) built on the 5 features a method ranks highest for that class, against random sets of 5.
Writes results/T_act_zero.csv, T_near.csv, T_rules.csv"""
import sys, glob, warnings; warnings.filterwarnings("ignore")
from common import *; from tiers import tier
MODELS = CLASSICAL+DEEP; dev = "cuda:1"; torch.set_num_threads(2)
def attr(ds, kind, m, n, p):
    A = np.full((n, p), np.nan); y = np.zeros(n, int)
    for f in glob.glob(str(RUN/f"explanations/{ds}_{kind}_{m}_42_*of*.npz")): z = np.load(f); A[z["ids"]] = z["A"]; y[z["ids"]] = z["yhat"]
    assert not np.isnan(A).any(); return A, y
def boot(x, g, seed=0):
    gi = list(pd.Series(np.arange(len(g))).groupby(np.asarray(g)).indices.values()); s = np.array([x[i].sum() for i in gi]); k = np.array([len(i) for i in gi]); b = np.random.default_rng(seed).integers(0, len(gi), (2000, len(gi))); return np.percentile(s[b].sum(1)/k[b].sum(1), [2.5, 97.5])
what = sys.argv[1]; rows = []
for ds in DATASETS:
    q, feat, classes, tr = sample(ds); X = q[feat].values.astype(np.float32); Xt = tr[feat].values.astype(np.float32); n, p = X.shape; g = q.group.values; T = np.array([tier(f) for f in feat]); w = np.array([{1: 1., 2: .6, 3: 0.}[t] for t in T]); fl = np.array(["flag" in f for f in feat]) & (T == 1)
    print(ds, "flows", n, "groups", len(set(g)), {classes[c]: len(set(g[q.y.values == c])) for c in range(len(classes))})
    if what == "act":
        W0 = np.where(fl & (X == 0), 0, w); w2 = np.where(fl, .6, w)
        for kind in MODELS:
            for m in expected(kind, 42):
                A, _ = attr(ds, kind, m, n, p); ks = (A != 0).sum(1) if m == "Anchors" else np.full(n, 10); S = np.argsort(np.argsort(-np.abs(A), 1, kind="stable"), 1) < ks[:, None]; k = np.maximum(ks, 1)
                for name, V in (("main", np.broadcast_to(w, X.shape)), ("zero flag = 0", W0), ("flags Tier 2", np.broadcast_to(w2, X.shape))):
                    d = (S*V).sum(1)/k-V.mean(1); lo, hi = boot(d, g); rows.append(dict(dataset=ds, model=kind, method=m, variant=name, margin=d.mean(), lo=lo, hi=hi))
    if what == "near":
        L = np.sign(Xt)*np.log1p(np.abs(Xt)); mu, sd = L.mean(0), L.std(0)+1e-9; Z = ((np.sign(X)*np.log1p(np.abs(X)))-mu)/sd; D = np.sqrt(((Z[:, None]-Z[None])**2).mean(2)); fill = Xt.mean(0)
        for kind in MODELS:
            M = get_model(ds, kind, 42, dev if kind in DEEP else "cpu"); 
            if kind == "RF": M.m.n_jobs = 4
            P = M.proba(X); c = P.argmax(1); p0 = P[np.arange(n), c]; ok = np.array([((c == c[i]) & (g != g[i])).sum() >= 5 for i in range(n)]); dist = np.array([np.sort(D[i][(c == c[i]) & (g != g[i])])[:5].mean() if ok[i] else np.nan for i in range(n)]); far = dist > np.nanmedian(dist)
            drop = lambda o: p0-M.proba(np.where(np.argsort(o, 1) < 10, fill, X).astype(np.float32))[np.arange(n), c]
            perm = np.argsort(np.random.default_rng(7).random((n, 10, p)), 2); rnd = np.mean([drop(perm[:, r]) for r in range(10)], 0)
            for m in ("SHAP", "LIME"):
                I = np.abs(attr(ds, kind, m, n, p)[0]); C = np.stack([I[(c == c[i]) & (g != g[i])].mean(0) if ((c == c[i]) & (g != g[i])).any() else I[g != g[i]].mean(0) for i in range(n)])
                e = drop(np.argsort(-I, 1, kind="stable")); d = e-drop(np.argsort(-C, 1, kind="stable"))
                for name, s in (("all", np.ones(n, bool)), ("near", ok & ~far), ("far", ok & far)): lo, hi = boot(d[s], g[s]); rows.append(dict(dataset=ds, model=kind, method=m, part=name, n=int(s.sum()), dist=np.nanmean(dist[s]), gain=(e-rnd)[s].mean(), own_minus_class=d[s].mean(), lo=lo, hi=hi))
    if what == "rules":
        from sklearn.tree import DecisionTreeClassifier; d, _, _ = load(ds); te = d[(d.split == "test") & ~d.index.isin(q.index) & ~d.group.isin(q.group) if ds == "ids" else (d.split == "test") & ~d.index.isin(q.index)]; Xe, ye = te[feat].values, te.y.values; yt = tr.y.values
        def score(F, c): t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xt[:, F], yt == c); h = t.predict(Xe[:, F]); a = ye == c; tp = (h & a).sum(); return tp/a.sum(), (h & ~a).sum()/(~a).sum(), 2*tp/max(h.sum()+a.sum(), 1)
        use = [c for c in range(len(classes)) if classes[c] != "benign" and (ye == c).sum() >= 20]; act = np.flatnonzero(T < 3); rg = np.random.default_rng(0)
        for c in use:
            for r in range(50): s = score(rg.choice(act, 5, replace=False), c); rows.append(dict(dataset=ds, model="-", method="random", cls=classes[c], recall=s[0], fpr=s[1], f1=s[2]))
            s = score(act, c); rows.append(dict(dataset=ds, model="-", method="all actionable", cls=classes[c], recall=s[0], fpr=s[1], f1=s[2]))
        for kind in MODELS:
            for m in ["SHAP", "LIME"]+(["IG", "Attention"] if kind in DEEP else []):
                A, yh = attr(ds, kind, m, n, p); I = np.abs(A)
                for c in use:
                    if (yh == c).sum() < 5: continue
                    v = I[yh == c].mean(0); v[T == 3] = -1; F = np.argsort(-v)[:5]; s = score(F, c); rows.append(dict(dataset=ds, model=kind, method=m, cls=classes[c], recall=s[0], fpr=s[1], f1=s[2], feats=";".join(feat[j] for j in F)))
R = pd.DataFrame(rows); R.to_csv(RUN/f"results/T_{dict(act='act_zero', near='near', rules='rules')[what]}.csv", index=False)
pd.set_option("display.width", 220)
if what == "act":
    t = R.pivot_table(index=["variant", "dataset", "model"], columns="method", values="margin").round(3); print(t); print("LIME>SHAP", (t.LIME > t.SHAP).groupby("variant").sum()); print(R.assign(ok=R.lo > 0).groupby(["variant", "method"]).ok.agg(["sum", "size"]).unstack(0)); print(R.assign(ok=R.lo > 0).groupby("variant").ok.sum())
if what == "near": print(R.pivot_table(index=["method", "dataset", "model"], columns="part", values=["own_minus_class", "gain", "dist"]).round(3)); st = R[~R.model.isin(["LR", "BiLSTM"])]; print("all models", R.groupby(["method", "part"])[["gain", "own_minus_class"]].mean().round(3)); print("R models", st.groupby(["method", "part"])[["gain", "own_minus_class"]].mean().round(3)); print("W models", R[R.model.isin(["LR", "BiLSTM"])].groupby(["method", "part"])[["gain", "own_minus_class"]].mean().round(3))
if what == "rules": print(R.groupby(["dataset", "cls", "method"]).f1.mean().unstack().round(2)); print(R.groupby(["dataset", "model", "method"])[["recall", "fpr", "f1"]].mean().round(3))
