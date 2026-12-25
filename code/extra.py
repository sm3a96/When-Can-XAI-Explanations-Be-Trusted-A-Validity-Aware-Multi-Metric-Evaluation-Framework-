"""LIME seed stability and SHAP interactions. Usage: python extra.py lime|inter <ds> [model device]. Timing: explain.py with a limit, run alone (last loop of run_all.sh)."""
import sys, json, subprocess, warnings; warnings.filterwarnings("ignore")
from common import *; what, ds = sys.argv[1], sys.argv[2]; q, feat, classes, tr = sample(ds); X = q[feat].values.astype(np.float32); Xt = tr[feat].values.astype(np.float32)
if what == "lime":   # the main LIME set-up, model fixed (seed 42), five LIME seeds, 5 flows per class
    from lime.lime_tabular import LimeTabularExplainer; from itertools import combinations
    kind, dev = sys.argv[3], sys.argv[4]; M = get_model(ds, kind, 42, dev); idx = np.concatenate([np.flatnonzero(q.y.values == c)[:5] for c in range(len(classes))]); T = []
    if kind == "RF": M.m.n_jobs = 1
    for s in (1, 2, 3, 4, 5):
        ex = LimeTabularExplainer(Xt, feature_names=feat, mode="classification", kernel_width=.75*len(feat)**.5, random_state=s); t = []
        for i in idx:
            c = int(M.proba(X[i:i+1]).argmax()); e = ex.explain_instance(X[i].astype(float), M.proba, num_features=len(feat), num_samples=5000, labels=[c]); t.append([j for j, _ in e.local_exp[c][:10]])
        T.append(t)
    J = np.array([[len(set(a[i]) & set(b[i]))/len(set(a[i]) | set(b[i])) for i in range(len(idx))] for a, b in combinations(T, 2)]).mean(0); gi = list(pd.Series(q.group.values[idx]).groupby(q.group.values[idx]).indices.values()); rng = np.random.default_rng(0)
    r = dict(dataset=ds, model=kind, n=len(idx), seeds=5, pairs=10, jaccard=float(J.mean()), ci=np.percentile([J[np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))])].mean() for _ in range(2000)], [2.5, 97.5]).tolist())
    json.dump(r, open(RUN/f"results/lime_stability_{ds}_{kind}.json", "w"), indent=1); print(r)
elif what == "inter":  # XGBoost, all sampled flows, predicted class; plus how far each pair is already visible in single-feature SHAP
    import shap; M = get_model(ds, "XGB", 42); c = M.proba(X).argmax(1); V = np.asarray(shap.TreeExplainer(M.m).shap_interaction_values(X)); V = V[np.arange(len(X)), :, :, c] if V.ndim == 4 else V
    A = 2*np.abs(V).mean(0); main = np.abs(V.sum(2)).mean(0); rk = np.argsort(np.argsort(-main))+1; iu = np.triu_indices(len(feat), 1); o = np.argsort(-A[iu])[:10]
    r = dict(dataset=ds, n=len(X), pairs=[dict(a=feat[iu[0][i]], b=feat[iu[1][i]], strength=float(A[iu][i]), rank_a=int(rk[iu[0][i]]), rank_b=int(rk[iu[1][i]])) for i in o], share_offdiag=float(A[iu].sum()/(A[iu].sum()+np.abs(np.einsum("ijj->ij", V)).mean(0).sum())))
    np.savez(RUN/f"results/interactions_{ds}.npz", A=A, feat=np.array(feat)); json.dump(r, open(RUN/f"results/interactions_{ds}.json", "w"), indent=1); print(json.dumps(r)[:1500])
