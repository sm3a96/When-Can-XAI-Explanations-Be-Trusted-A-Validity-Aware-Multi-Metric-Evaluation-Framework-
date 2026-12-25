"""Explain the stratified sample. Usage: python explain.py <ds> <model> <method> <seed> <device> [shard n_shards [limit]]
Attributions are for the predicted class, in raw-feature order. Anchors stores the rank inside the rule (5 = first feature)."""
import sys, time, warnings; warnings.filterwarnings("ignore")
from common import *
ds, kind, meth, seed, dev = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
sh, ns = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 1); limit = int(sys.argv[8]) if len(sys.argv) > 8 else None
if limit is None and (RUN/f"explanations/{ds}_{kind}_{meth}_{seed}_{sh}of{ns}.npz").exists(): sys.exit()   # already done
if dev == "cpu": torch.set_num_threads(1)
q, feat, classes, tr = sample(ds); X = q[feat].values.astype(np.float32); Xt = tr[feat].values.astype(np.float32)
ids = np.arange(len(X))[sh::ns] if limit is None else np.linspace(0, len(X)-1, limit).astype(int)  # with a limit: flows spread over all classes, timing only
M = get_model(ds, kind, seed, dev)
if kind == "RF": M.m.n_jobs = 1
if kind == "XGB": M.m.set_params(n_jobs=1)
P = M.proba(X); yhat = P.argmax(1); nf = X.shape[1]; A = np.zeros((len(ids), nf)); T = np.zeros(len(ids)); extra = {}
bg = Xt[np.random.default_rng(42).choice(len(Xt), 100, replace=False)]
def sync():
    if dev != "cpu": torch.cuda.synchronize(dev)
def pick(v, c):  # class c from any SHAP layout, one row
    v = np.stack(v, -1) if isinstance(v, list) else np.asarray(v); return v[0, :, c] if v.ndim == 3 else v[0]
if meth == "SHAP":
    import shap
    if kind in ("DT", "RF", "XGB"): ex = shap.TreeExplainer(M.m); f = lambda x: ex.shap_values(x, check_additivity=False)
    elif kind == "LR":
        sc, lr = M.m[0], M.m[1]; ex = shap.LinearExplainer(lr, sc.transform(bg)); f = lambda x: ex.shap_values(sc.transform(x))
    else: ex = shap.KernelExplainer(M.proba, bg); f = lambda x: ex.shap_values(x, l1_reg=False, silent=True)
    for a, i in enumerate(ids): np.random.seed(seed+i); t = time.perf_counter(); A[a] = pick(f(X[i:i+1]), yhat[i]); T[a] = time.perf_counter()-t
elif meth == "LIME":
    from lime.lime_tabular import LimeTabularExplainer
    ex = LimeTabularExplainer(Xt, feature_names=feat, mode="classification", kernel_width=.75*nf**.5, random_state=seed)
    for a, i in enumerate(ids):
        t = time.perf_counter(); ex.random_state = np.random.RandomState(seed*100000+i); ex.base.random_state = ex.random_state; ex.discretizer.random_state = ex.random_state
        e = ex.explain_instance(X[i].astype(float), M.proba, num_features=nf, num_samples=5000, labels=[int(yhat[i])])
        for j, w in e.local_exp[int(yhat[i])]: A[a, j] = w
        T[a] = time.perf_counter()-t
elif meth == "Anchors":
    from anchor import anchor_tabular
    ex = anchor_tabular.AnchorTabularExplainer(classes, feat, Xt, {}); pr, cv = np.zeros(len(ids)), np.zeros(len(ids))
    fn = lambda x: M.proba(x).argmax(1)
    for a, i in enumerate(ids):
        np.random.seed(seed*1000+i); t = time.perf_counter()
        e = ex.explain_instance(X[i], fn, threshold=.95, max_anchor_size=5)
        for r, j in enumerate(e.features()): A[a, j] = max(A[a, j], 5-r)
        pr[a], cv[a] = e.precision(), e.coverage(); T[a] = time.perf_counter()-t
    extra = dict(precision=pr, coverage=cv)
elif meth == "IG":
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(M.net.net); D = np.zeros(len(ids)); G = np.zeros(len(ids)); N = np.zeros(len(ids), int)  # steps double until the completeness gap is at most 5%
    with torch.backends.cudnn.flags(enabled=False):  # lets the recurrent backward pass run in eval mode
        for a, i in enumerate(ids):
            x = slog(torch.tensor(X[i:i+1], device=dev)); t = time.perf_counter()
            for ns_ in (200, 400, 800, 1600, 3200, 6400):
                v, dl = ig.attribute(x, torch.zeros_like(x), target=int(yhat[i]), n_steps=ns_, internal_batch_size=800, return_convergence_delta=True)
                gap = float(dl.abs()/(v.sum()-dl).abs().clamp_min(1e-6))
                if gap <= .05: break
            sync(); G[a], N[a] = gap, ns_
            T[a] = time.perf_counter()-t; A[a] = v.detach().cpu().numpy(); D[a] = float(dl)
    assert not M.net.training; extra = dict(delta=D, gap=G, steps=N)
elif meth == "Attention":
    for a, i in enumerate(ids): x = torch.tensor(X[i:i+1], device=dev); t = time.perf_counter(); A[a] = M.net.attention(x); sync(); T[a] = time.perf_counter()-t
assert np.isfinite(A).all()
if limit is None: np.savez(RUN/f"explanations/{ds}_{kind}_{meth}_{seed}_{sh}of{ns}.npz", A=A, ids=ids, T=T, yhat=yhat[ids], y=q.y.values[ids], **extra)
else:
    import json; dn = "CPU (1 core)" if dev == "cpu" else torch.cuda.get_device_name(dev)
    json.dump(dict(dataset=ds, model=kind, method=meth, device=dn, n=len(ids), median=float(np.median(T[1:])), mean=float(T[1:].mean()), p95=float(np.percentile(T[1:], 95))), open(RUN/f"results/timing_{ds}_{kind}_{meth}.json", "w"))
print(ds, kind, meth, seed, f"{sh}/{ns}", "n", len(ids), "sec/flow median", round(float(np.median(T)), 4), "max", round(float(T.max()), 2), "nonzero", round(float((A != 0).sum(1).mean()), 1),
      ("gap>5%%: %d, median steps %d" % ((extra["gap"] > .05).sum(), np.median(extra["steps"]))) if "delta" in extra else "", flush=True)
