"""Does the EP result depend on the value that replaces a feature? Usage: python fills.py <ds> <model> <seed> <device>
Same flows, same explanations and same 10 random sets as metrics.py, k = 10 (Anchors: its rule length), four fills:
training mean (main analysis), training median, zero, and draws from the training rows (mean of 10).
Also: one fixed list per predicted class in place of the list of the flow (the flow's own group left out), and IG with the training mean as baseline."""
import sys, glob, json, warnings; warnings.filterwarnings("ignore")
from common import *
ds, kind, seed, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; R = 10
if dev == "cpu": torch.set_num_threads(1)
q, feat, classes, tr = sample(ds); X = q[feat].values.astype(np.float32); Xt = tr[feat].values.astype(np.float32); n, p = X.shape; M = get_model(ds, kind, seed, dev)
if kind == "RF": M.m.n_jobs = 1
P0 = M.proba(X); c = P0.argmax(1); p0 = P0[np.arange(n), c]; g = q.group.values
METH = {}
for m in expected(kind, seed):
    A = np.full((n, p), np.nan)
    for f in glob.glob(str(RUN/f"explanations/{ds}_{kind}_{m}_{seed}_*of*.npz")): z = np.load(f); A[z["ids"]] = z["A"]
    assert not np.isnan(A).any(), (m, "incomplete"); METH[m] = A
rng = np.random.default_rng(7); perm = np.argsort(rng.random((n, R, p)), 2); V = Xt[rng.integers(0, len(Xt), (n, R, p)), np.arange(p)]   # identical to metrics.py
FILL = dict(mean=np.broadcast_to(Xt.mean(0), (n, R, p)), median=np.broadcast_to(np.median(Xt, 0), (n, R, p)), zero=np.zeros((n, R, p), np.float32), draw=V)
def drop(orders, ks, fill):
    """Confidence drop per flow; orders (n, r, p), one replacement per order and fill row."""
    r = orders.shape[1]; S = np.argsort(orders, 2) < ks[:, None, None]; Q = M.proba(np.where(S, FILL[fill][:, :r], X[:, None]).reshape(-1, p).astype(np.float32))
    return p0-Q[np.arange(n*r), np.repeat(c, r)].reshape(n, r).mean(1)
def own(order, ks, fill): return drop(np.repeat(order[:, None], R if fill == "draw" else 1, 1), ks, fill)
gi = list(pd.Series(g).groupby(g).indices.values()); size = np.array([len(i) for i in gi])
def boot(x): s = np.array([x[i].sum() for i in gi]); b = np.random.default_rng(0).integers(0, len(gi), (2000, len(gi))); return np.percentile(s[b].sum(1)/size[b].sum(1), [2.5, 97.5])
rows = []
def add(m, what, fill, x): lo, hi = boot(x); rows.append(dict(dataset=ds, model=kind, seed=seed, method=m, what=what, fill=fill, value=x.mean(), lo=lo, hi=hi))
if kind == "Transformer" or kind == "BiLSTM":   # IG with the reference that EP uses
    from captum.attr import IntegratedGradients
    ig = IntegratedGradients(M.net.net); B = slog(torch.tensor(Xt.mean(0)[None], device=dev)); A = np.zeros((n, p)); G = np.zeros(n)
    with torch.backends.cudnn.flags(enabled=False):
        for i in range(n):
            x = slog(torch.tensor(X[i:i+1], device=dev))
            for s_ in (200, 400, 800, 1600, 3200, 6400):
                v, dl = ig.attribute(x, B, target=int(c[i]), n_steps=s_, internal_batch_size=800, return_convergence_delta=True); G[i] = float(dl.abs()/(v.sum()-dl).abs().clamp_min(1e-6))
                if G[i] <= .05: break
            A[i] = v.detach().cpu().numpy()
    METH["IG-mean"] = A; print("IG mean baseline, gap > 5%:", int((G > .05).sum()))
rnd = {}
for m, A in METH.items():
    o = np.argsort(-np.abs(A), 1, kind="stable"); ks = (A != 0).sum(1) if m == "Anchors" else np.full(n, 10)
    for f in FILL:
        k = (m == "Anchors", f)
        if k not in rnd: rnd[k] = drop(perm, ks, f)
        e = own(o, ks, f); add(m, "gain", f, e-rnd[k])
        if m != "Anchors":
            I = np.abs(A); C = np.stack([I[(c == c[i]) & (g != g[i])].mean(0) if ((c == c[i]) & (g != g[i])).any() else I[g != g[i]].mean(0) for i in range(n)])   # list of the predicted class, other groups only
            add(m, "own minus class list", f, e-own(np.argsort(-C, 1, kind="stable"), ks, f))
pd.DataFrame(rows).to_csv(RUN/f"results/fills_{ds}_{kind}_{seed}.csv", index=False); print(ds, kind, seed, "done", flush=True)
