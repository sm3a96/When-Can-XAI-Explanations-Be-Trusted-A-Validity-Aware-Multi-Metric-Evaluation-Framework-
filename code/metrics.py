"""Per-flow EP, EA and ACT for one model. Usage: python metrics.py <ds> <model> <seed> <device>
EP: drop in the probability of the originally predicted class when top-k features take their training mean.
EA: label flips and deletion AUC when top-k features take values drawn from training rows (each feature on its own).
Baselines use R = 10 random feature sets per flow, shared by all methods. Anchors uses k = its own rule length."""
import sys, glob, warnings; warnings.filterwarnings("ignore")
from common import *; from tiers import tier
ds, kind, seed, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
KS, R, DR = (5, 10, 15, 20), 10, 5
if dev == "cpu": torch.set_num_threads(1)
q, feat, classes, tr = sample(ds); X = q[feat].values.astype(np.float32); Xt = tr[feat].values.astype(np.float32); mu = Xt.mean(0); n, p = X.shape
M = get_model(ds, kind, seed, dev)
if kind == "RF": M.m.n_jobs = 1
P0 = M.proba(X); c = P0.argmax(1); p0 = P0[np.arange(n), c]; tw = np.array([{1: 1., 2: .6, 3: 0.}[tier(f)] for f in feat]); tr_ = np.array([tier(f) for f in feat])
def attr(m):
    A = np.full((n, p), np.nan)
    for f in glob.glob(str(RUN/f"explanations/{ds}_{kind}_{m}_{seed}_*of*.npz")):
        z = np.load(f); A[z["ids"]] = z["A"]; assert (z["yhat"] == c[z["ids"]]).all(), "explained class differs"
    return A if not np.isnan(A).any() else None
METH = {m: attr(m) for m in expected(kind, seed)}; assert all(a is not None for a in METH.values()), ("incomplete", ds, kind, seed, [m for m, a in METH.items() if a is None])
prec = np.full(n, np.nan)   # estimated precision of each Anchors rule
if seed == 42:
    for f in glob.glob(str(RUN/f"explanations/{ds}_{kind}_Anchors_{seed}_*of*.npz")): z = np.load(f); prec[z["ids"]] = z["precision"]
rng = np.random.default_rng(7); perm = np.argsort(rng.random((n, R, p)), 2)        # R random feature orders per flow
draw = rng.integers(0, len(Xt), (n, max(R, DR), p)); V = Xt[draw, np.arange(p)]       # marginal draws, shared by all methods
def prob(Z, i): return M.proba(Z)                                                   # Z: rows, i: flow index per row
def run(orders, ks):
    """orders: (n, r, p) feature orders; ks: (n,) set size per flow. Returns EP drop and flip rate, averaged over r."""
    r = orders.shape[1]; rank = np.argsort(orders, 2); S = rank < ks[:, None, None]; ii = np.repeat(np.arange(n), r)
    def ev(fill): Q = M.proba(np.where(S, fill, X[:, None]).reshape(-1, p).astype(np.float32)); return Q[np.arange(n*r), c[ii]].reshape(n, r), (Q.argmax(1) != c[ii]).reshape(n, r)
    return ev(mu[None, None])[0], ev(V[:, :r])[1]
def dauc(order, k=10):
    """Area above the class-probability curve while the first 0..k features of one order are replaced; mean of DR draws."""
    rank = np.argsort(order, 1); C = np.empty((n, k+1)); C[:, 0] = p0
    for l in range(1, k+1):
        Q = M.proba(np.where((rank < l)[:, None], V[:, :DR], X[:, None]).reshape(-1, p).astype(np.float32)); C[:, l] = Q[np.arange(n*DR), np.repeat(c, DR)].reshape(n, DR).mean(1)
    return 1-np.trapz(C, dx=1/k, axis=1)
def changed(orders, ks):
    """Share of the replaced features whose drawn value really differs from the original one, per flow."""
    r = orders.shape[1]; S = np.argsort(orders, 2) < ks[:, None, None]; return ((V[:, :r] != X[:, None]) & S).sum((1, 2))/np.maximum(S.sum((1, 2)), 1)
rows = []; base = {}
def add(m, k, order, ks):
    # one explanation order, R marginal draws for the flips
    o = np.repeat(order[:, None], R, 1); e, _ = run(order[:, None], ks); _, f = run(o, ks); key = k if m != "Anchors" else "rule"
    if key not in base: a, b = run(perm, ks); base[key] = (p0-a.mean(1), b.mean(1), changed(perm, ks))
    rk = np.argsort(order, 1) < ks[:, None]
    rows.append(pd.DataFrame(dict(dataset=ds, model=kind, seed=seed, method=m, k=str(key), flow=np.arange(n), group=q.group.values, y=q.y.values, yhat=c, p0=p0, size=ks,
        ep=p0-e[:, 0], ep_rnd=base[key][0], flip=f.mean(1), flip_rnd=base[key][1], chg=changed(o, ks), chg_rnd=base[key][2], act=(rk*tw).sum(1)/np.maximum(ks, 1), t1=(rk*(tr_ == 1)).sum(1), t2=(rk*(tr_ == 2)).sum(1),
        dauc=dauc(order) if key == 10 else np.nan, dauc_rnd=dr if key == 10 else np.nan, filled=((np.abs(METH[m]) > 0).sum(1) < ks), precision=prec if m == "Anchors" else np.nan)))
dr = np.mean([dauc(perm[:, j]) for j in range(R)], 0)
for m, A in METH.items():
    order = np.argsort(-np.abs(A), 1, kind="stable")
    if m == "Anchors": add(m, None, order, (A != 0).sum(1))
    else:
        for k in KS: add(m, k, order, np.full(n, k))
out = pd.concat(rows); out.to_parquet(RUN/f"results/flow_{ds}_{kind}_{seed}.parquet")
print(ds, kind, seed, list(METH), "n", n, out[out.k.isin(["10", "rule"])].groupby("method")[["ep", "ep_rnd", "flip", "flip_rnd", "act"]].mean().round(3).to_dict("index"), flush=True)
