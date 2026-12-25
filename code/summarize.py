"""Validity map, method comparisons and summary tables from the per-flow files. Usage: python summarize.py
Unit of resampling: the capture on CIC-IIoT-2025, the flow group on IDS2025."""
import glob, json, sys; from itertools import combinations
from common import *; from scipy.stats import wilcoxon
B = 2000
F = pd.concat([pd.read_parquet(f) for f in glob.glob(str(RUN/"results/flow_*.parquet"))], ignore_index=True)
F["dep"] = F.ep-F.ep_rnd; F["dflip"] = F.flip-F.flip_rnd; F["ddauc"] = F.dauc-F.dauc_rnd
PERF = pd.DataFrame([dict(dataset=r["dataset"], model=r["model"], seed=r["seed"], fit_seconds=r["fit_seconds"], **{k: r["test"][k] for k in ("accuracy", "precision_w", "recall_w", "f1_w", "f1_macro", "benign_flagged_as_attack")})
                     for r in map(lambda p: json.load(open(p)), glob.glob(str(RUN/"results/model_*.json")))])
PERF.to_csv(RUN/"results/T_performance.csv", index=False); MF = PERF.set_index(["dataset", "model", "seed"]).f1_macro
def boot(x, g, seed=0):
    """95% percentile interval of the mean, resampling whole groups."""
    c = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(g))).groupby("g").x.agg(["sum", "size"]).values
    i = np.random.default_rng(seed).integers(0, len(c), (B, len(c))); s = c[i].sum(1); return np.percentile(s[:, 0]/s[:, 1], [2.5, 97.5])
def outcome(lo, hi): return "above" if lo > 0 else "below" if hi < 0 else "not separable"
from tiers import tier
T = {ds: np.array([tier(f) for f in load(ds)[1]]) for ds in DATASETS}; base = lambda ds, w: ((T[ds] == 1).sum()+w*(T[ds] == 2).sum())/len(T[ds])
rows = []
for (ds, m, sd, me, k), g in F.groupby(["dataset", "model", "seed", "method", "k"]):
    lo, hi = boot(g.dep, g.group); xl, xh = boot(g.ep, g.group); fl, fh = boot(g.dflip, g.group); mf = MF[ds, m, sd]; n = len(g)
    rows.append(dict(dataset=ds, model=m, seed=sd, method=me, k=k, n=n, groups=g.group.nunique(), f1_macro=mf, ep=g.ep.mean(), ep_rnd=g.ep_rnd.mean(), dep=g.dep.mean(), lo=lo, hi=hi, ep_lo=xl, ep_hi=xh,
        d_paired=g.dep.mean()/g.dep.std(ddof=1), d_pooled=g.dep.mean()/np.sqrt((g.ep.var(ddof=1)+g.ep_rnd.var(ddof=1))/2), flip=g.flip.mean(), flip_rnd=g.flip_rnd.mean(), dflip_lo=fl, dflip_hi=fh,
        dauc=g.dauc.mean(), dauc_rnd=g.dauc_rnd.mean(), **dict(zip(("ddauc_lo", "ddauc_hi"), boot(g.ddauc, g.group) if k == "10" else (np.nan, np.nan))),
        **{f"act{int(w*10)}": ((g.t1+w*g.t2)/g["size"].clip(lower=1)).mean() for w in (.4, .6, .8)}, **{f"act{int(w*10)}_rnd": base(ds, w) for w in (.4, .6, .8)},
        **{f"dact{int(w*10)}_{e}": v for w in (.4, .6, .8) for e, v in zip(("lo", "hi"), boot((g.t1+w*g.t2)/g["size"].clip(lower=1)-base(ds, w), g.group))}, rules_at_095=(g.precision >= .95).mean() if me == "Anchors" else np.nan, rule_len=g["size"].mean(), changed=g.chg.mean(), changed_rnd=g.chg_rnd.mean(), filled=g.filled.mean(),
        precondition="pass" if mf >= .9 and n >= 100 else "weak model" if mf < .9 else "few flows", outcome=outcome(lo, hi)))
E = pd.DataFrame(rows); E["cls"] = np.where(E.precondition != "pass", np.where(E.precondition == "weak model", "W", "I"), E.outcome.map({"above": "R", "not separable": "N", "below": "B"}))
E.to_csv(RUN/"results/T_metrics.csv", index=False)
main = E[E.k.isin(["10", "rule"])]
assert len(main[main.seed == 42]) == 44, len(main[main.seed == 42])   # 8 classical models x 3 methods + 4 deep models x 5 methods
# cut-off study: what each rule removes, main seed
cut = [dict(f1_cut=a, n_cut=b, passed=int(((s.f1_macro >= a) & (s.n >= b)).sum()), reliable=int(((s.f1_macro >= a) & (s.n >= b) & (s.outcome == "above")).sum()), total=len(s)) for s in [main[main.seed == 42]] for a in (.8, .85, .9, .95) for b in (100,)]
pd.DataFrame(cut).to_csv(RUN/"results/T_cutoffs.csv", index=False)
# how many flows are enough: draw n flows, repeat the test, count how often the full-sample outcome comes back
N = []
for (ds, m, me), g in F[(F.seed == 42) & F.k.isin(["10", "rule"])].groupby(["dataset", "model", "method"]):
    full = outcome(*boot(g.dep, g.group)); rg = np.random.default_rng(1)
    for n in (25, 50, 100, 200):
        o = [outcome(*boot(h.dep, h.group, r)) for r in range(100) for h in [g.iloc[rg.choice(len(g), n, replace=False)]]]
        N.append(dict(dataset=ds, model=m, method=me, n=n, full=full, same=np.mean([x == full for x in o]), above=np.mean([x == "above" for x in o]), below=np.mean([x == "below" for x in o])))
pd.DataFrame(N).to_csv(RUN/"results/T_sample_size.csv", index=False)
A = F[F.method == "Anchors"].assign(ok=lambda q: q.precision >= .95).groupby(["dataset", "model", "ok"]).agg(n=("ep", "size"), rule_len=("size", "mean"), ep=("ep", "mean"), dep=("dep", "mean"), flip=("flip", "mean"), flip_rnd=("flip_rnd", "mean")); A.to_csv(RUN/"results/T_anchors.csv")
# method against method, same flows: group-level mean difference, Wilcoxon on group means, Holm over the whole family
C = []
for (ds, m, sd, k), g in F[F.k != "rule"].groupby(["dataset", "model", "seed", "k"]):
    W = {v: g.pivot(index="flow", columns="method", values=v) for v in ("ep", "flip")}; gr = g.drop_duplicates("flow").set_index("flow").group
    for a, b in combinations(W["ep"].columns, 2):
        for v in ("ep", "flip"):
            x = W[v][a]-W[v][b]; lo, hi = boot(x, gr.loc[x.index]); u = x.groupby(gr).mean(); p = wilcoxon(u).pvalue if (u != 0).any() else 1.
            C.append(dict(dataset=ds, model=m, seed=sd, k=k, metric=v, a=a, b=b, win_a=(x > 1e-6).mean(), win_b=(x < -1e-6).mean(), tie=(x.abs() <= 1e-6).mean(), diff=x.mean(), diff_group=u.mean(), lo=lo, hi=hi, p=p))
C = pd.DataFrame(C); C["p_holm"] = np.nan
for _, i in C.groupby(["seed", "metric"]).groups.items():
    p = C.loc[i, "p"].sort_values(); C.loc[p.index, "p_holm"] = np.minimum(1, np.maximum.accumulate(p.values*np.arange(len(p), 0, -1)))
C.to_csv(RUN/"results/T_method_tests.csv", index=False)
# per class, main depth
F[F.k.isin(["10", "rule"])].groupby(["dataset", "model", "seed", "method", "y"]).agg(n=("ep", "size"), dep=("dep", "mean"), flip=("flip", "mean"), flip_rnd=("flip_rnd", "mean")).reset_index().to_csv(RUN/"results/T_per_class.csv", index=False)
print("configs per seed", main.groupby("seed").size().to_dict()); print(main[main.seed == 42].groupby(["dataset", "cls"]).size().unstack(fill_value=0))
