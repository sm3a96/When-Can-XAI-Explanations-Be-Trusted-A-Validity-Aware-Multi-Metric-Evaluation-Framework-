"""Train one model. Usage: python train.py <cic|ids> <model> <seed> [device]."""
import sys, json, time, numpy as np, torch, joblib
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support
from common import *
ds, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); dev = sys.argv[4] if len(sys.argv) > 4 else "cuda:0"
np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
d, feat, classes = load(ds); (Xt, yt), (Xv, yv), (Xe, ye) = (part(d, feat, s) for s in ("train", "val", "test")); info = {}
t0 = time.time()
if kind in CLASSICAL:
    from sklearn.tree import DecisionTreeClassifier; from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline; import xgboost as xgb
    m = {"DT": lambda: DecisionTreeClassifier(max_depth=20, min_samples_split=5, random_state=seed),
         "RF": lambda: RandomForestClassifier(100, min_samples_split=5, n_jobs=4, random_state=seed),
         "XGB": lambda: xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=.3, subsample=1.0, tree_method="hist", n_jobs=4, random_state=seed),
         "LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(solver="saga", C=1.0, max_iter=3000, random_state=seed))}[kind]()
    m.fit(Xt, yt)
    if kind == "LR": info["n_iter"] = int(m[-1].n_iter_.max())
    joblib.dump(m, RUN/f"models/{ds}_{kind}_{seed}.joblib")
else:
    net = build(kind, len(feat), len(classes)).to(dev); X = torch.tensor(Xt, device=dev); Y = torch.tensor(yt, device=dev)
    w = 1/np.sqrt(np.bincount(yt)); w = torch.tensor(w/w.sum()*len(classes), dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100); sc = torch.cuda.amp.GradScaler(); best, bad = -1, 0
    for ep in range(1, 101):
        net.train(); perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            j = perm[i:i+512]
            if len(j) < 2: continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"): l = loss_fn(net(X[j]), Y[j])
            sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
        sch.step(); f = f1_score(yv, Deep(net, dev).proba(Xv).argmax(1), average="macro")
        if f > best: best, bad, be = f, 0, ep; torch.save(dict(state=net.state_dict(), nf=len(feat), nc=len(classes)), RUN/f"models/{ds}_{kind}_{seed}.pt")
        else:
            bad += 1
            if bad >= 10: break
    info.update(best_epoch=be, epochs=ep)
fit_s = time.time()-t0
r = dict(dataset=ds, model=kind, seed=seed, fit_seconds=round(fit_s, 1), **info); M = get_model(ds, kind, seed, dev)
for s, X_, y_ in (("val", Xv, yv), ("test", Xe, ye)):
    p = M.proba(X_).argmax(1); P = precision_recall_fscore_support(y_, p, average="weighted", zero_division=0); b = classes.index("benign")
    r[s] = dict(n=len(y_), accuracy=accuracy_score(y_, p), precision_w=P[0], recall_w=P[1], f1_w=P[2], f1_macro=f1_score(y_, p, average="macro"),
                benign_flagged_as_attack=float((p[y_ == b] != b).mean()),
                per_class={c: dict(zip(("precision", "recall", "f1", "n"), map(float, q))) for c, q in zip(classes, zip(*precision_recall_fscore_support(y_, p, labels=range(len(classes)), zero_division=0)))})
json.dump(r, open(RUN/f"results/model_{ds}_{kind}_{seed}.json", "w"), indent=1)
print(ds, kind, seed, "macro", round(r["test"]["f1_macro"], 4), "weighted", round(r["test"]["f1_w"], 4), info, round(fit_s), "s")
