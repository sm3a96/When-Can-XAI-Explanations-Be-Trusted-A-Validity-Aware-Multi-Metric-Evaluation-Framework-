"""Why permutation importance is low or flat for a model. Usage: python perm_facts.py   (tree models, seed 42, validation part, same permutations as fic.py in number)
Writes results/T_perm.csv: share of features whose permutation costs < 0.001 macro F1, and share with a near-duplicate (|Spearman| >= 0.95 with another feature)."""
from scipy.stats import spearmanr; from sklearn.metrics import f1_score
from common import *
rows = []
for ds in ("cic", "ids"):
    d, feat, _ = load(ds); X, y = part(d, feat, "val"); p = len(feat); C = np.nan_to_num(np.abs(spearmanr(X)[0])); np.fill_diagonal(C, 0); dup = C.max(0) >= .95
    for kind in ("DT", "RF", "XGB"):
        M = get_model(ds, kind, 42, "cpu"); rng = np.random.default_rng(0); b0 = f1_score(y, M.proba(X).argmax(1), average="macro"); PI = np.zeros(p)
        if kind == "RF": M.m.n_jobs = 4
        for j in range(p):
            for _ in range(5): Z = X.copy(); Z[:, j] = rng.permutation(Z[:, j]); PI[j] += (b0-f1_score(y, M.proba(Z).argmax(1), average="macro"))/5
        rows.append(dict(dataset=ds, model=kind, features=p, val_f1=b0, below_001=int((PI < .001).sum()), near_duplicate=int(dup.sum()), below_and_dup=int(((PI < .001) & dup).sum()), max_drop=PI.max(), top=feat[int(PI.argmax())])); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RUN/"results/T_perm.csv", index=False)
