"""Build the two clean datasets. Usage: python build_data.py cic|ids"""
import sys, glob, json, re, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
RUN = Path(__file__).resolve().parents[1]; RAW = RUN/"raw"
SEED = 42; WINDOW = 5
clean = lambda c: re.sub(r"[^a-z0-9_]+", "", re.sub(r"[\s\-./]+", "_", c.strip().lower()))

def cic():
    B = RAW/"CIC IIoT dataset 2025/dataset/processed_files/all_attack_benign_samples"
    d = pd.concat([pd.read_csv(p, low_memory=False) for k in ("attack", "benign")
                   for p in sorted(glob.glob(f"{B}/{k}_data/{k}_samples_{WINDOW}sec.csv/*.csv"))], ignore_index=True)
    d.columns = [clean(c) for c in d.columns]
    lab = pd.Series(np.where(d.label1.eq("attack"), d.label2, "benign"))
    ts = pd.to_datetime(d.timestamp_start, utc=True)
    q = ts.groupby(d.label_full).transform(lambda s: (s-s.min())/max(s.max()-s.min(), pd.Timedelta("1ns")))
    split = pd.Series(np.select([q < .70, q < .85], ["train", "val"], "test"))
    feat = [c for c in d.columns if c.startswith(("network_", "log_")) and pd.api.types.is_numeric_dtype(d[c])]
    return d[feat].copy(), lab, split, d.label_full.astype(str), ts

def ids():
    d = pd.read_csv(glob.glob(f"{RAW}/IDS2025*/*/IDS2025.csv")[0], low_memory=False)
    d.columns = [clean(c) for c in d.columns]
    d = d.rename(columns={"flow_bytess": "flow_bytes_per_s", "flow_packetss": "flow_packets_per_s",
                          "fwd_packetss": "fwd_packets_per_s", "bwd_packetss": "bwd_packets_per_s"})
    lab = d.pop("newlabel").astype(str).str.strip().str.lower().replace({"normal": "benign"})
    group = pd.util.hash_pandas_object(d.drop(columns=["source_port", "destination_port"]), index=False).astype(str)
    d = d.drop(columns=["source_port"])
    # 20 grouped, stratified folds: 14 train, 3 validation, 3 test
    fold = np.empty(len(d), int)
    for i, (_, te) in enumerate(StratifiedGroupKFold(20, shuffle=True, random_state=SEED).split(d, lab, group)): fold[te] = i
    split = pd.Series(np.select([fold < 14, fold < 17], ["train", "val"], "test"))
    return d, lab, split, group, None

name = sys.argv[1]
X, y, split, group, ts = {"cic": cic, "ids": ids}[name]()
rep = {"raw_rows": len(X)}
X = X.replace([np.inf, -np.inf], np.nan).astype("float64")
tr = split.eq("train")
rep["missing_filled"] = int(X.isna().sum().sum())
X = X.fillna(X[tr].median())
const = [c for c in X if X.loc[tr, c].nunique() < 2]; X = X.drop(columns=const); rep["constant_on_train"] = const
# keep one copy of rows equal in all features and label; then drop validation/test rows whose features occur in an earlier part
X = X.astype("float32")
key = pd.util.hash_pandas_object(X, index=False)
dup = pd.DataFrame({"k": key, "y": y, "s": split}).duplicated()
a, b = set(key[split.eq("train")]), set(key[split.eq("val")])
leak = (split.ne("train") & key.isin(a)) | (split.eq("test") & key.isin(b))
# impossible values: a negative size, time, count or rate (a window of -1 is CICFlowMeter's mark for "not seen", so it stays)
neg = (X[[c for c in X if not c.startswith("init_win")]] < 0).any(axis=1) if name == "ids" else pd.Series(False, index=X.index)
keep = ~dup & ~leak & ~neg; rep["impossible_negative_rows_removed"] = {s: int((neg & ~dup & ~leak & split.eq(s)).sum()) for s in ("train", "val", "test")}
rep.update(duplicates_removed=int(dup.sum()), seen_in_earlier_part_removed=int((leak & ~dup).sum()))
D = X[keep].copy(); D["label"], D["split"], D["group"] = y[keep], split[keep], group[keep]
if ts is not None: D["ts"] = ts[keep]
D = D.reset_index(drop=True); feat = list(X.columns)
# ---- checks that must hold ----
k = pd.util.hash_pandas_object(D[feat], index=False); S = {s: set(k[D.split == s]) for s in ("train", "val", "test")}
assert not (S["train"] & S["test"] or S["train"] & S["val"] or S["val"] & S["test"]), "shared feature vectors"
assert D[feat].notna().all().all() and np.isfinite(D[feat].values).all()
assert all(D[D.split == s].label.nunique() == D.label.nunique() for s in S), "class missing in a split"
if name == "ids":
    G = {s: set(D.group[D.split == s]) for s in S}; assert not (G["train"] & G["test"] or G["train"] & G["val"] or G["val"] & G["test"])
else:
    o = D.groupby(["group", "split"]).ts.agg(["min", "max"]).unstack()
    w = pd.Timedelta(seconds=WINDOW)
    e = o["min"]["test"].dropna(); assert (o["max"]["train"].reindex(e.index).dropna() + w <= e.reindex(o["max"]["train"].reindex(e.index).dropna().index) + pd.Timedelta("1ms")).all(), "time overlap"
bad = [c for c in feat if re.search(r"mac(?!s_.*count)|device|ips_(all|src|dst)$|source_port|timestamp", c)]; assert not bad, bad
D.to_parquet(RUN/f"data/{name}.parquet")
rep.update(rows=len(D), n_features=len(feat), features=feat, split=D.split.value_counts().to_dict(),
           classes=pd.crosstab(D.label, D.split).assign(total=lambda t: t.sum(axis=1)).T.to_dict())
json.dump(rep, open(RUN/f"results/data_{name}.json", "w"), indent=1)
print({a: b for a, b in rep.items() if a not in ("features", "classes")}); print(pd.crosstab(D.label, D.split, margins=True))
