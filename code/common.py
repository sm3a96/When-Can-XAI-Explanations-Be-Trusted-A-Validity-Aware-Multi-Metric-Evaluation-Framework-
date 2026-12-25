"""Shared paths, data loading and one predict interface for all six models."""
import joblib, numpy as np, pandas as pd, torch
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
from model_definitions import FeatureTokenizerTransformer, LSTMClassifier
SEEDS = (42, 123, 999); DATASETS = ("cic", "ids"); CLASSICAL = ("LR", "DT", "RF", "XGB"); DEEP = ("Transformer", "BiLSTM")
META = ("label", "split", "group", "ts")
CFG = {"Transformer": dict(d_model=64, n_heads=4, n_layers=2, dropout=.1),
       "BiLSTM": dict(hidden_size=64, n_layers=2, dropout=.3, bidirectional=True)}

def expected(kind, seed):
    """Methods that must be on disk for a model and training seed (Anchors: main seed only)."""
    return ["SHAP", "LIME"] + (["IG", "Attention"] if kind in DEEP else []) + (["Anchors"] if seed == 42 else [])

def load(ds):
    d = pd.read_parquet(RUN/f"data/{ds}.parquet"); feat = [c for c in d if c not in META]
    classes = sorted(d.label.unique()); d["y"] = d.label.map({c: i for i, c in enumerate(classes)})
    return d, feat, classes

def part(d, feat, s):
    q = d[d.split == s]; return q[feat].values.astype(np.float32), q.y.values

class Deep:
    """Eval-mode wrapper; proba() takes and returns numpy."""
    def __init__(self, net, device): self.net, self.device = net.eval().to(device), device
    @torch.no_grad()
    def proba(self, X, bs=16384):
        X = torch.as_tensor(np.asarray(X, np.float32)); out = []
        for i in range(0, len(X), bs):
            with torch.autocast("cuda", enabled=self.device != "cpu"):
                o = self.net(X[i:i+bs].to(self.device, non_blocking=True))
            out.append(torch.softmax(o.float(), 1).cpu())
        return torch.cat(out).numpy()

class Classical:
    def __init__(self, m): self.m = m
    def proba(self, X): return self.m.predict_proba(np.asarray(X, np.float32))

def slog(x): return torch.sign(x)*torch.log1p(torch.abs(x))

class LogInput(torch.nn.Module):
    """Signed log of the raw features, then the network. Callers always pass raw features."""
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): return self.net(slog(x))
    @torch.no_grad()
    def attention(self, x):
        """BiLSTM: its feature-attention weights. Transformer: CLS-to-feature weights the layers really use
        (after the pre-normalisation), averaged over heads and layers."""
        n, x = self.net, slog(x)
        if isinstance(n, LSTMClassifier): return n.get_attention_weights(x)
        x = n.input_norm(x); t = torch.stack([e(x[:, i:i+1]) for i, e in enumerate(n.feature_embeddings)], 1)
        t = torch.cat([n.cls_token.expand(len(x), -1, -1), t], 1); W = []
        for l in n.transformer.layers:
            q = l.norm1(t); W.append(l.self_attn(q, q, q, need_weights=True, average_attn_weights=True)[1][:, 0, 1:]); t = l(t)
        return torch.stack(W).mean(0).cpu().numpy()

def build(kind, nf, nc):
    return LogInput((FeatureTokenizerTransformer if kind == "Transformer" else LSTMClassifier)(nf, nc, **CFG[kind]))

def get_model(ds, kind, seed, device="cuda:0"):
    if kind in CLASSICAL: return Classical(joblib.load(RUN/f"models/{ds}_{kind}_{seed}.joblib"))
    c = torch.load(RUN/f"models/{ds}_{kind}_{seed}.pt", map_location="cpu", weights_only=True)
    n = build(kind, c["nf"], c["nc"]); n.load_state_dict(c["state"]); return Deep(n, device)

def sample(ds, per_class=50, seed=42):
    """Class-stratified test flows, the same for every method, model and training seed."""
    d, feat, classes = load(ds); t = d[d.split == "test"]
    q = pd.concat([g.sample(min(per_class, len(g)), random_state=seed) for _, g in t.groupby("label")])
    return q, feat, classes, d[d.split == "train"]
