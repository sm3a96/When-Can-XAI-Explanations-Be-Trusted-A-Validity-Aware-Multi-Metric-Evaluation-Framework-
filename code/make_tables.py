"""All result tables of the paper and supplement, and the counts quoted in the text, from results/ only.
Writes tables/*.tex and results/facts.json. Usage: python make_tables.py"""
import glob, json; from common import *
OUT = RUN/"tables"; OUT.mkdir(exist_ok=True); MODELS = ["LR", "DT", "RF", "XGB", "Transformer", "BiLSTM"]; METH = ["SHAP", "LIME", "IG", "Attention", "Anchors"]; DS = dict(cic="CIC-IIoT-2025", ids="IDS2025-Balanced"); SH = dict(cic="CIC", ids="IDS2025")
E = pd.read_csv(RUN/"results/T_metrics.csv", dtype=dict(k=str)); M = E[E.k.isin(["10", "rule"])]; S = M[M.seed == 42].copy(); P = pd.read_csv(RUN/"results/T_performance.csv"); C = pd.read_csv(RUN/"results/T_method_tests.csv", dtype=dict(k=str))
FI = {(r["dataset"], r["model"], r["seed"]): r for r in map(lambda p: json.load(open(p)), glob.glob(str(RUN/"results/fic_*.json")))}; F = {}
def n(x, d=3, s=False): t = f"{abs(x):.{d}f}"; z = float(t) == 0; return ("$-$" if x < 0 and not z else "$+$" if s and not z else "")+t
b = lambda t, on: f"\\textbf{{{t}}}" if on else t
def write(name, head, body, cols, note=""): (OUT/f"{name}.tex").write_text("{\\color{blue}\n\\begin{tabular}{"+cols+"}\n\\toprule\n"+head+" \\\\\n\\midrule\n"+body+"\\bottomrule\n"+note+"\\end{tabular}}\n"); print(name)
def grid(cell, last=None):
    """one row per model, one column per method, the two datasets one below the other"""
    t = ""
    for ds in DATASETS:
        t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{{6+bool(last)}}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
        for m in MODELS:
            g = S[(S.dataset == ds) & (S.model == m)].set_index("method"); t += m+" & "+" & ".join(cell(g.loc[x], g) if x in g.index else "--" for x in METH)+(" & "+last(g) if last else "")+" \\\\\n"
    return t
H = "\\textbf{Model} & "+" & ".join(f"\\textbf{{{m}}}" for m in METH)
# 1 classifiers: main seed, and the range of macro F1 over the three seeds
t = ""
for ds in DATASETS:
    t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{6}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    q = P[(P.dataset == ds) & (P.seed == 42)].set_index("model")
    for m in MODELS: r = q.loc[m]; f = P[(P.dataset == ds) & (P.model == m)].f1_macro; t += f"{m} & "+" & ".join(b(n(r[c]), r[c] == (q[c].min() if c[0] == 'b' else q[c].max())) for c in ("accuracy", "f1_w", "f1_macro"))+f" & {f.min():.3f}--{f.max():.3f} & "+b(f"{100*r.benign_flagged_as_attack:.1f}", r.benign_flagged_as_attack == q.benign_flagged_as_attack.min())+" \\\\\n"
write("tab_performance", "\\textbf{Model} & \\textbf{Acc.} & \\textbf{F1 (wtd.)} & \\textbf{Macro F1} & \\textbf{3 seeds} & \\textbf{FPR (\\%)}", t, "lccccc")
# 2 EP grid: gain over random and Cohen's d; best method of the row in bold; dagger = interval not above zero
write("tab_ep", H, grid(lambda r, g: b(n(r.dep), r.dep == g.dep.max())+("" if r.lo > 0 else "$^\\dagger$")+f" ({n(r.d_pooled, 2)})"), "lccccc")
# 3 SHAP minus LIME at each depth
t = ""; Q = C[(C.seed == 42) & (C.a == "LIME") & (C.b == "SHAP")]
for ds in DATASETS:
    t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{6}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    for m in MODELS:
        g = Q[(Q.dataset == ds) & (Q.model == m)]; e = g[g.metric == "ep"].set_index("k"); fl = g[g.metric == "flip"].set_index("k").loc["10"]
        t += m+" & "+" & ".join(n(-e.loc[k, "diff"], s=True)+("$^*$" if e.loc[k, "p_holm"] < .05 else "") for k in ("5", "10", "15", "20"))+" & "+n(-fl["diff"], s=True)+("$^*$" if fl.p_holm < .05 else "")+" \\\\\n"
write("tab_shap_lime", " & \\multicolumn{4}{c}{\\textbf{EP}} & \\textbf{Flip rate} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\n\\textbf{Model} & $k=5$ & $k=10$ & $k=15$ & $k=20$ & $k=10$", t, "lccccc")
# 4 ACT margin; bold = interval above zero
write("tab_act", H, grid(lambda r, g: b(n(r.act6-r.act6_rnd, s=True), r.dact6_lo > 0)), "lccccc")
# 5 flips: method, and the random rate for sets of ten
write("tab_ea", H+" & \\textbf{Random}", grid(lambda r, g: b(n(r.flip), r.flip == g.flip.max())+(f" ({n(r.flip_rnd)})" if r.name == "Anchors" else ""), lambda g: n(g.loc["SHAP"].flip_rnd)), "lcccccc")
# 6 agreement
t = ""
for ds in DATASETS:
    t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{8}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    for m in MODELS:
        r = FI[ds, m, 42]; p = r["pairs"]["SHAP-LIME"]; j = r["top10_jaccard"]["SHAP-LIME"]; ci = r.get("shap_lime_ci", [np.nan]*2)
        t += f"{m} & {n(p['rho'])} & [{n(ci[0], 2)}, {n(ci[1], 2)}] & {p['top10']} & {n(j['same_flow'])} & {n(j['other_flow'])} & {n(r['perm_importance']['SHAP'])} & {n(r['perm_importance']['LIME'])} \\\\\n"
write("tab_fic", " & \\multicolumn{3}{c}{\\textbf{SHAP--LIME}} & \\multicolumn{2}{c}{\\textbf{Overlap per flow}} & \\multicolumn{2}{c}{\\textbf{$\\rho_\\text{val}$}} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n\\textbf{Model} & $\\rho$ & 95\\% CI & Top 10 & Same & Other & SHAP & LIME", t, "lccccccc")
# 7 deep models: FIC over four methods, consensus count, pairs
t = ""
for ds in DATASETS:
    for m in ("Transformer", "BiLSTM"):
        r = FI[ds, m, 42]; p = r["pairs"]; t += f"{SH[ds]} & {m} & {n(np.mean([v['rho'] for v in p.values()]))} & {len(set.intersection(*[set(x) for x in r['top10'].values()]))} & "+" & ".join(n(p[k]["rho"], 2) for k in ("SHAP-LIME", "SHAP-IG", "SHAP-Attention", "LIME-IG", "LIME-Attention", "IG-Attention"))+" \\\\\n"
write("tab_fic_deep", "\\textbf{Dataset} & \\textbf{Model} & \\textbf{FIC} & $n_c$ & S--L & S--IG & S--A & L--IG & L--A & IG--A", t, "llcccccccc")
# 8 interactions
esc = lambda s: s.replace("network_", "").replace("_", "\\_"); t = ""
for ds in DATASETS:
    I = json.load(open(RUN/f"results/interactions_{ds}.json")); F[f"inter_{ds}"] = I; t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{4}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    for i, p in enumerate(I["pairs"][:5]): t += f"{i+1} & {esc(p['a'])} ({p['rank_a']}) & {esc(p['b'])} ({p['rank_b']}) & {n(p['strength'])} \\\\\n"
write("tab_interactions", "\\textbf{Rank} & \\textbf{Feature 1 (SHAP rank)} & \\textbf{Feature 2 (SHAP rank)} & \\textbf{Strength}", t, "cllc")
# 9 time per explanation
TT = [json.load(open(p)) for p in glob.glob(str(RUN/"results/timing_*.json"))]
if len(TT) == 44:
    T = {(r["dataset"], r["model"], r["method"]): r["median"] for r in TT}; w = lambda v: "$<$0.001" if v < .0005 else f"{v:.3f}" if v < 1 else f"{v:.1f}"; t = ""
    for ds in DATASETS:
        t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{6}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"+"".join(m+" & "+" & ".join(b(w(T[ds, m, x]), T[ds, m, x] <= .36) if (ds, m, x) in T else "--" for x in METH)+" \\\\\n" for m in MODELS)
    write("tab_timing", H, t, "lccccc"); F["timing_ok"] = {x: f"{sum(v <= .36 for k, v in T.items() if k[2] == x)}/{sum(k[2] == x for k in T)}" for x in METH}; F["timing_range"] = {f"{x} {'deep' if d else 'classical'}": [min(v), max(v)] for x in METH for d in (0, 1) for v in [[v for k, v in T.items() if k[2] == x and (k[1] in ("Transformer", "BiLSTM")) == bool(d)]] if v}
# detection rules on the features a method names; dagger = not above the 95th percentile of the 50 random sets (mean F1 over the same classes)
U = pd.read_csv(RUN/"results/T_rules.csv"); rn = U[U.method == "random"].copy(); rn["i"] = rn.groupby(["dataset", "cls"]).cumcount(); rn = rn.pivot_table(index=["dataset", "i"], columns="cls", values="f1"); t = ""; F["rules"] = {}
def cell(ds, m, x, best):
    g = U[(U.dataset == ds) & (U.model == m) & (U.method == x)]
    if not len(g): return "--"
    v = g.f1.mean(); q = rn.loc[ds][list(g.cls)].mean(axis=1); F["rules"][f"{ds} {m} {x}"] = [v, q.mean(), len(g), q.quantile(.95)]; return b(n(v), np.isclose(v, best))+("" if v > q.quantile(.95) else "$^\\dagger$")
for m in MODELS: t += m+" & "+" & ".join(cell(ds, m, x, U[(U.dataset == ds) & (U.model == m)].groupby("method").f1.mean().max()) for ds in DATASETS for x in METH[:4])+" \\\\\n"
ra = {ds: rn.loc[ds][[c for c in rn if c in set(U[U.dataset == ds].cls)]].mean(axis=1) for ds in DATASETS}
for lab, fn in (("Random features, mean", lambda d: ra[d].mean()), ("Random features, 95th percentile", lambda d: ra[d].quantile(.95)), ("All Tier-1 and Tier-2", lambda d: U[(U.dataset == d) & (U.method == "all actionable")].f1.mean())): t += ("\\midrule\n" if "mean" in lab else "")+lab+"".join(f" & \\multicolumn{{4}}{{c}}{{{n(fn(ds))}}}" for ds in DATASETS)+" \\\\\n"
write("tab_rules", " & \\multicolumn{4}{c}{\\textbf{CIC-IIoT-2025}} & \\multicolumn{4}{c}{\\textbf{IDS2025-Balanced}} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n\\textbf{Model} & "+" & ".join(["SHAP & LIME & IG & Attention"]*2), t, "lcccccccc")
# supplement: full map per dataset
S["ord"] = S.model.map(MODELS.index)*10+S.method.map(METH.index)
for ds in DATASETS:
    t = ""; last = None
    for _, r in S[S.dataset == ds].sort_values("ord").iterrows():
        t += ("\\midrule\n" if last not in (None, r.model) else "")+f"{r.model} & {r.method} & {n(r.dep)} & [{n(r.lo)}, {n(r.hi)}] & {n(r.d_pooled, 2)} & {n(r.flip)} & {n(r.flip_rnd)} & "+(f"{n(r.dauc)} & {n(r.dauc_rnd)}" if r.method != "Anchors" else "-- & --")+f" & {n(r.act6)} & {100*r.changed:.0f} & $\\mathcal{{{'I' if r.cls in 'NB' else r.cls}}}$ \\\\\n"; last = r.model
    write(f"tab_full_{ds}", "\\textbf{Model} & \\textbf{Method} & $\\Delta_\\text{EP}$ & \\textbf{95\\% CI} & $d$ & \\textbf{Flip} & \\textbf{Rnd} & \\textbf{D-AUC} & \\textbf{Rnd} & \\textbf{ACT} & \\textbf{Changed (\\%)} & \\textbf{Class}", t, "llcccccccccc")
t = "".join(f"{m} & "+" & ".join(str(int((g.cls == c).sum())) for c in "RW")+f" & {int(((g.cls == 'W') & (g.outcome != 'above')).sum())} & {len(g)} \\\\\n" for m in METH for g in [S[S.method == m]])+f"\\midrule\nTotal & {(S.cls == 'R').sum()} & {(S.cls == 'W').sum()} & {((S.cls == 'W') & (S.outcome != 'above')).sum()} & {len(S)} \\\\\n"
write("tab_validity", "\\textbf{Method} & $\\mathcal{R}$ & $\\mathcal{W}$ & $\\mathcal{W}$, not above random & \\textbf{Total}", t, "lcccc")
# supplement: three seeds
t = ""
for ds in DATASETS:
    t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{5}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    for m in MODELS:
        c = []
        for x in METH[:4]:
            g = M[(M.dataset == ds) & (M.model == m) & (M.method == x)].sort_values("seed"); c.append(" / ".join(n(r.dep, 2)+("" if r.lo > 0 else "$^\\dagger$") for _, r in g.iterrows()) or "--")
        t += m+" & "+" & ".join(c)+" \\\\\n"
write("tab_seeds", "\\textbf{Model} & "+" & ".join(f"\\textbf{{{m}}}" for m in METH[:4]), t, "lcccc")
# supplement: LIME seeds
L = {(ds, m): json.load(open(RUN/f"results/lime_stability_{ds}_{m}.json")) for ds in DATASETS for m in MODELS}
write("tab_lime", "\\textbf{Model} & \\textbf{CIC-IIoT-2025} & \\textbf{IDS2025-Balanced}", "".join(f"{m} & "+" & ".join(f"{n(r['jaccard'], 2)} [{n(r['ci'][0], 2)}, {n(r['ci'][1], 2)}]" for r in (L["cic", m], L["ids", m]))+" \\\\\n" for m in MODELS), "lcc")
# supplement: per class, SHAP and LIME gain on the strongest model
PC = pd.read_csv(RUN/"results/T_per_class.csv"); PC = PC[(PC.seed == 42) & (PC.model == "XGB")]; t = ""
for ds in DATASETS:
    cl = load(ds)[2]; pr = json.load(open(RUN/f"results/model_{ds}_XGB_42.json"))["test"]; t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{4}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    for y in sorted(PC[PC.dataset == ds].y.unique()):
        g = PC[(PC.dataset == ds) & (PC.y == y)].set_index("method"); t += str(cl[int(y)]).replace("_", "\\_")+f" & {int(g.loc['SHAP', 'n'])} & {n(g.loc['SHAP', 'dep'])} & {n(g.loc['LIME', 'dep'])} \\\\\n"
write("tab_class", "\\textbf{Class} & $n$ & \\textbf{SHAP} & \\textbf{LIME}", t, "lccc")
# fills: does the EP outcome depend on the replacement value
Z = pd.concat([pd.read_csv(f) for f in glob.glob(str(RUN/"results/fills_*.csv"))]); assert len(glob.glob(str(RUN/"results/fills_*.csv"))) == 36
Z = Z.merge(P[["dataset", "model", "seed", "f1_macro"]]); Z["strong"] = Z.f1_macro >= .9; FL = ["mean", "median", "zero", "draw"]; mk = lambda r: n(r.value)+("" if r.lo > 0 else "$^\\dagger$"); gz = Z[(Z.what == "gain")]; z42 = gz[gz.seed == 42]
for ds in DATASETS:
    t = ""; last = None
    for m in MODELS:
        for x in METH[:3]+["IG-mean"]+METH[3:]:
            g = z42[(z42.dataset == ds) & (z42.model == m) & (z42.method == x)].set_index("fill")
            if len(g): t += ("\\midrule\n" if last not in (None, m) else "")+f"{m} & {x.replace('IG-mean', 'IG, mean baseline')} & "+" & ".join(mk(g.loc[f]) for f in FL)+" \\\\\n"; last = m
    write(f"tab_fills_{ds}", "\\textbf{Model} & \\textbf{Method} & \\textbf{Mean} & \\textbf{Median} & \\textbf{Zero} & \\textbf{Draws}", t, "llcccc")
t = ""
for ds in DATASETS:
    for m in ("Transformer", "BiLSTM"):
        for x, nm in (("IG", "zero"), ("IG-mean", "mean")): t += (f"{SH[ds]} & {m}" if x == "IG" else " & ")+f" & {nm} & "+" & ".join(mk(gz[(gz.dataset == ds) & (gz.model == m) & (gz.method == x) & (gz.fill == f) & (gz.seed == s)].iloc[0]) for f in ("mean", "zero") for s in SEEDS)+" \\\\\n"
write("tab_ig", " & & \\textbf{IG} & \\multicolumn{3}{c}{\\textbf{EP fills with the mean}} & \\multicolumn{3}{c}{\\textbf{EP fills with zero}} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n\\textbf{Dataset} & \\textbf{Model} & \\textbf{baseline} & 42 & 123 & 999 & 42 & 123 & 999", t, "lllcccccc")
oz = Z[(Z.what == "own minus class list") & (Z.seed == 42) & Z.method.isin(["SHAP", "LIME"])]; t = ""
for ds in DATASETS:
    t += ("\\midrule\n" if ds == "ids" else "")+f"\\multicolumn{{9}}{{l}}{{\\textit{{{DS[ds]}}}}} \\\\\n"
    for m in MODELS: t += m+" & "+" & ".join(mk(oz[(oz.dataset == ds) & (oz.model == m) & (oz.method == x) & (oz.fill == f)].iloc[0]) for x in ("SHAP", "LIME") for f in FL)+" \\\\\n"
write("tab_own", " & \\multicolumn{4}{c}{\\textbf{SHAP}} & \\multicolumn{4}{c}{\\textbf{LIME}} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n\\textbf{Model} & Mean & Median & Zero & Draws & Mean & Median & Zero & Draws", t, "lcccccccc")
pz = gz[gz.method != "IG-mean"]; pv = z42[z42.method.isin(["SHAP", "LIME"])].pivot_table(index=["dataset", "model", "fill"], columns="method", values="value")
F |= dict(fill_pass_strong_42={f: f"{int((g.lo > 0).sum())}/{len(g)}" for f, g in pz[(pz.seed == 42) & pz.strong].groupby("fill")}, fill_pass_all_42={f: f"{int((g.lo > 0).sum())}/{len(g)}" for f, g in pz[pz.seed == 42].groupby("fill")}, fill_pass_strong_3seeds={f: f"{int((g.lo > 0).sum())}/{len(g)}" for f, g in pz[pz.strong & (pz.method != "Anchors")].groupby("fill")},
    fill_fail=pz[~(pz.lo > 0)][["dataset", "model", "seed", "method", "fill", "value"]].values.tolist(), shap_above_lime_fill={f: int((g.SHAP > g.LIME).sum()) for f, g in pv.groupby("fill")}, shap_below_lime=pv[pv.SHAP <= pv.LIME].reset_index().values.tolist(),
    shap_best_fill={f: int(sum(h.loc[h.value.idxmax()].method == "SHAP" for _, h in g.groupby(["dataset", "model"]))) for f, g in pz[pz.seed == 42].reset_index(drop=True).groupby("fill")},
    own={m: dict(better=int((g.lo > 0).sum()), worse=int((g.hi < 0).sum()), of=len(g), median=float(g.value.median()), max=float(g.value.max()), min=float(g.value.min())) for m, g in oz.groupby("method")}, own_by_fill={f"{m} {f}": [int((g.lo > 0).sum()), int((g.hi < 0).sum()), float(g.value.median())] for (m, f), g in oz.groupby(["method", "fill"])}, gain_median={m: float(g.value.median()) for m, g in z42[z42.method.isin(["SHAP", "LIME"])].groupby("method")})
# counts for the text
up, act, ea = S.lo > 0, S.dact6_lo > 0, S.dflip_lo > 0; R = S.cls == "R"; rk = M[M.k == "10"]; ok = rk[rk.precondition == "pass"]; al = E[E.k.isin(["5", "10", "15", "20"]) & (E.seed == 42)]
F |= dict(total=len(S), R=int(R.sum()), W=int((S.cls == "W").sum()), W_outcomes=S[S.cls == "W"].outcome.value_counts().to_dict(), fails=S[~up][["dataset", "model", "method"]].values.tolist(), all_four=int((R & act & ea).sum()), reliable_not_act=S[R & ~act][["dataset", "model", "method"]].values.tolist(), ea_pass=int(ea.sum()), ea_pass_ep_fail=int((ea & ~up).sum()), dauc_pass=f"{int((S.ddauc_lo > 0).sum())}/{int(S.ddauc_lo.notna().sum())}",
    three_seeds_strong=len(ok), three_seeds_above=int((ok.lo > 0).sum()), three_seeds_fail=ok[~(ok.lo > 0)][["dataset", "model", "seed", "method", "outcome"]].values.tolist(), depth_fail_strong=al[(al.precondition == "pass") & ~(al.lo > 0)][["dataset", "model", "method", "k"]].values.tolist(),
    act_above={f"{d} {m}": int(v) for (d, m), v in act.groupby([S.dataset, S.method]).sum().items()}, act_sens={w: int((S[f"dact{w}_lo"] > 0).sum()) for w in (4, 6, 8)}, act_lime={w: int((S[S.method == "LIME"][f"dact{w}_lo"] > 0).sum()) for w in (4, 6, 8)}, changed={m: [float(g.changed.min()), float(g.changed.max())] for m, g in S.groupby("method")}, changed_rnd=[float(S.changed_rnd.min()), float(S.changed_rnd.max())],
    shap_best_ep=int(sum(g.loc[g.dep.idxmax()].method == "SHAP" for _, g in S.groupby(["dataset", "model"]))), shap_best_flip=int(sum(g.loc[g.flip.idxmax()].method == "SHAP" for _, g in S.groupby(["dataset", "model"]))), cutoffs=pd.read_csv(RUN/"results/T_cutoffs.csv").to_dict("records"),
    fic_range=[min(r["pairs"]["SHAP-LIME"]["rho"] for k, r in FI.items() if k[2] == 42), max(r["pairs"]["SHAP-LIME"]["rho"] for k, r in FI.items() if k[2] == 42)], fic_null=max(r["null95"] for r in FI.values()), fic_above_null=sum(r["pairs"]["SHAP-LIME"]["rho"] > r["null95"] for k, r in FI.items() if k[2] == 42),
    overlap_gap=[min(v), max(v)] if (v := [j["same_flow"]-j["other_flow"] for k, r in FI.items() if k[2] == 42 for j in [r["top10_jaccard"]["SHAP-LIME"]]]) else None, pi_shap_beats_lime=sum(r["perm_importance"]["SHAP"] > r["perm_importance"]["LIME"] for k, r in FI.items() if k[2] == 42), mdi={f"{k[0]} {k[1]}": r["mdi"] for k, r in FI.items() if k[2] == 42 and "mdi" in r}, lime_seeds=[min(r["jaccard"] for r in L.values()), max(r["jaccard"] for r in L.values())],
    anchors_095=[float(S.rules_at_095.min()), float(S.rules_at_095.max())], anchors_len=[float(S[S.method == "Anchors"].rule_len.min()), float(S[S.method == "Anchors"].rule_len.max())])
q = pd.read_csv(RUN/"results/T_sample_size.csv"); q = q[q.full == "above"]; F["sample_size"] = {int(k): dict(mean=float(g.same.mean()), min=float(g.same.min()), configs=len(g)) for k, g in q.groupby("n")}
g_ = np.load(glob.glob(str(RUN/"explanations/*_IG_42_*.npz"))[0]); F["ig_gap_over_5pct"] = {Path(p).name.split("_IG_")[0]+" "+p.split("_IG_")[1].split("_")[0]: int((np.load(p)["gap"] > .05).sum()) for p in sorted(glob.glob(str(RUN/"explanations/*_IG_*.npz")))}
json.dump(F, open(RUN/"results/facts.json", "w"), indent=1, default=str); print("facts")
