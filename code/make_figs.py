"""All result figures of the paper, from results/ only. Usage: python make_figs.py"""
import glob, json; from common import *; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = RUN/"figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .3, "axes.linewidth": .9, "legend.framealpha": .95, "pdf.fonttype": 42, "savefig.dpi": 300, "hatch.linewidth": .7})
COL = dict(SHAP="#1f77b4", LIME="#ff7f0e", Anchors="#2ca02c", IG="#9467bd", Attention="#8c564b"); MK = dict(SHAP="o", LIME="s", Anchors="^", IG="D", Attention="v"); LS = dict(SHAP="-", LIME="--", IG="-.", Attention=":")
MODELS = ["LR", "DT", "RF", "XGB", "Transformer", "BiLSTM"]; NAME = dict(cic="CIC-IIoT-2025", ids="IDS2025-Balanced")
E = pd.read_csv(RUN/"results/T_metrics.csv"); E["k"] = E.k.astype(str); M = E[(E.seed == 42) & E.k.isin(["10", "rule"])]
Patch = matplotlib.patches.Patch
def save(f, n): f.savefig(OUT/f"{n}.pdf", bbox_inches="tight"); f.savefig(OUT/f"{n}.png", bbox_inches="tight"); plt.close(f); print(n)
def bars(a, T, col, lo=None, hi=None, ref=None):
    """grouped bars, one group per model and one bar per method; hatched = base model below 90% macro F1"""
    p, mid = 0, []
    for m in MODELS:
        g = T[T.model == m].set_index("method"); ms = [x for x in COL if x in g.index]; mid.append(p+(len(ms)-1)/2)
        for x in ms:
            r = g.loc[x]; weak = m in ("LR", "BiLSTM")
            a.bar(p, r[col], 1, color=COL[x], edgecolor="black", lw=.7, alpha=.55 if weak else 1, hatch="///" if weak else None, zorder=2)
            if ref: a.bar(p, r[ref], 1, color="#d9d9d9", edgecolor="black", lw=.7, zorder=3)
            if lo: a.errorbar(p, r[col], yerr=[[r[col]-r[lo]], [r[hi]-r[col]]], color="black", lw=1, capsize=2, zorder=4)
            a.text(p, (max(r[hi], 0) if hi else r[col])+.018, f"{r[col]:.2f}".replace("-0.00", "0.00"), ha="center", va="bottom", fontsize=7.5, zorder=7, bbox=dict(fc="white", ec="none", pad=.1))
            p += 1
        p += .9
    a.set_xticks(mid, MODELS); a.set_xlim(-1, p-.9); a.grid(axis="x", visible=False)
def legend(f, extra=(), ms=COL, ncol=4): f.legend(handles=[Patch(fc=COL[m], ec="black", lw=.7, label="Attention" if m == "Attention" else m) for m in ms]+list(extra), loc="upper center", ncol=ncol, bbox_to_anchor=(.5, 0), fontsize=9)
weak = Patch(fc="white", ec="black", lw=.7, hatch="///", label="macro F1 below 90%"); rand = Patch(fc="#d9d9d9", ec="black", lw=.7, label="random")
# 1. EP of every configuration
f, ax = plt.subplots(2, 1, figsize=(7.6, 5.6), sharey=True, layout="constrained")
for ds, a in zip(DATASETS, ax): bars(a, M[M.dataset == ds], "dep", "lo", "hi"); a.axhline(0, color="black", lw=.9); a.set_ylim(-.14, .84); a.set_title(NAME[ds]); a.set_ylabel(r"$\Delta_\mathrm{EP}$ (gain over random)")
legend(f, [weak]); save(f, "fig_ep_validity_reliable")
# 2. depth: two models in the paper, all six in the supplement
def depth(ax, ms, big):
    for i, ds in enumerate(DATASETS):
        for a, m in zip(ax[i], ms):
            for x in LS:
                g = E[(E.dataset == ds) & (E.model == m) & (E.method == x) & (E.seed == 42)]
                if len(g): g = g.assign(k=g.k.astype(int)).sort_values("k"); a.plot(g.k, g.dep, color=COL[x], marker=MK[x], ls=LS[x], lw=2.4 if big else 1.8, ms=8 if big else 5, label=x)
            a.axhline(0, color="black", lw=.8); a.set_xticks([5, 10, 15, 20]); a.set_title(f"{m}, {NAME[ds]}" if big else m if i == 0 else "")
            if i: a.set_xlabel("Top-$k$ features")
        ax[i][0].set_ylabel(r"$\Delta_\mathrm{EP}$" if big else NAME[ds]+"\n"+r"$\Delta_\mathrm{EP}$")
f, ax = plt.subplots(2, 2, figsize=(7.2, 5), sharex=True, sharey=True, layout="constrained"); depth(ax, ["XGB", "Transformer"], True); ax[0][0].set_ylim(-.03, .75); f.legend(*ax[0][1].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.5, 0), fontsize=10); save(f, "fig_topk_sensitivity")
f, ax = plt.subplots(2, 6, figsize=(10.5, 4.4), sharex=True, sharey=True, layout="constrained"); depth(ax, MODELS, False); f.legend(*ax[0][4].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.5, 0)); save(f, "fig_topk_all")
# 3. flips, with the random rate in front
f, ax = plt.subplots(2, 1, figsize=(7.6, 5.6), sharey=True, layout="constrained")
for ds, a in zip(DATASETS, ax): bars(a, M[M.dataset == ds], "flip", ref="flip_rnd"); a.set_ylim(0, 1); a.set_title(NAME[ds]); a.set_ylabel("Flip rate")
legend(f, [rand, weak]); save(f, "fig_ea_comparison")
# 4. actionability against chance
f, ax = plt.subplots(2, 1, figsize=(7.6, 5.6), sharey=True, layout="constrained"); M = M.assign(a_lo=M.dact6_lo+M.act6_rnd, a_hi=M.dact6_hi+M.act6_rnd)
for ds, a in zip(DATASETS, ax): bars(a, M[M.dataset == ds], "act6", "a_lo", "a_hi"); r = M[M.dataset == ds].act6_rnd.iloc[0]; a.axhline(r, color="#d62728", lw=1.4, ls="--", zorder=6); a.set_ylim(0, .8); a.set_title(NAME[ds]); a.set_ylabel("Mean ACT score")
legend(f, [plt.Line2D([], [], color="#d62728", lw=1.4, ls="--", label="random"), weak]); save(f, "fig_act_comparison")
# 5. agreement: same flow against another flow of the class
FI = [json.load(open(p)) for p in glob.glob(str(RUN/"results/fic_*_42.json"))]
f, ax = plt.subplots(2, 1, figsize=(7.6, 4.4), sharey=True, layout="constrained")
for ds, a in zip(DATASETS, ax):
    for i, m in enumerate(MODELS):
        r = next(x for x in FI if x["dataset"] == ds and x["model"] == m)["top10_jaccard"]["SHAP-LIME"]
        for v, d, c in ((r["same_flow"], -.2, "#1f77b4"), (r["other_flow"], .2, "#aec7e8")): a.bar(i+d, v, .4, color=c, edgecolor="black", lw=.7); a.text(i+d, v+.005, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(range(6), MODELS); a.set_title(NAME[ds]); a.set_ylim(0, .4); a.grid(axis="x", visible=False); a.tick_params(axis="x")
for a in ax: a.set_ylabel("Top-10 overlap\n(SHAP and LIME)")
f.legend(handles=[Patch(fc="#1f77b4", ec="black", lw=.7, label="same flow"), Patch(fc="#aec7e8", ec="black", lw=.7, label="two different flows of the same class")], loc="upper center", ncol=2, bbox_to_anchor=(.5, 0)); save(f, "fig_fic_all_models")
# 6. LIME seeds
f, a = plt.subplots(figsize=(7, 3.2), layout="constrained")
for i, m in enumerate(MODELS):
    for ds, d, c in (("cic", -.2, "#4878cf"), ("ids", .2, "#ee854a")):
        r = json.load(open(RUN/f"results/lime_stability_{ds}_{m}.json")); j = r["jaccard"]; a.bar(i+d, j, .4, color=c, edgecolor="black", lw=.7, label=NAME[ds] if i == 0 else None); a.errorbar(i+d, j, yerr=[[j-r["ci"][0]], [r["ci"][1]-j]], color="black", lw=1, capsize=2); a.text(i+d, r["ci"][1]+.01, f"{j:.2f}", ha="center", fontsize=8)
a.set_xticks(range(6), MODELS); a.set_ylim(0, 1); a.set_ylabel("Top-10 overlap\nbetween LIME seeds"); a.grid(axis="x", visible=False); a.legend(loc="upper right", ncol=2, fontsize=9); save(f, "fig_lime_stability")
# 7. time per explanation
TT = pd.DataFrame([json.load(open(p)) for p in glob.glob(str(RUN/"results/timing_*.json"))]); f, ax = plt.subplots(1, 2, figsize=(7.6, 5), layout="constrained")
for ds, a in zip(DATASETS, ax):
    g = TT[TT.dataset == ds].sort_values("median", ascending=False).reset_index(drop=True); assert len(g) == 22
    a.barh(g.index, g["median"], color=np.where(g["median"] <= .36, "#2ca02c", "#d62728"), edgecolor="black", lw=.7); a.axvline(.36, color="black", lw=1.5, ls="--"); a.set_yticks(g.index, g.method+" / "+g.model, fontsize=7.5); a.set_xscale("log"); a.set_xlim(5e-5, 100); a.set_ylim(-.6, 21.6); a.grid(axis="y", visible=False); a.set_title(NAME[ds]); a.set_xlabel("Seconds per explanation (log scale)")
f.legend(handles=[Patch(fc="#2ca02c", ec="black", lw=.7, label="within 0.36 s"), Patch(fc="#d62728", ec="black", lw=.7, label="above 0.36 s"), plt.Line2D([], [], color="black", lw=1.5, ls="--", label="limit (0.36 s)")], loc="upper center", ncol=3, bbox_to_anchor=(.5, 0)); save(f, "fig_timing_feasibility")
# 8. interactions
from matplotlib.colors import LinearSegmentedColormap as LC; cm = LC.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
for ds, n in (("cic", "shap_interaction_heatmap_XGB_CIC_IIoT_2025"), ("ids", "shap_interaction_heatmap_XGB_IDS2025_Balanced")):
    z = np.load(RUN/f"results/interactions_{ds}.npz"); A = z["A"].copy(); np.fill_diagonal(A, 0); o = np.argsort(-A.max(1))[:14]; assert np.isin(A[o].argmax(1), o).all(); B = A[np.ix_(o, o)]; np.fill_diagonal(B, np.nan); lab = [str(x).replace("network_", "") for x in z["feat"][o]]
    f, a = plt.subplots(figsize=(6, 5.2), layout="constrained"); im = a.imshow(B, cmap=cm, vmin=0); a.set_xticks(range(len(o)), lab, rotation=90, fontsize=8); a.set_yticks(range(len(o)), lab, fontsize=8); a.grid(False); a.tick_params(length=0); a.spines[:].set_visible(False)
    c = f.colorbar(im, shrink=.8); c.outline.set_visible(False); c.set_label("Mean interaction strength"); save(f, n)
