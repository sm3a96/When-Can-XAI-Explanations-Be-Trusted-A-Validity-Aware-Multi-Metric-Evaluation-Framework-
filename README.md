# When Can Explainable Artificial Intelligence Explanations Be Trusted?

### A Validity-Aware Multi-Metric Evaluation Framework for Network Intrusion Detection

Code and result files of the paper. The framework screens each configuration (explanation method, classifier, dataset) for model quality and sample size, and then measures four properties of its explanations.

![Framework overview](figures/framework_fig.png)

| Metric | Question |
|---|---|
| **EP**, Explanatory Power | Does the model lose more confidence when the named features are replaced than when random ones are? |
| **ACT**, Actionability | Can the named features be used in Snort/Suricata rules? |
| **EA**, Explanation Accuracy | How often does the prediction flip when the named features are replaced by real values? |
| **FIC**, Feature Importance Consensus | Do the explanation methods agree with each other? |

**Validity classes.** *Reliable*: macro F1 of at least 90%, at least 100 flows, and a 95% confidence interval of the EP gain above zero. *Inconclusive*: the model is good enough, but the sample is too small or the interval is not above zero. *Base-Model-Weak*: macro F1 below 90%.

**Scope.** Five methods (SHAP, LIME, Anchors, Integrated Gradients, attention), six classifiers (LR, DT, RF, XGBoost, FT-Transformer, BiLSTM), two datasets, 44 configurations, three training seeds (Anchors: one).

## Main results

- With the main seed, 28 of the 44 configurations are Reliable and 16 are Base-Model-Weak.
- On well-fitted models, 61 of 64 runs over three seeds beat random feature selection. The three failures are all Integrated Gradients.
- SHAP has a higher EP than LIME for 11 of 12 model-dataset pairs (main seed).
- LIME scores higher in ACT for 10 of 12 pairs, but SHAP leads in 9 of 12 when flag counts that are zero in the flow no longer count.
- On well-fitted models, a list made for one flow is only slightly better than one fixed list for its class.

## Data

The datasets are not part of this repository. Download them and place them in `raw/`:

| Dataset | Source | Place in |
|---|---|---|
| CIC-IIoT-2025 (DataSense) | <https://www.unb.ca/cic/datasets/iiot-dataset-2025.html> | `raw/CIC IIoT dataset 2025/dataset/processed_files/all_attack_benign_samples/` with `attack_data/` and `benign_data/` |
| IDS2025-Balanced | <https://data.mendeley.com/datasets/pkskt3fv3v/1> | `raw/IDS2025<any name>/<folder>/IDS2025.csv` |

`code/build_data.py` removes duplicates and identifiers and makes the 70/15/15 split without shared records.

## Run

```bash
pip install -r requirements.txt     # Python 3.10
./run_all.sh                        # everything, from the raw data to the tables and figures
```

Anchors and the KernelExplainer runs take many hours. The explanations and results are included, so the tables and figures can be made on their own:

```bash
cd code
python make_tables.py    # writes tables/
python make_figs.py      # writes figures/
```

## Files

| Path | Content |
|---|---|
| `code/build_data.py`, `train.py`, `explain.py` | Data, models, explanations |
| `code/metrics.py`, `fic.py`, `summarize.py` | EP, ACT, EA, FIC, validity classes, tests between methods |
| `code/fills.py` | Four replacement values, and one fixed list per class |
| `code/extra.py`, `extra_checks.py` | LIME stability, SHAP interactions, zero flags, rule test |
| `code/tiers.py` | Actionability tier of every feature |
| `explanations/` | Attributions of every method, one file per model and seed |
| `results/` | All numbers behind the paper |
| `tables/`, `figures/` | Tables and figures of the paper and its supplement |
