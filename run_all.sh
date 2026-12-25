#!/bin/bash
# Full pipeline, one step after another. Needs the raw datasets in raw/ (see README) and one GPU for the deep models.
set -e; cd "$(dirname "$0")/code"; mkdir -p ../data ../models ../explanations ../results
PY="${PYTHON:-python} -W ignore"; GPU="${GPU:-cuda:0}"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dev() { case $1 in Transformer|BiLSTM) echo "$GPU";; *) echo cpu;; esac; }
ALL="LR DT RF XGB Transformer BiLSTM"
for d in cic ids; do $PY build_data.py $d; done
for d in cic ids; do for m in $ALL; do for s in 42 123 999; do $PY train.py $d $m $s $GPU; done; done; done
# explanations: finished files are skipped, so the script can be restarted
for d in cic ids; do for m in $ALL; do for s in 42 123 999; do
  for x in SHAP LIME; do $PY explain.py $d $m $x $s $(dev $m); done
  case $m in Transformer|BiLSTM) for x in IG Attention; do $PY explain.py $d $m $x $s $GPU; done;; esac
done; $PY explain.py $d $m Anchors 42 $(dev $m); done; done
for d in cic ids; do for m in $ALL; do for s in 42 123 999; do for f in metrics fic fills; do $PY $f.py $d $m $s $(dev $m); done; done
  $PY extra.py lime $d $m $(dev $m); done; $PY extra.py inter $d; done
$PY summarize.py; $PY inter_class.py; $PY perm_facts.py; $PY picks.py; for w in act near rules; do $PY extra_checks.py $w; done
# seconds per explanation: nothing else should run at the same time
for d in cic ids; do for m in $ALL; do for x in SHAP LIME Anchors; do $PY explain.py $d $m $x 42 $(dev $m) 0 1 15; done
  case $m in Transformer|BiLSTM) for x in IG Attention; do $PY explain.py $d $m $x 42 $GPU 0 1 15; done;; esac; done; done
$PY make_tables.py; $PY make_figs.py
