# Unsupervised (EM) Naive Bayes for human vs scripted session inference.
# Uses only: pandas, numpy, matplotlib (no scikit-learn).
#
# Features modeled independently (Naive): 
#   1) inter-command timing => gap_mean
#   2) session duration => duration_reported
#   3) command diversity => uniq_ratio = uniq_cmds / max(cmd_count, 1)
#
# PRIOR: Estimated from 2-component univariate EM fits per feature (mixture weights).
# We aggregate priors across features into a single prior P(Human).
#
# POSTERIOR: For each session (and for each feature separately), we compute:
#   - posterior P(Human | x) and P(NonHuman | x) under the Naive assumption
#   - boolean decision (True/False) using threshold 0.5
#
# Outputs:
#   - <outdir>/nb_model.json (model parameters for realtime use)
#   - <outdir>/sessions_posterior.csv (per-session posterior and diagnostics)
#   - <outdir>/plots/*.png (feature histograms with fitted Gaussians)
#
# CLI:
#   python3 human_vs_scripted_nb.py \
#       --sessions_csv /path/to/sessions_scored.csv \
#       --outdir ./analysis_out
#
# Realtime use (example):
#   from human_vs_scripted_nb import NaiveBayesEM
#   nb = NaiveBayesEM.load('/path/to/nb_model.json')
#   probs = nb.predict_one(gap_mean=0.7, duration_reported=42.0, uniq_ratio=0.55)
#
