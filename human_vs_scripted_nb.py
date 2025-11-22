#!/usr/bin/env python3
# human_vs_scripted_nb.py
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

import json
import math
import argparse
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------- Utilities ----------------------------------

def _safe_float_series(s: pd.Series) -> pd.Series:
    """Coerce to float and drop +/-inf."""
    x = pd.to_numeric(s, errors='coerce')
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _normal_pdf(x: np.ndarray, mu: float, var: float, eps: float = 1e-8) -> np.ndarray:
    """Gaussian PDF with floor on variance for stability."""
    var = max(var, eps)
    coef = 1.0 / math.sqrt(2.0 * math.pi * var)
    return coef * np.exp(-0.5 * ((x - mu) ** 2) / var)


# --------------------------- Univariate 2-Gaussian EM --------------------

class UnivariateGMM2:
    """
    Simple univariate, 2-component Gaussian Mixture Model with EM.
    (No external deps; intended for robust, transparent fitting.)
    """
    def __init__(self, max_iter: int = 200, tol: float = 1e-6, seed: int = 1337):
        self.max_iter = max_iter
        self.tol = tol
        self.rng = np.random.default_rng(seed)
        # Learned params
        self.pi = None   # mixing weights (2,)
        self.mu = None   # means (2,)
        self.var = None  # variances (2,)

    def _init_params(self, x: np.ndarray):
        # Robust init: use 25th/75th percentiles for means, shared variance, equal weights.
        q25, q75 = np.quantile(x, [0.25, 0.75])
        self.mu = np.array([q25, q75], dtype=float)
        v = np.var(x) if np.var(x) > 1e-8 else 1.0
        self.var = np.array([v, v], dtype=float)
        self.pi = np.array([0.5, 0.5], dtype=float)

    def fit(self, x_in: np.ndarray):
        x = np.asarray(x_in, dtype=float)
        x = x[~np.isnan(x)]
        if x.size < 4:
            raise ValueError("Not enough data to fit GMM (need at least 4 non-NaN points).")

        self._init_params(x)

        prev_ll = -np.inf
        for it in range(self.max_iter):
            # E-step: responsibilities gamma[n, k]
            # Compute component likelihoods
            lik0 = _normal_pdf(x, self.mu[0], self.var[0]) * self.pi[0]
            lik1 = _normal_pdf(x, self.mu[1], self.var[1]) * self.pi[1]
            denom = lik0 + lik1 + 1e-30
            gamma0 = lik0 / denom
            gamma1 = lik1 / denom

            # M-step: update parameters
            Nk0 = np.sum(gamma0)
            Nk1 = np.sum(gamma1)
            self.pi = np.array([Nk0, Nk1]) / (Nk0 + Nk1 + 1e-30)

            self.mu[0] = np.sum(gamma0 * x) / (Nk0 + 1e-30)
            self.mu[1] = np.sum(gamma1 * x) / (Nk1 + 1e-30)

            self.var[0] = np.sum(gamma0 * (x - self.mu[0]) ** 2) / (Nk0 + 1e-30)
            self.var[1] = np.sum(gamma1 * (x - self.mu[1]) ** 2) / (Nk1 + 1e-30)

            # Convergence check on log-likelihood
            ll = np.sum(np.log(denom + 1e-30))
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        return self

    def params(self) -> Dict[str, List[float]]:
        return {"pi": self.pi.tolist(), "mu": self.mu.tolist(), "var": self.var.tolist()}

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return self.pi[0] * _normal_pdf(x, self.mu[0], self.var[0]) + \
               self.pi[1] * _normal_pdf(x, self.mu[1], self.var[1])

    def component_pdfs(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return (_normal_pdf(x, self.mu[0], self.var[0]), _normal_pdf(x, self.mu[1], self.var[1]))


# --------------------------- Naive Bayes EM wrapper ----------------------

class NaiveBayesEM:
    """
    Unsupervised Naive Bayes for Human vs NonHuman using three independent features.
    Each feature gets a 2-Gaussian EM fit. We map the "higher-mean" component to "Human"
    (consistent with the intuition that humans tend to be slower and more diverse).
    """
    FEATURES = ["gap_mean", "duration_reported", "uniq_ratio"]

    def __init__(self, feature_models: Dict[str, Dict], class_prior: float):
        """
        feature_models: dict of feature -> {"pi": [..], "mu": [..], "var":[..], "human_component": 0 or 1}
        class_prior: P(Human), scalar in (0,1)
        """
        self.feature_models = feature_models
        self.class_prior = float(class_prior)

    # ----- Fitting -----

    @classmethod
    def fit_from_sessions(cls, df: pd.DataFrame) -> "NaiveBayesEM":
        # Prepare features
        work = df.copy()
        work["gap_mean"] = _safe_float_series(work.get("gap_mean"))
        work["duration_reported"] = _safe_float_series(work.get("duration_reported"))
        cmd_count = _safe_float_series(work.get("cmd_count")).fillna(0.0)
        uniq_cmds = _safe_float_series(work.get("uniq_cmds"))
        work["uniq_ratio"] = (uniq_cmds / cmd_count.where(cmd_count > 0, np.nan)).clip(0, 1)

        feature_models = {}
        human_weight_candidates = []

        for feat in cls.FEATURES:
            x = work[feat].dropna().values
            if x.size < 10:
                raise ValueError(f"Not enough valid data to fit feature '{feat}'. Need >= 10 points.")
            gmm = UnivariateGMM2().fit(x)
            pi, mu, var = gmm.pi, gmm.mu, gmm.var

            # Heuristic mapping: higher mean => more "human-like"
            human_component = int(mu[1] > mu[0])
            human_weight_candidates.append(pi[human_component])

            feature_models[feat] = {
                "pi": pi.tolist(),
                "mu": mu.tolist(),
                "var": var.tolist(),
                "human_component": human_component
            }

        # Aggregate a single global prior P(Human) across features
        class_prior = float(np.mean(human_weight_candidates))

        return cls(feature_models=feature_models, class_prior=class_prior)

    # ----- Inference -----

    def _feature_params(self, feat: str, for_human: bool) -> Tuple[float, float]:
        fm = self.feature_models[feat]
        k = fm["human_component"] if for_human else 1 - fm["human_component"]
        return float(fm["mu"][k]), float(fm["var"][k])

    def _log_likelihood_feature(self, x: float, feat: str, for_human: bool) -> float:
        mu, var = self._feature_params(feat, for_human)
        var = max(var, 1e-8)
        # log Gaussian PDF
        return -0.5 * (math.log(2 * math.pi * var) + ((x - mu) ** 2) / var)

    def _posterior_pair(self, feats: Dict[str, float]) -> Tuple[float, float]:
        """
        Combined Naive Bayes posterior using all features available in 'feats'.
        Returns (P(Human|x), P(NonHuman|x)).
        """
        log_p_h = math.log(self.class_prior + 1e-12)
        log_p_n = math.log(1.0 - self.class_prior + 1e-12)

        for feat, x in feats.items():
            if x is None or np.isnan(x):
                continue
            log_p_h += self._log_likelihood_feature(x, feat, for_human=True)
            log_p_n += self._log_likelihood_feature(x, feat, for_human=False)

        # Log-sum-exp for normalization
        m = max(log_p_h, log_p_n)
        p_h = math.exp(log_p_h - m)
        p_n = math.exp(log_p_n - m)
        z = p_h + p_n + 1e-30
        return p_h / z, p_n / z

    def _posterior_pair_single_feature(self, feat: str, x: float) -> Tuple[float, float]:
        log_p_h = math.log(self.class_prior + 1e-12)
        log_p_n = math.log(1.0 - self.class_prior + 1e-12)

        if x is not None and not np.isnan(x):
            log_p_h += self._log_likelihood_feature(x, feat, for_human=True)
            log_p_n += self._log_likelihood_feature(x, feat, for_human=False)

        m = max(log_p_h, log_p_n)
        p_h = math.exp(log_p_h - m)
        p_n = math.exp(log_p_n - m)
        z = p_h + p_n + 1e-30
        return p_h / z, p_n / z

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()

        # Ensure features exist / compute uniq_ratio
        work["gap_mean"] = _safe_float_series(work.get("gap_mean"))
        work["duration_reported"] = _safe_float_series(work.get("duration_reported"))
        cmd_count = _safe_float_series(work.get("cmd_count")).fillna(0.0)
        uniq_cmds = _safe_float_series(work.get("uniq_cmds"))
        work["uniq_ratio"] = (uniq_cmds / cmd_count.where(cmd_count > 0, np.nan)).clip(0, 1)

        # Per-feature posteriors and combined posterior
        results = pd.DataFrame(index=work.index)

        # Single-feature posteriors and boolean decisions (True/False)
        for feat in self.FEATURES:
            ph, pn = [], []
            for x in work[feat].astype(float).values:
                p_h, p_n = self._posterior_pair_single_feature(feat, x)
                ph.append(p_h); pn.append(p_n)
            results[f"{feat}_p_human"] = ph
            results[f"{feat}_p_nonhuman"] = pn
            results[f"{feat}_is_human"] = results[f"{feat}_p_human"] >= 0.5

        # Combined posterior across available features
        ph_all, pn_all = [], []
        for i, row in work.iterrows():
            feats = {f: float(row[f]) if f in row and pd.notnull(row[f]) else None for f in self.FEATURES}
            p_h, p_n = self._posterior_pair(feats)
            ph_all.append(p_h); pn_all.append(p_n)

        results["p_human"] = ph_all
        results["p_nonhuman"] = pn_all
        results["is_human"] = results["p_human"] >= 0.5

        return results

    def predict_one(self, *, gap_mean: float, duration_reported: float, uniq_ratio: float) -> Dict[str, float]:
        feats = {
            "gap_mean": float(gap_mean),
            "duration_reported": float(duration_reported),
            "uniq_ratio": float(uniq_ratio)
        }
        p_h, p_n = self._posterior_pair(feats)
        return {"p_human": p_h, "p_nonhuman": p_n, "is_human": p_h >= 0.5}

    # ----- Persistence -----

    def to_dict(self) -> Dict:
        return {"feature_models": self.feature_models, "class_prior": self.class_prior}

    @classmethod
    def from_dict(cls, obj: Dict) -> "NaiveBayesEM":
        return cls(feature_models=obj["feature_models"], class_prior=obj["class_prior"])

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "NaiveBayesEM":
        with open(path, "r") as f:
            obj = json.load(f)
        return cls.from_dict(obj)


# --------------------------- Plotting ------------------------------------

def plot_feature_fit(x: np.ndarray, params: Dict, title: str, outpath: Path):
    x = x[~np.isnan(x)]
    if x.size == 0:
        return
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.hist(x, bins=50, density=True, alpha=0.5)
    xs = np.linspace(np.nanmin(x), np.nanmax(x), 400)
    for k in (0, 1):
        mu = params["mu"][k]
        var = max(params["var"][k], 1e-8)
        ax.plot(xs, _normal_pdf(xs, mu, var))
    ax.set_title(title)
    ax.set_xlabel(title)
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


# --------------------------- IO helpers ----------------------------------

def load_sessions(sessions_csv: str) -> pd.DataFrame:
    df = pd.read_csv(sessions_csv)
    # Basic type coercions
    for col in ["gap_mean", "duration_reported", "cmd_count", "uniq_cmds"]:
        if col in df.columns:
            df[col] = _safe_float_series(df[col])
    return df


# --------------------------- Main pipeline --------------------------------

def main():
    ap = argparse.ArgumentParser(description="Unsupervised Naive Bayes (EM) for Human vs Scripted sessions")
    ap.add_argument("--sessions_csv", required=True, help="Path to sessions_scored.csv")
    ap.add_argument("--outdir", default="./analysis_out", help="Directory for outputs (will be created if missing)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    plots_dir = outdir / "plots"
    outdir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading sessions from: {args.sessions_csv}")
    df = load_sessions(args.sessions_csv)

    # Fit NB-EM model
    print("[INFO] Fitting NaiveBayesEM model on features: gap_mean, duration_reported, uniq_ratio")
    nb = NaiveBayesEM.fit_from_sessions(df)
    print(f"[INFO] Estimated PRIOR P(Human) = {nb.class_prior:.4f}  P(NonHuman) = {1.0 - nb.class_prior:.4f}")

    # Save model
    model_path = outdir / "nb_model.json"
    nb.save(str(model_path))
    print(f"[INFO] Saved model to: {model_path}")

    # Predict per-session posterior
    preds = nb.predict(df)
    merged = pd.concat([df.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
    out_csv = outdir / "sessions_posterior.csv"
    merged.to_csv(out_csv, index=False)
    print(f"[INFO] Wrote per-session posterior to: {out_csv}")

    # Plots of fitted Gaussians vs histograms
    print("[INFO] Generating diagnostic plots...")
    # recompute features for plotting
    work = df.copy()
    work["gap_mean"] = _safe_float_series(work.get("gap_mean"))
    work["duration_reported"] = _safe_float_series(work.get("duration_reported"))
    cmd_count = _safe_float_series(work.get("cmd_count")).fillna(0.0)
    uniq_cmds = _safe_float_series(work.get("uniq_cmds"))
    work["uniq_ratio"] = (uniq_cmds / cmd_count.where(cmd_count > 0, np.nan)).clip(0, 1)

    for feat in NaiveBayesEM.FEATURES:
        params = nb.feature_models[feat]
        arr = work[feat].dropna().values
        plot_feature_fit(arr, params, title=feat, outpath=plots_dir / f"{feat}_fit.png")

    # Optional rough sanity-check if labels exist
    if "label" in df.columns:
        # Attempt to map any string labels to booleans: 'human'/'scripted' etc.
        lab = df["label"].astype(str).str.lower()
        known_mask = lab.isin(["human", "scripted", "1", "0", "true", "false", "t", "f", "h", "s"])
        if known_mask.any():
            # Define "human" set
            human_vals = set(["human", "1", "true", "t", "h"])
            y = lab.apply(lambda z: z in human_vals)
            # Compute accuracy with 0.5 threshold
            yhat = preds["p_human"] >= 0.5
            acc = float((yhat == y).mean())
            print(f"[INFO] Sanity-check accuracy vs 'label' (where known): {acc:.3f} (n={int(known_mask.sum())})")
        else:
            print("[INFO] 'label' column present but values are not recognized for sanity-check. Skipping.")

    print("[INFO] Done.")

if __name__ == "__main__":
    main()
