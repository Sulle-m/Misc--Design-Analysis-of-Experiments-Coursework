"""Shared code for the project notebooks (import it with `import helpers as h`).

It holds the folder paths, the five factors, the machine-learning model, the
cross-validation that scores one run, and two small savers for figures and numbers.
"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

# ------------------------------------------------------------------ folders
PROJECT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT / "data" / "raw" / "uci-secom.csv"
DATA = PROJECT / "data" / "processed"          # organized data files and cached runs
FIGURES = PROJECT / "results" / "figures"
TABLES = PROJECT / "results" / "tables"
NUMBERS = PROJECT / "results" / "summary.json"
for folder in (DATA, FIGURES, TABLES):
    folder.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

# ------------------------------------------------------------------ factors
# Letter: (setting name, label, low level, high level). Levels are coded -1 and +1
# on a log10 scale, so the center (coded 0) is the geometric mean of the two levels.
FACTORS = {
    "A": ("learning_rate", "Learning rate", 0.02, 0.2),
    "B": ("n_trees", "Number of trees", 100, 600),
    "C": ("max_leaves", "Max leaves per tree", 8, 32),
    "D": ("n_sensors", "Sensors kept", 30, 300),
    "E": ("fail_weight", "Fail-class weight", 1, 14),
}
WHOLE_NUMBERS = {"n_trees", "max_leaves", "n_sensors"}
SETTINGS = [v[0] for v in FACTORS.values()]

# The untuned model: the library defaults, with all usable sensors (n_sensors None).
DEFAULT = {"learning_rate": 0.1, "n_trees": 100, "max_leaves": 31, "n_sensors": None, "fail_weight": 1.0}


def natural(letter, coded):
    """Real value of a factor at a coded level (-1 low, 0 center, +1 high)."""
    name, _, low, high = FACTORS[letter]
    value = 10 ** (np.log10(low) + (coded + 1) / 2 * (np.log10(high) - np.log10(low)))
    return int(round(value)) if name in WHOLE_NUMBERS else float(value)


def coded(letter, value):
    """Coded level of a real factor value (inverse of natural)."""
    _, _, low, high = FACTORS[letter]
    return 2 * (np.log10(value) - np.log10(low)) / (np.log10(high) - np.log10(low)) - 1


def settings_at(levels):
    """Settings dict for coded levels, e.g. {"A": -1, "B": 0, ...} (missing letters at the center)."""
    return {FACTORS[L][0]: natural(L, levels.get(L, 0)) for L in FACTORS}


# ------------------------------------------------------------------ data
def load(part):
    """Sensor matrix X (missing = NaN), labels y (1 = fail) and production day of every run,
    for part 'development' or 'test'."""
    frame = pd.read_csv(DATA / f"secom-{part}.csv")
    sensors = [c for c in frame.columns if c.startswith("sensor_")]
    day = frame["timestamp"].str[:10].to_numpy()
    return frame[sensors].to_numpy(dtype=float), frame["fail"].to_numpy(dtype=int), day


# ------------------------------------------------------------------ model
class DropMostlyMissing(BaseEstimator, TransformerMixin):
    """Drop sensors that are missing in more than half of the training runs."""

    def fit(self, X, y=None):
        self.keep_ = np.isnan(X).mean(axis=0) <= 0.5
        return self

    def transform(self, X):
        return X[:, self.keep_]


def make_model(s):
    """The pipeline for one setting. Every step learns from the training runs only."""
    k = "all" if s["n_sensors"] is None or pd.isna(s["n_sensors"]) else int(s["n_sensors"])
    return Pipeline([
        ("drop_missing", DropMostlyMissing()),
        ("fill_missing", SimpleImputer(strategy="median")),
        ("drop_constant", VarianceThreshold(0.0)),
        ("keep_top_k", SelectKBest(f_classif, k=k)),   # rank sensors by the ANOVA F of pass versus fail
        ("boosting", HistGradientBoostingClassifier(
            learning_rate=float(s["learning_rate"]), max_iter=int(s["n_trees"]),
            max_leaf_nodes=int(s["max_leaves"]), class_weight={0: 1.0, 1: float(s["fail_weight"])},
            early_stopping=False, random_state=0)),
    ])


def fit_predict(s, X_train, y_train, X_new):
    """Train one setting and return the predicted fail probability of new runs."""
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make_model(s).fit(X_train, y_train).predict_proba(X_new)[:, 1]


def mean_leaves(s, X_train, y_train):
    """Average number of leaves per tree after training. Max leaves is only an upper limit: a tree
    stops splitting when no split improves the fit, which happens early once the training runs are
    already well fitted (and every leaf must hold at least 20 training runs)."""
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boost = make_model(s).fit(X_train, y_train).named_steps["boosting"]
    return float(np.mean([t.nodes["is_leaf"].sum() for step in boost._predictors for t in step]))


# ------------------------------------------------------------------ cross-validation
def folds(y, day, seed):
    """One split: the production days are dealt at random into 5 folds with about the same
    share of fails in each. All runs of one day stay in the same fold, so the model is never
    validated on a day it has seen in training."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups=day))


def _fold_auc(s, X, y, train, test):
    return roc_auc_score(y[test], fit_predict(s, X[train], y[train], X[test]))


def evaluate(runs, X, y, day, name):
    """Score every run: train on 4 folds, predict the 5th (the validation fold), ROC-AUC per
    fold, then the mean of the 5 folds.

    `runs` has one row per run with the five settings and the split `seed`. The result
    adds auc_1 to auc_5 and their mean `auc`. It is saved to data/processed/<name>-runs.csv
    and reused when the same runs are asked again (delete the file to force a rerun).
    """
    cache = DATA / f"{name}-runs.csv"
    key_cols = SETTINGS + ["seed"]
    if cache.exists():
        old = pd.read_csv(cache)
        same = len(old) == len(runs) and np.allclose(
            old[key_cols].astype(float).fillna(-1).to_numpy(),
            runs[key_cols].astype(float).fillna(-1).to_numpy())
        if same:
            print(f"{name}: reused {len(old)} saved runs")
            return old
    tasks = [(i, tr, te) for i, row in runs.reset_index(drop=True).iterrows()
             for tr, te in folds(y, day, int(row["seed"]))]
    rows = runs.reset_index(drop=True)
    aucs = Parallel(n_jobs=-1)(delayed(_fold_auc)(rows.loc[i, SETTINGS].to_dict(), X, y, tr, te)
                               for i, tr, te in tasks)
    out = rows.copy()
    per_run = np.array(aucs).reshape(len(rows), 5)
    for f in range(5):
        out[f"auc_{f + 1}"] = per_run[:, f]
    out["auc"] = per_run.mean(axis=1)
    out.to_csv(cache, index=False)
    print(f"{name}: scored {len(out)} runs ({len(tasks)} model fits)")
    return out


# ------------------------------------------------------------------ figures and numbers
NAVY, BLUE, CYAN, GRAY, SOFT = "#0A1F3C", "#0096C7", "#00B4D8", "#5A6B7B", "#EAF4F8"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 9,
        "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.prop_cycle": plt.cycler(color=[NAVY, CYAN, GRAY, BLUE]),
    })


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")


def save_table(frame, name):
    frame.to_csv(TABLES / f"{name}.csv", index=False)


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
        return [_plain(x) for x in list(v)]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M")
    return v


def save_numbers(section, **values):
    """Store the numbers the report quotes in results/summary.json, one section per notebook part."""
    data = json.loads(NUMBERS.read_text()) if NUMBERS.exists() else {}
    data[section] = _plain(values)
    NUMBERS.write_text(json.dumps(data, indent=1))
