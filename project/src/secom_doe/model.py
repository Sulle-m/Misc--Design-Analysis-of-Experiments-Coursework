"""The classifier pipeline and the cross-validated ROC-AUC evaluator.

One *run* of the experiment is one hyperparameter setting evaluated on one
*partition* of the development set. A partition is a random stratified 5-fold
split identified by its seed. The response of a run is the mean ROC-AUC over the
five test folds. Every preprocessing step is fitted on the training folds only, so
no information from a test fold leaks into the model.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .config import MAX_MISSING, N_FOLDS, N_JOBS, PROCESSED_DIR

SETTING_KEYS = ("learning_rate", "n_trees", "max_leaves", "top_k", "fail_weight")


class MissingFilter(BaseEstimator, TransformerMixin):
    """Drop sensors that are missing in more than `max_missing` of the training runs."""

    def __init__(self, max_missing: float = MAX_MISSING):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        self.keep_ = np.isnan(X).mean(axis=0) <= self.max_missing
        return self

    def transform(self, X):
        return X[:, self.keep_]


def make_pipeline(settings: dict) -> Pipeline:
    # Sensors are ranked by the one-way ANOVA F statistic (pass versus fail) on the
    # training folds. A k above the number of usable sensors keeps all of them.
    k = settings.get("top_k")
    k = "all" if k is None or (isinstance(k, float) and np.isnan(k)) else int(k)
    return Pipeline([
        ("missing", MissingFilter(MAX_MISSING)),
        ("impute", SimpleImputer(strategy="median")),
        ("constant", VarianceThreshold(0.0)),
        ("select", SelectKBest(f_classif, k=k)),
        ("boost", HistGradientBoostingClassifier(
            learning_rate=float(settings["learning_rate"]),
            max_iter=int(settings["n_trees"]),
            max_leaf_nodes=int(settings["max_leaves"]),
            class_weight={0: 1.0, 1: float(settings["fail_weight"])},
            early_stopping=False,
            random_state=0,
        )),
    ])


def _fit_score(X, y, settings, train_idx, test_idx):
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        model = make_pipeline(settings).fit(X[train_idx], y[train_idx])
        fit_s = time.perf_counter() - t0
        p = model.predict_proba(X[test_idx])[:, 1]
    return roc_auc_score(y[test_idx], p), fit_s


def leaves_per_tree(settings: dict, X: np.ndarray, y: np.ndarray, train_idx) -> np.ndarray:
    """Number of leaves of every tree when the pipeline is fitted on one training fold.

    HistGradientBoostingClassifier keeps at least min_samples_leaf (default 20) training
    runs in every leaf, so a tree cannot reach max_leaf_nodes when the training fold is
    small. This diagnostic shows how many leaves the trees really have. It reads the
    fitted trees from the private attribute _predictors.
    """
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = make_pipeline(settings).fit(X[train_idx], y[train_idx])
    boost = fitted.named_steps["boost"]
    return np.array([int(tree.nodes["is_leaf"].sum()) for step in boost._predictors for tree in step])


def partitions(y: np.ndarray, seed: int):
    """The five (train, test) index pairs of the partition with this seed."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def data_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    """Hash of the exact data used, so that a change of rows or their order invalidates the cache."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.nan_to_num(X, nan=-9.87654321e99)).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()[:16]


def _signature(design: pd.DataFrame, seeds, X: np.ndarray, y: np.ndarray) -> str:
    payload = {
        "settings": design[list(SETTING_KEYS)].astype(object).where(design[list(SETTING_KEYS)].notna(), None)
        .to_dict(orient="list"),
        "seeds": list(map(int, seeds)), "data": data_fingerprint(X, y), "folds": N_FOLDS,
        "max_missing": MAX_MISSING, "sklearn": sklearn.__version__,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def evaluate(design: pd.DataFrame, seeds, X: np.ndarray, y: np.ndarray, name: str,
             n_jobs: int = N_JOBS, force: bool = False, verbose: bool = True):
    """Evaluate every row of `design` on every partition in `seeds`.

    `design` needs a `run` column and the five setting columns. Returns
    (runs, folds): one row per run and partition with the mean AUC, and one row per
    fold. Results are cached in data/processed/<name>_folds.csv and reused when the
    design, the seeds and the protocol are unchanged.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED_DIR / f"{name}_folds.csv"
    meta = PROCESSED_DIR / f"{name}_folds.json"
    sig = _signature(design, seeds, X, y)
    if not force and cache.exists() and meta.exists() and json.loads(meta.read_text()).get("signature") == sig:
        folds = pd.read_csv(cache)
        if verbose:
            print(f"[{name}] loaded {len(folds)} cached fold results")
    else:
        tasks = []
        for seed in seeds:
            for f, (tr, te) in enumerate(partitions(y, seed)):
                for _, row in design.iterrows():
                    settings = {k: row[k] for k in SETTING_KEYS}
                    tasks.append((row["run"], int(seed), f, settings, tr, te))
        # Run the fits in a random (seeded) order: the AUC does not depend on the order, but the training
        # time does (four fits share the processor), and a fixed standard order could confound time effects.
        order = np.random.default_rng(20261129).permutation(len(tasks))
        tasks = [tasks[i] for i in order]
        t0 = time.perf_counter()
        out = Parallel(n_jobs=n_jobs, batch_size=1)(
            delayed(_fit_score)(X, y, s, tr, te) for (_, _, _, s, tr, te) in tasks)
        folds = pd.DataFrame([{"run": r, "seed": s, "fold": f, "auc": a, "fit_s": t}
                              for (r, s, f, _, _, _), (a, t) in zip(tasks, out)])
        folds.to_csv(cache, index=False)
        meta.write_text(json.dumps({"signature": sig, "n_tasks": len(tasks),
                                    "wall_seconds": round(time.perf_counter() - t0, 1)}, indent=1))
        if verbose:
            print(f"[{name}] computed {len(tasks)} fits in {time.perf_counter() - t0:.0f} s")
    runs = (folds.groupby(["run", "seed"], as_index=False)
            .agg(auc=("auc", "mean"), auc_sd_folds=("auc", "std"), fit_s=("fit_s", "sum")))
    runs = runs.merge(design, on="run", how="left")
    return runs, folds


def fit_predict(settings: dict, X_train, y_train, X_test):
    """Fit one configuration on a training set and return test-set fail probabilities."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make_pipeline(settings).fit(X_train, y_train)
        return model.predict_proba(X_test)[:, 1], model
