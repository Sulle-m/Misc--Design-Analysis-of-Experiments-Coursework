"""A single JSON file of headline numbers, written by the notebooks and read by the report builder.

Keeping every number the report quotes in one machine-written file avoids
transcription errors between the analysis and the text.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import SUMMARY_JSON, TAB_DIR


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def update_summary(section: str, values: dict) -> None:
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}
    data[section] = _clean(values)
    SUMMARY_JSON.write_text(json.dumps(data, indent=1, sort_keys=True))


def load_summary() -> dict:
    return json.loads(SUMMARY_JSON.read_text()) if SUMMARY_JSON.exists() else {}


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> str:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    return str(path)
