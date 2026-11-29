"""Number formatting, table loading and the appendix registry used by build_report.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())
S = SUMMARY


def num(x, d=3) -> str:
    """Fixed decimals with a thousands separator for large numbers."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (int, np.integer)) or (isinstance(x, float) and float(x).is_integer() and abs(x) >= 1000):
        return f"{int(round(x)):,}"
    return f"{x:,.{d}f}"


def sig(x, s=3) -> str:
    """Significant figures, plain notation where reasonable."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if x == 0:
        return "0"
    mag = int(np.floor(np.log10(abs(x))))
    if -4 <= mag < 5:
        d = max(0, s - 1 - mag)
        return f"{x:.{d}f}"
    return f"{x:.{s - 1}e}"


def pval(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    if p < 0.0001:
        return "< 0.0001"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def P(p) -> str:
    """'P = 0.035' or 'P < 0.0001', for use in running text."""
    s = pval(p)
    return f"P {s}" if s.startswith("<") else f"P = {s}"


def pct(x, d=1) -> str:
    return f"{100 * x:.{d}f}%"


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TAB / f"{name}.csv")


def fig(name: str) -> Path:
    return FIG / f"{name}.png"


class Registry:
    """Numbers tables and figures in appendix order so the body can cite them first."""

    def __init__(self):
        self.items: list[dict] = []
        self.counts = {"Table": 0, "Figure": 0}
        self.cited: set[str] = set()

    def add(self, key: str, kind: str, caption: str, render, section: str):
        self.counts[kind] += 1
        self.items.append({"key": key, "kind": kind, "n": self.counts[kind], "caption": caption,
                           "render": render, "section": section})

    def ref(self, key: str) -> str:
        for it in self.items:
            if it["key"] == key:
                self.cited.add(key)
                return f"{it['kind']} {it['n']}"
        raise KeyError(key)

    def uncited(self) -> list[str]:
        """Appendix items that the body never cites (the guidelines want every one referred to)."""
        return [f"{it['kind']} {it['n']} ({it['key']})" for it in self.items if it["key"] not in self.cited]

    def refs(self, *keys: str) -> str:
        parts = [self.ref(k) for k in keys]
        kinds = {p.split()[0] for p in parts}
        if len(kinds) == 1 and len(parts) > 1:
            kind = parts[0].split()[0]
            nums = [p.split()[1] for p in parts]
            return f"{kind}s " + (", ".join(nums[:-1]) + " and " + nums[-1])
        return " and ".join(parts)
