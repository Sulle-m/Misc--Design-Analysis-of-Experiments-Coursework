"""Factor coding and experimental design generators.

Coded columns are named xA, xB, ... so they can be used in model formulas
(a bare C would clash with the categorical function in formulas).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .config import BY_LETTER, FACTORS, LETTERS


def col(letter: str) -> str:
    return f"x{letter}"


def term_name(letters: tuple[str, ...] | str) -> str:
    """('A', 'B') -> 'AB', the textbook notation for an interaction."""
    return "".join(letters)


def full_factorial(letters=LETTERS) -> pd.DataFrame:
    """2^k design in standard (Yates) order: the first factor changes fastest."""
    k = len(letters)
    rows = []
    for i in range(2 ** k):
        rows.append({col(l): (1 if (i >> j) & 1 else -1) for j, l in enumerate(letters)})
    df = pd.DataFrame(rows)
    df.insert(0, "std_order", np.arange(1, 2 ** k + 1))
    df["treatment"] = [treatment_label(r, letters) for _, r in df.iterrows()]
    return df


def treatment_label(row, letters=LETTERS) -> str:
    """Textbook treatment-combination label, for example 'ace' or '(1)'."""
    s = "".join(l.lower() for l in letters if row[col(l)] == 1)
    return s if s else "(1)"


def fraction(full: pd.DataFrame, generator: dict[str, str], sign: int = 1) -> pd.DataFrame:
    """Rows of a full factorial that satisfy generator, for example {'E': 'ABCD'}."""
    mask = np.ones(len(full), dtype=bool)
    for target, word in generator.items():
        prod = np.prod([full[col(l)].to_numpy() for l in word], axis=0)
        mask &= full[col(target)].to_numpy() == sign * prod
    return full[mask].copy()


def add_interactions(df: pd.DataFrame, letters=LETTERS, max_order: int | None = None) -> list[str]:
    """Add product columns for all interactions; return the list of term names."""
    max_order = max_order or len(letters)
    terms = []
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(letters, order):
            name = term_name(combo)
            df[name] = np.prod([df[col(l)].to_numpy() for l in combo], axis=0)
            terms.append(name)
    return terms


def center_point(letters=LETTERS) -> pd.DataFrame:
    return pd.DataFrame([{col(l): 0.0 for l in letters}])


def ccd(letters, alpha: float = 1.0, n_center: int = 1) -> pd.DataFrame:
    """Central composite design: 2^k corners, 2k axial points at +-alpha, center points."""
    corners = full_factorial(letters)[[col(l) for l in letters]].astype(float)
    corners["point_type"] = "factorial"
    axial = []
    for l in letters:
        for s in (-alpha, alpha):
            r = {col(m): 0.0 for m in letters}
            r[col(l)] = s
            r["point_type"] = "axial"
            axial.append(r)
    centers = [{**{col(m): 0.0 for m in letters}, "point_type": "center"} for _ in range(n_center)]
    return pd.concat([corners, pd.DataFrame(axial), pd.DataFrame(centers)], ignore_index=True)


def steepest_ascent(coefs: dict[str, float], base_letter: str, base_step: float, n_steps: int,
                    origin: dict[str, float] | None = None) -> pd.DataFrame:
    """Points on the path of steepest ascent of a first-order model.

    Following the textbook: the factor with the largest |coefficient| (base_letter)
    moves base_step coded units per step; every other factor moves
    b_j / |b_base| * base_step, so the path is proportional to the gradient.
    """
    letters = list(coefs)
    origin = origin or {l: 0.0 for l in letters}
    b_base = abs(coefs[base_letter])
    rows = []
    for s in range(n_steps + 1):
        rows.append({"step": s, **{col(l): origin[l] + s * base_step * coefs[l] / b_base for l in letters}})
    return pd.DataFrame(rows)


def to_settings(coded: pd.DataFrame, fixed: dict[str, float] | None = None) -> pd.DataFrame:
    """Translate coded columns into natural hyperparameter values.

    Factors without a coded column take the natural value given in `fixed`
    (keyed by the factor letter). Integer factors are rounded.
    """
    fixed = fixed or {}
    out = coded.copy()
    for f in FACTORS:
        c = col(f.letter)
        if c in out:
            out[f.key] = [f.to_natural(v) for v in out[c]]
        elif f.letter in fixed:
            out[f.key] = fixed[f.letter]
            out[c] = f.to_coded(fixed[f.letter])
        else:
            raise KeyError(f"factor {f.letter} has neither a coded column nor a fixed value")
    return out


def describe_levels(letters=LETTERS) -> pd.DataFrame:
    """Table of factors with the natural values at coded -1, 0 and +1."""
    rows = []
    for l in letters:
        f = BY_LETTER[l]
        rows.append({"Factor": l, "Variable": f.label, "Low (-1)": f.to_natural(-1),
                     "Center (0)": f.to_natural(0), "High (+1)": f.to_natural(1)})
    return pd.DataFrame(rows)
