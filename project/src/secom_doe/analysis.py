"""Statistical helpers: effects, ANOVA, regression intervals, probability plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


# ------------------------------------------------------------------ formatting
def fmt_p(p: float) -> str:
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


# ------------------------------------------------------------------ two-level factorials
def effect_estimates(df: pd.DataFrame, terms: list[str], response: str = "auc") -> pd.DataFrame:
    """Effects by the contrast method for a replicated two-level factorial.

    df holds the factorial runs only (all replicates), with one +-1 column per term.
    effect = contrast / (N/2), coefficient = effect / 2, SS = contrast^2 / N.
    """
    y = df[response].to_numpy()
    n = len(y)
    rows = []
    for t in terms:
        contrast = float(np.dot(df[t].to_numpy(), y))
        rows.append({"term": t, "order": len(t), "contrast": contrast, "effect": contrast / (n / 2),
                     "coefficient": contrast / n, "SS": contrast ** 2 / n})
    return pd.DataFrame(rows)


def sequential_anova(y: np.ndarray, groups: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
    """Sequential (type I) ANOVA. groups: (source name, columns) added in order after the mean."""
    y = np.asarray(y, float)
    n = len(y)
    X = np.ones((n, 1))
    rss_prev = float(np.sum((y - y.mean()) ** 2))
    rows = []
    for name, cols in groups:
        cols = np.asarray(cols, float).reshape(n, -1)
        X_new = np.hstack([X, cols])
        beta, *_ = np.linalg.lstsq(X_new, y, rcond=None)
        rss = float(np.sum((y - X_new @ beta) ** 2))
        dof = np.linalg.matrix_rank(X_new) - np.linalg.matrix_rank(X)
        rows.append({"Source": name, "DF": int(dof), "SS": rss_prev - rss})
        X, rss_prev = X_new, rss
    df_err = n - np.linalg.matrix_rank(X)
    table = pd.DataFrame(rows)
    mse = rss_prev / df_err
    table["MS"] = table["SS"] / table["DF"]
    table["F"] = table["MS"] / mse
    table["P"] = stats.f.sf(table["F"], table["DF"], df_err)
    err = pd.DataFrame([{"Source": "Error", "DF": int(df_err), "SS": rss_prev, "MS": mse, "F": np.nan, "P": np.nan}])
    tot = pd.DataFrame([{"Source": "Total", "DF": n - 1, "SS": float(np.sum((y - y.mean()) ** 2)),
                         "MS": np.nan, "F": np.nan, "P": np.nan}])
    return pd.concat([table, err, tot], ignore_index=True)


def block_columns(blocks: pd.Series) -> np.ndarray:
    """Sum-to-zero coded block columns (b - 1 columns)."""
    levels = sorted(blocks.unique())
    out = np.zeros((len(blocks), len(levels) - 1))
    for j, lev in enumerate(levels[:-1]):
        out[:, j] = np.where(blocks == lev, 1.0, np.where(blocks == levels[-1], -1.0, 0.0))
    return out


def hierarchical(selected: list[str]) -> list[str]:
    """Add every lower-order term contained in a selected interaction (model hierarchy)."""
    import itertools
    keep = set(selected)
    for t in selected:
        for r in range(1, len(t)):
            for sub in itertools.combinations(t, r):
                keep.add("".join(sub))
    return sorted(keep, key=lambda s: (len(s), s))


# ------------------------------------------------------------------ regression
class Regression:
    """Ordinary least squares with the textbook summaries, CI and PI."""

    def __init__(self, X: pd.DataFrame, y, add_const: bool = True):
        self.names = list(X.columns)
        Xm = sm.add_constant(X, has_constant="add") if add_const else X
        self.res = sm.OLS(np.asarray(y, float), Xm).fit()
        self.add_const = add_const

    @property
    def mse(self) -> float:
        return float(self.res.mse_resid)

    def coefficients(self) -> pd.DataFrame:
        r = self.res
        ci = r.conf_int(0.05)
        return pd.DataFrame({"Term": r.params.index, "Coef": r.params.values, "SE Coef": r.bse.values,
                             "T": r.tvalues.values, "P": r.pvalues.values,
                             "CI low": ci.iloc[:, 0].values, "CI high": ci.iloc[:, 1].values})

    def summary_stats(self) -> dict:
        r = self.res
        h = r.get_influence().hat_matrix_diag
        press = float(np.sum((r.resid / (1 - h)) ** 2))
        sst = float(np.sum((r.model.endog - r.model.endog.mean()) ** 2))
        return {"n": int(r.nobs), "p": int(r.df_model + 1), "S": float(np.sqrt(r.mse_resid)),
                "R2": float(r.rsquared), "R2_adj": float(r.rsquared_adj), "R2_pred": 1 - press / sst,
                "F": float(r.fvalue), "F_df1": int(r.df_model), "F_df2": int(r.df_resid), "F_P": float(r.f_pvalue),
                "MSE": float(r.mse_resid), "PRESS": press}

    def anova(self) -> pd.DataFrame:
        r = self.res
        ssr = float(r.ess)
        sse = float(r.ssr)
        return pd.DataFrame([
            {"Source": "Regression", "DF": int(r.df_model), "SS": ssr, "MS": ssr / r.df_model,
             "F": float(r.fvalue), "P": float(r.f_pvalue)},
            {"Source": "Residual error", "DF": int(r.df_resid), "SS": sse, "MS": sse / r.df_resid, "F": np.nan, "P": np.nan},
            {"Source": "Total", "DF": int(r.df_model + r.df_resid), "SS": ssr + sse, "MS": np.nan, "F": np.nan, "P": np.nan},
        ])

    def predict(self, X0: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        X0 = X0[self.names]
        Xm = sm.add_constant(X0, has_constant="add") if self.add_const else X0
        sf = self.res.get_prediction(Xm).summary_frame(alpha)
        return pd.DataFrame({"fit": sf["mean"].values, "se_fit": sf["mean_se"].values,
                             "CI low": sf["mean_ci_lower"].values, "CI high": sf["mean_ci_upper"].values,
                             "PI low": sf["obs_ci_lower"].values, "PI high": sf["obs_ci_upper"].values})


# ------------------------------------------------------------------ probability plots
def plotting_positions(n: int) -> np.ndarray:
    """Median-rank plotting positions (i - 0.3) / (n + 0.4)."""
    i = np.arange(1, n + 1)
    return (i - 0.3) / (n + 0.4)


def fit_distribution(x: np.ndarray, dist: str) -> dict:
    """Maximum likelihood fit of a normal, lognormal or two-parameter Weibull distribution."""
    x = np.asarray(x, float)
    # Normal and lognormal: sample mean and sample standard deviation (n - 1), the
    # estimates assumed by the Anderson-Darling normality tables.
    if dist == "normal":
        mu, sigma = x.mean(), x.std(ddof=1)
        return {"dist": dist, "loc": mu, "scale": sigma, "cdf": lambda v: stats.norm.cdf(v, mu, sigma)}
    if dist == "lognormal":
        lx = np.log(x)
        mu, sigma = lx.mean(), lx.std(ddof=1)
        return {"dist": dist, "loc": mu, "scale": sigma, "cdf": lambda v: stats.norm.cdf(np.log(v), mu, sigma)}
    if dist == "weibull":
        shape, _, scale = stats.weibull_min.fit(x, floc=0)
        return {"dist": dist, "shape": shape, "scale": scale,
                "cdf": lambda v: stats.weibull_min.cdf(v, shape, 0, scale)}
    raise ValueError(dist)


def anderson_darling(x: np.ndarray, cdf) -> float:
    """Anderson-Darling statistic A^2 against a fully specified (fitted) distribution."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    F = np.clip(cdf(x), 1e-12, 1 - 1e-12)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1]))))


def ad_normal_pvalue(a2: float, n: int) -> float:
    """P-value of the Anderson-Darling normality test with estimated mean and variance
    (D'Agostino and Stephens, as used by Minitab)."""
    a = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
    if a >= 10:      # far outside the tabulated range: the p-value is zero to any precision
        return 0.0
    if a >= 0.6:
        p = np.exp(1.2937 - 5.709 * a + 0.0186 * a ** 2)
    elif a >= 0.34:
        p = np.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a >= 0.2:
        p = 1 - np.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = 1 - np.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    return float(min(max(p, 0.0), 1.0))


def probability_plot_data(x: np.ndarray, dist: str) -> dict:
    """Ordered data, the linearizing transform of the plotting positions, the fitted line,
    the probability plot correlation coefficient (PPCC) and A^2."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    p = plotting_positions(n)
    fit = fit_distribution(x, dist)
    if dist == "normal":
        q = stats.norm.ppf(p)
        xt = x
        line_x = fit["loc"] + fit["scale"] * q
    elif dist == "lognormal":
        q = stats.norm.ppf(p)
        xt = np.log(x)
        line_x = np.exp(fit["loc"] + fit["scale"] * q)
    else:
        q = np.log(-np.log(1 - p))
        xt = np.log(x)
        line_x = fit["scale"] * np.exp(q / fit["shape"])
    r = float(np.corrcoef(xt, q)[0, 1])
    a2 = anderson_darling(x, fit["cdf"])
    out = {"x": x, "q": q, "p": p, "line_x": line_x, "ppcc": r, "AD": a2, "fit": fit, "n": n}
    if dist in ("normal", "lognormal"):
        out["AD_p"] = ad_normal_pvalue(a2, n)
    return out


# ------------------------------------------------------------------ response surfaces
def second_order_columns(df: pd.DataFrame, coded_cols: list[str], names: list[str]) -> list[str]:
    """Add linear, pure quadratic and two-factor interaction columns of a second-order model.

    coded_cols are the coded variables (u1, u2, ...), names their letters. Returns the
    column names in the order linear, square, interaction.
    """
    import itertools
    lin, sq, inter = [], [], []
    for c, n in zip(coded_cols, names):
        df[n] = df[c]
        lin.append(n)
    for c, n in zip(coded_cols, names):
        df[n + n] = df[c] ** 2
        sq.append(n + n)
    for (c1, n1), (c2, n2) in itertools.combinations(zip(coded_cols, names), 2):
        df[n1 + n2] = df[c1] * df[c2]
        inter.append(n1 + n2)
    return lin + sq + inter


def canonical_analysis(coef: dict, names: list[str]) -> dict:
    """Stationary point and eigenvalues of a fitted second-order model.

    coef maps 'const', the letters, their squares ('AA') and interactions ('AB') to
    coefficients. y = b0 + x'b + x'Bx with B holding the squares on the diagonal and
    half the interaction coefficients off the diagonal (textbook notation).
    """
    k = len(names)
    b = np.array([coef[n] for n in names])
    B = np.zeros((k, k))
    for i, n in enumerate(names):
        B[i, i] = coef[n + n]
    for i in range(k):
        for j in range(i + 1, k):
            B[i, j] = B[j, i] = coef[names[i] + names[j]] / 2
    xs = -0.5 * np.linalg.solve(B, b)
    ys = coef["const"] + 0.5 * xs @ b
    lam, vec = np.linalg.eigh(B)
    nature = "maximum" if np.all(lam < 0) else "minimum" if np.all(lam > 0) else "saddle point"
    return {"b": b, "B": B, "x_s": xs, "y_s": float(ys), "eigenvalues": lam, "eigenvectors": vec, "nature": nature}


# ------------------------------------------------------------------ multiple comparisons
def fisher_lsd(means: pd.Series, n_per_group: int, mse: float, df_error: int, alpha: float = 0.05) -> tuple[float, pd.DataFrame]:
    """Fisher least significant difference for equal group sizes and all pairwise differences."""
    lsd = stats.t.ppf(1 - alpha / 2, df_error) * np.sqrt(2 * mse / n_per_group)
    rows = []
    levels = list(means.index)
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            d = means[levels[j]] - means[levels[i]]
            rows.append({"pair": f"{levels[j]} - {levels[i]}", "difference": d, "significant": abs(d) > lsd})
    return float(lsd), pd.DataFrame(rows)
