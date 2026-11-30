"""Every appendix table and figure, in order. register() numbers them; write_appendix() renders them.

The report guidelines put all figures, graphs and tables in the appendix, so the body
only cites them. Numbers are assigned here, before the body is written.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from report_helpers import S, fig, num, pct, pval, table

SECTIONS = [
    ("A", "Data and experimental set-up"),
    ("B", "Probability plots"),
    ("C", "Response versus one factor; decisions for two and multiple samples"),
    ("D", "Regression"),
    ("E", "Full 2^{5} factorial design"),
    ("F", "Fractional factorial designs"),
    ("G", "Response surface method"),
    ("H", "Validation"),
]


# ------------------------------------------------------------------ helpers
def _nz(text: str) -> str:
    """Drop the sign of a negative zero such as '-0.0000'."""
    return text[1:] if re.fullmatch(r"-0(\.0+)?", text) else text


def _fmt(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = df.copy()
    for c, f in spec.items():
        if c in out:
            out[c] = [_nz(f(v)) if not (isinstance(v, float) and np.isnan(v)) else "" for v in out[c]]
    return out


def _g(v) -> str:
    """Integer-looking numbers without a trailing '.0'."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:g}"


def _sensors(v) -> str:
    n = S.get("rsm", {}).get("n_usable_dev")
    if str(v) in ("all", "nan", "None") or (n and float(v) >= n):
        return "all usable"
    return _g(v)


def _anova_fmt(t):
    t = t.copy()
    t["DF"] = t["DF"].map(lambda v: f"{int(v)}")
    return _fmt(t, {"SS": lambda v: f"{v:.6f}", "MS": lambda v: f"{v:.6f}", "F": lambda v: f"{v:.2f}", "P": pval})


def _decision(p):
    return "Reject H_{0}" if p < 0.05 else "Do not reject H_{0}"


# ------------------------------------------------------------------ appendix A
def t_data_overview():
    d = S["data"]
    rows = [("Production runs", num(d["runs"], 0)), ("Sensors (columns)", num(d["sensors"], 0)),
            ("Fails / passes", f"{d['fails']} / {num(d['passes'], 0)}"), ("Overall fail rate", pct(d["fail_rate"])),
            ("Period (after repairing the time stamps)", f"{d['first_run'][:10]} to {d['last_run'][:10]}"),
            ("Time stamps repaired (day and month swapped in the export)", str(d["time_stamps_repaired"])),
            ("Repeated time stamps (runs after the first)", str(d["repeated_timestamps"])),
            ("Missing cells", f"{d['missing_cells_pct']:.2f}%"), ("Constant sensors", str(d["sensors_constant"])),
            ("Sensors missing in more than 50% of runs", str(d["sensors_missing_over_50pct"])),
            ("Sensors without missing values", str(d["sensors_complete"])),
            ("Usable sensors, all runs (not constant, at most 50% missing)", str(d["sensors_usable"])),
            ("Usable sensors, development runs", str(S.get("rsm", {}).get("n_usable_dev", "")))]
    return pd.DataFrame(rows, columns=["Property", "Value"])


def t_split():
    t = table("t01_time_split")
    t["Fail rate (%)"] = t["Fail rate (%)"].map(lambda v: f"{v:.2f}")
    t["Runs"] = t["Runs"].map(lambda v: num(int(v), 0))
    return t


def t_factors():
    t = table("t05_factor_levels")
    t["Coding"] = "log10"
    for c in ("Low (-1)", "Center (0)", "High (+1)"):
        t[c] = [f"{v:.3g}" for v in t[c]]
    return t


def t_leaves():
    t = table("t06b_leaves_reached")
    t["Learning rate"] = t["Learning rate"].map(_g)
    t["Fail weight"] = t["Fail weight"].map(_g)
    t = t.rename(columns={"Fail weight": "Fail-class weight", "Leaf limit": "Leaf limit (C)", "Most leaves": "Most leaves in a tree"})
    return _fmt(t, {"Mean leaves per tree": lambda v: f"{v:.1f}"})


def t_plan():
    s, rsm = S["screening"], S.get("rsm", {})
    rows = [
        ("1 Noise study", "Center setting, 100 partitions", "100", "1001 to 1100", "Distribution and size of the noise; power"),
        ("2 Screening", "2^{5} full factorial + center point, 3 blocks", str(s["n_runs"]), "1, 2, 3", "Effects, interactions, curvature"),
        ("3 One-factor study", f"Factor {S['ofat']['letter']} at 6 levels, others at center", "60", "2001 to 2010",
         "Error bars, box plots, two- and multi-sample tests, regression"),
        ("4 Steepest ascent", f"{len(rsm.get('path', []))} points on the path, 3 blocks", str(3 * len(rsm.get("path", []))), "1, 2, 3", "Move toward the optimum"),
        ("5 Central composite design", "Face-centered CCD in 4 factors, 3 blocks", str(rsm.get("n_runs", "")), "1, 2, 3", "Second-order model, optimum"),
        ("6 Confirmation", "4 configurations, 20 fresh partitions", "80", "3001 to 3020", "Unbiased check of the optimum"),
        ("7 Holdout check", "4 configurations fitted once on all development runs, then 20 times on 90% subsamples", "84 fits",
         "none (subsamples 4001 to 4020)", "Newest 20% of the production runs"),
    ]
    return pd.DataFrame(rows, columns=["Experiment", "Design", "Runs", "Partition seeds", "Purpose"])


# ------------------------------------------------------------------ appendix B
def t_sensor_fits():
    t = table("t03_sensor_probability_fits").rename(columns={"AD": "A²", "AD P-value": "P (A²)"})
    t["Best fit"] = t["Best fit"].map({True: "yes", False: ""})
    t["Distribution"] = t["Distribution"].str.capitalize()
    t["n"] = t["n"].map(lambda v: num(int(v), 0))
    return _fmt(t[["Sensor", "Distribution", "Best fit", "n", "Parameters", "PPCC", "A²", "P (A²)"]],
                {"PPCC": lambda v: f"{v:.4f}", "A²": lambda v: f"{v:.2f}", "P (A²)": pval})


def t_best_counts():
    return table("t02b_best_fit_counts")


def t_response_fits():
    t = table("t04_response_distribution_fits").rename(columns={"AD": "A²", "AD P-value": "P (A²)"})
    t["Distribution"] = t["Distribution"].str.capitalize()
    return _fmt(t, {"PPCC": lambda v: f"{v:.4f}", "A²": lambda v: f"{v:.2f}", "P (A²)": pval})


# ------------------------------------------------------------------ appendix C
def t_ofat_summary():
    t = table("t19_ofat_summary")
    t["Level"] = t["Level"].map(_g)
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in ("Mean", "SD", "CI low", "CI high")})


def t_ofat_anova():
    a = table("t20_ofat_anova_oneway")
    a.insert(0, "Analysis", ["One-way"] + [""] * (len(a) - 1))
    b = table("t21_ofat_anova_rcbd")
    b.insert(0, "Analysis", ["Randomized complete block"] + [""] * (len(b) - 1))
    return _anova_fmt(pd.concat([a, b], ignore_index=True))


def t_lsd():
    t = table("t22_ofat_fisher_lsd")
    t["pair"] = t["pair"].map(lambda s: " - ".join(_g(x.strip()) for x in s.split(" - ")))
    t["significant"] = t["significant"].map({True: "yes", False: "no"})
    t = t.rename(columns={"pair": "Pair (sensors kept)", "difference": "Difference in mean AUC", "significant": "Exceeds LSD"})
    return _fmt(t, {"Difference in mean AUC": lambda v: f"{v:.5f}"})


def t_tests_summary():
    o, d = S["ofat"]["two_sample"], S["data"]
    v = S.get("validation", {}).get("paired", {})
    rf = S.get("validation", {}).get("refit_test", {})
    hl, ll = _g(o["high_level"]), _g(o["low_level"])
    rt, wc, rc = d["runs_test"], d["weekly_chi2"], S["ofat"]["rcbd_checks"]
    rows = [
        ("Fails cluster in time (development runs)", "Runs test (exact, one-sided)", f"{rt['runs']} runs ({rt['expected']:.1f} expected)", "-",
         pval(rt["P_exact_one_sided"]), _decision(rt["P_exact_one_sided"])),
        ("Weekly fail rates equal (development runs)", "Chi-square test of homogeneity", f"χ^{{2}} = {wc['chi2']:.1f}",
         str(wc["df"]), pval(wc["P"]), _decision(wc["P"])),
        ("Same, without the chi-square approximation", "Monte Carlo test, fixed margins", f"{num(wc['draws'], 0)} draws", "-",
         pval(wc["P_monte_carlo"]), _decision(wc["P_monte_carlo"])),
        ("Fail rate, development versus holdout", "Two-proportion z test", f"z_{{0}} = {d['prop_test_z0']:.2f}", "-", pval(d["prop_test_p"]), _decision(d["prop_test_p"])),
        ("Same, variance inflated by the weekly dispersion", "Adjusted z test", f"z_{{0}} = {d['prop_test_z_adj']:.2f}", "-", pval(d["prop_test_p_adj"]), _decision(d["prop_test_p_adj"])),
        (f"Variances, {hl} versus {ll} sensors", "F test", f"f_{{0}} = {o['F0']:.3f}", "9, 9", pval(o["F_P"]), _decision(o["F_P"])),
        (f"Variances, {hl} versus {ll} sensors (paired)", "Pitman-Morgan test", f"t_{{0}} = {o['pitman_t']:.2f}", str(o["pitman_df"]), pval(o["pitman_P"]), _decision(o["pitman_P"])),
        (f"Means, {hl} versus {ll} sensors", "Pooled two-sample t test", f"t_{{0}} = {o['t_pooled']:.2f}", str(o["df_pooled"]), pval(o["P_pooled"]), _decision(o["P_pooled"])),
        (f"Mean difference, {hl} versus {ll} sensors", "Paired t test", f"t_{{0}} = {o['t_paired']:.2f}", str(o["df_paired"]), pval(o["P_paired"]), _decision(o["P_paired"])),
    ]
    crd = pd.DataFrame(S["ofat"]["crd"]); rcbd = pd.DataFrame(S["ofat"]["rcbd"])
    r1, r2 = crd.iloc[0], rcbd.iloc[0]
    rows += [("Six levels of sensors kept", "One-way ANOVA", f"f_{{0}} = {r1['F']:.2f}", f"{int(r1['DF'])}, {int(crd.iloc[1]['DF'])}", pval(r1["P"]), _decision(r1["P"])),
             ("Six levels of sensors kept", "Randomized complete block ANOVA", f"f_{{0}} = {r2['F']:.2f}", f"{int(r2['DF'])}, {int(rcbd.iloc[2]['DF'])}", pval(r2["P"]), _decision(r2["P"])),
             ("Levels and partitions additive", "Tukey's test for nonadditivity", f"f_{{0}} = {rc['tukey_F']:.2f}", f"1, {int(rcbd.iloc[2]['DF']) - 1}", pval(rc["tukey_P"]), _decision(rc["tukey_P"])),
             ("Six levels, sphericity not assumed", "Greenhouse-Geisser corrected F test", f"ε = {rc['gg_epsilon']:.2f}",
              f"{rc['gg_epsilon'] * int(r2['DF']):.1f}, {rc['gg_epsilon'] * int(rcbd.iloc[2]['DF']):.1f}", pval(rc["gg_P"]), _decision(rc["gg_P"]))]
    if v:
        rows += [("Mean difference, RSM optimum versus default", "Paired t test (one-sided)", f"t_{{0}} = {v['t0']:.2f}", str(v["df"]), pval(v["P"]), _decision(v["P"])),
                 ("Mean difference, RSM optimum versus default", "Two-sample t test (unpaired, one-sided)", f"t_{{0}} = {v['two_sample_t0']:.2f}", str(2 * v["n"] - 2), pval(v["two_sample_P"]), _decision(v["two_sample_P"])),
                 ("Variances, RSM optimum versus default", "F test (needs independent samples)", f"f_{{0}} = {v['F0']:.3f}", f"{v['n'] - 1}, {v['n'] - 1}", pval(v["F_P"]), "Not valid: r = " + f"{v['corr']:.2f}"),
                 ("Variances, RSM optimum versus default (paired)", "Pitman-Morgan test", f"t_{{0}} = {v['pitman_t']:.2f}", str(v["pitman_df"]), pval(v["pitman_P"]), _decision(v["pitman_P"]))]
    if rf:
        cmp_ = S["validation"]["refit_compare"]
        od, co = cmp_["optimum_vs_default"], cmp_["center_vs_optimum"]
        rows += [("Holdout AUC, RSM optimum versus default, 20 refits", "Paired t test (given the holdout runs)", f"t_{{0}} = {rf['t0']:.2f}", str(rf["df"]), pval(rf["P"]), _decision(rf["P"])),
                 ("Same, with the holdout runs resampled", "Two-way bootstrap", f"({od['ci_two_way'][0]:+.3f}, {od['ci_two_way'][1]:+.3f})", "-", pval(od["P_two_way"]), _decision(od["P_two_way"])),
                 ("Holdout AUC, design center versus RSM optimum, 20 refits", "Paired t test (given the holdout runs)", f"t_{{0}} = {co['t0']:.2f}", "19", pval(co["P_refit"]), _decision(co["P_refit"])),
                 ("Same, with the holdout runs resampled", "Two-way bootstrap", f"({co['ci_two_way'][0]:+.3f}, {co['ci_two_way'][1]:+.3f})", "-", pval(co["P_two_way"]), _decision(co["P_two_way"]))]
    return pd.DataFrame(rows, columns=["Question", "Test", "Statistic", "DF", "P-value", "Decision (α = 0.05)"])


# ------------------------------------------------------------------ appendix D
def t_ofat_regression():
    rows = []
    for name in ("linear", "quadratic"):
        m = S["ofat"][name]
        for c in m["coefficients"]:
            rows.append({"Model": name.capitalize(), "Term": c["Term"], "Coef": f"{c['Coef']:.5f}", "SE Coef": f"{c['SE Coef']:.5f}",
                         "T": f"{c['T']:.2f}", "P": pval(c["P"])})
        rows.append({"Model": "", "Term": f"S = {m['S']:.4f}, R-sq = {100 * m['R2']:.1f}%, R-sq(adj) = {100 * m['R2_adj']:.1f}%, "
                     f"lack of fit F = {m['lof']['F']:.2f} (P = {pval(m['lof']['P'])})", "Coef": "", "SE Coef": "", "T": "", "P": ""})
    return _fmt(pd.DataFrame(rows), {})


def t_ofat_intervals():
    t = table("t25_ofat_regression_intervals")
    t["Level"] = t["Level"].map(_g)
    t = t[["Level", "fit", "CI low", "CI high", "PI low", "PI high"]].rename(columns={"fit": "Fitted AUC"})
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Level"})


def t_reg_coefs():
    t = table("t12_regression_coefficients")
    return _fmt(t[["Term", "Coef", "SE Coef", "T", "P", "CI low", "CI high"]],
                {"Coef": lambda v: f"{v:.5f}", "SE Coef": lambda v: f"{v:.5f}", "T": lambda v: f"{v:.2f}", "P": pval,
                 "CI low": lambda v: f"{v:.5f}", "CI high": lambda v: f"{v:.5f}"})


def t_reg_anova():
    return _anova_fmt(table("t13_regression_anova"))


def t_reg_predictions():
    t = table("t14_regression_predictions")
    t = t[["Point", "fit", "CI low", "CI high", "PI low", "PI high", "Observed mean (3 blocks)"]].rename(columns={"fit": "Fitted AUC"})
    t["Point"] = t["Point"].str.replace(r"^center \(.*\)$", "center", regex=True)
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Point"})


# ------------------------------------------------------------------ appendix E
def t_design_responses():
    d = table("t06_design_matrix")
    r = table("t07_factorial_responses")
    m = r.merge(d[["treatment", "xA", "xB", "xC", "xD", "xE"]], on="treatment")
    for l in "ABCDE":
        m[l] = m[f"x{l}"].map(lambda v: "+" if v > 0 else ("-" if v < 0 else "0"))
    m = m.sort_values("std_order")
    m = m[["std_order", "treatment", "A", "B", "C", "D", "E", "Block 1", "Block 2", "Block 3", "Mean", "SD"]]
    m = m.rename(columns={"std_order": "Std order", "treatment": "Treatment"})
    return _fmt(m, {c: lambda v: f"{v:.4f}" for c in ("Block 1", "Block 2", "Block 3", "Mean", "SD")})


def t_effects():
    t = table("t08_effects_full")
    adj = table("t08c_effects_adjusted_error").set_index("term")["P"]
    t["P_adj"] = t["term"].map(adj)
    t["significant"] = t["significant"].map({True: "yes", False: ""})
    t = t[["term", "effect", "coefficient", "T", "P", "% contribution", "significant", "P_adj"]].rename(
        columns={"term": "Term", "effect": "Effect", "coefficient": "Coefficient", "% contribution": "Contribution (%)",
                 "significant": "P < 0.05", "P_adj": "P, D x B removed"})
    return _fmt(t, {"Effect": lambda v: f"{v:.4f}", "Coefficient": lambda v: f"{v:.4f}", "T": lambda v: f"{v:.2f}", "P": pval,
                    "Contribution (%)": lambda v: f"{v:.2f}", "P, D x B removed": pval})


def t_anova_grouped():
    return _anova_fmt(table("t10_anova_full_grouped"))


def t_anova_reduced():
    return _anova_fmt(table("t11_anova_reduced"))


def t_time():
    t = table("t18_effects_training_time").sort_values("P").head(6)
    t = t[["term", "effect", "time factor", "P"]].rename(columns={"term": "Term", "effect": "Effect on log10(seconds)",
                                                                   "time factor": "Multiplies fit time by"})
    return _fmt(t, {"Effect on log10(seconds)": lambda v: f"{v:.3f}", "Multiplies fit time by": lambda v: f"{v:.2f}", "P": pval})


def t_subset():
    t = table("t08b_effects_D_high_E_low")[["term", "effect", "SE", "P"]].rename(columns={"term": "Term", "effect": "Effect"})
    return _fmt(t, {"Effect": lambda v: f"{v:.4f}", "SE": lambda v: f"{v:.4f}", "P": pval})


# ------------------------------------------------------------------ appendix F
def t_fractions():
    t = table("t17_fraction_comparison")
    # the half-fraction estimate equals the sum of the aliased full-design effects (stated in the caption)
    assert np.allclose(t["Half effect"].dropna(), t["Half alias sum (full design)"].dropna())
    t = t.rename(columns={"term": "Term", "Full 2^5 effect": "Full effect", "Full P": "P (full)", "Half effect": "Half effect",
                          "Half P": "P (half)", "Half alias": "Half: aliased with",
                          "Quarter effect": "Quarter effect", "Quarter P": "P (quarter)", "Quarter alias": "Quarter: aliased with"})
    cols = ["Term", "Full effect", "P (full)", "Half effect", "P (half)", "Half: aliased with",
            "Quarter effect", "P (quarter)", "Quarter: aliased with"]
    t = t[[c for c in cols if c in t.columns]]
    return _fmt(t, {"Full effect": lambda v: f"{v:.4f}", "Half effect": lambda v: f"{v:.4f}", "Quarter effect": lambda v: f"{v:.4f}",
                    "P (full)": pval, "P (half)": pval, "P (quarter)": pval})


# ------------------------------------------------------------------ appendix G
def t_rsm_path():
    t = table("t26_rsm_path")
    t = t.rename(columns={"step": "Step", "learning_rate": "Learning rate", "n_trees": "Trees", "max_leaves": "Leaves",
                          "top_k": "Sensors kept", "fail_weight": "Fail-class weight"})
    t["Learning rate"] = t["Learning rate"].map(lambda v: f"{v:.4f}")
    for c in ("Trees", "Leaves", "Fail-class weight"):
        t[c] = t[c].map(_g)
    t["Sensors kept"] = t["Sensors kept"].map(_sensors)
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in ("Block 1", "Block 2", "Block 3", "Mean", "SD")})


def t_ccd_levels():
    t = table("t27_ccd_levels")
    for c in ("-1", "0", "+1"):
        t[c] = [f"{v:.3g}" for v in t[c]]
    return t


def t_ccd_runs():
    t = table("t28_ccd_responses")
    for l in "ABCD":
        t[l] = t[f"u{l}"].map(lambda v: f"{v:+.0f}" if v != 0 else "0")
    t = t[["run", "point_type", "A", "B", "C", "D", "learning_rate", "n_trees", "max_leaves", "top_k", "Block 1", "Block 2", "Block 3", "Mean"]]
    t = t.rename(columns={"run": "Run", "point_type": "Point", "learning_rate": "Learning rate", "n_trees": "Trees",
                          "max_leaves": "Leaves", "top_k": "Sensors"})
    t["Learning rate"] = t["Learning rate"].map(lambda v: f"{v:.3f}")
    for c in ("Trees", "Leaves", "Sensors"):
        t[c] = t[c].map(_g)
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in ("Block 1", "Block 2", "Block 3", "Mean")})


def t_rsm_anova():
    return _anova_fmt(table("t29_rsm_anova"))


def t_rsm_coefs():
    t = table("t29b_rsm_coefficients")
    return _fmt(t[["Term", "Coef", "SE Coef", "T", "P"]], {"Coef": lambda v: f"{v:.5f}", "SE Coef": lambda v: f"{v:.5f}",
                                                         "T": lambda v: f"{v:.2f}", "P": pval})


def t_rsm_optimum():
    t = table("t29c_rsm_optimum")
    t["Optimum (natural)"] = [f"{v:.4g}" for v in t["Optimum (natural)"]]
    return _fmt(t, {"Stationary point (coded)": lambda v: f"{v:.2f}", "Optimum (coded)": lambda v: f"{v:.3f}"})


def t_optimum_by_partition():
    t = table("t29e_rsm_optimum_by_partition")
    t = t[["Partition", "Learning rate", "Trees", "Leaves per tree", "Sensors kept", "Predicted AUC", "Linear A", "Linear D"]]
    for c in ("Trees", "Leaves per tree", "Sensors kept", "Partition"):
        t[c] = t[c].map(_g)
    t = t.rename(columns={"Linear A": "Linear term A", "Linear D": "Linear term D"})
    return _fmt(t, {"Learning rate": lambda v: f"{v:.3f}", "Predicted AUC": lambda v: f"{v:.4f}",
                    "Linear term A": lambda v: f"{v:+.4f}", "Linear term D": lambda v: f"{v:+.4f}"})


def t_eigen():
    e = table("t29d_rsm_eigen")
    keep = ["Eigenvalue", "Value", "Dominant direction"] + [c for c in e.columns if c.startswith("w_")]
    e = e[keep].rename(columns={c: f"Weight on {c[2:]}" for c in e.columns if c.startswith("w_")})
    return _fmt(e, {c: (lambda v: f"{v:.5f}") if c == "Value" else (lambda v: f"{v:.3f}") for c in e.columns if c.startswith(("Value", "Weight"))})


# ------------------------------------------------------------------ appendix H
def t_val_configs():
    t = table("t30_validation_configs")
    t["Learning rate"] = t["Learning rate"].map(lambda v: f"{v:.3f}")
    t["Fail weight"] = t["Fail weight"].map(lambda v: f"{float(v):.3g}")
    for c in ("Trees", "Max leaves"):
        t[c] = t[c].map(_g)
    t["Top k"] = t["Top k"].map(_sensors)
    return t.rename(columns={"Max leaves": "Leaves per tree", "Top k": "Sensors kept", "Fail weight": "Fail-class weight"})


def t_confirmation():
    t = table("t31_confirmation_summary").rename(columns={"min": "Min", "max": "Max"})
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Configuration"})


def t_pairs():
    t = table("t31b_confirmation_pairs").rename(columns={"t0": "t_{0}"})
    return _fmt(t, {"Mean difference": lambda v: f"{v:+.4f}", "SD": lambda v: f"{v:.4f}", "t_{0}": lambda v: f"{v:.2f}", "P (two-sided)": pval})


def t_holdout():
    t = table("t32_holdout_results").rename(columns={"CV AUC (20 partitions)": "Cross-validated AUC (20 partitions)"})
    return _fmt(t, {c: lambda v: f"{v:.3f}" for c in ("Holdout AUC", "Bootstrap 2.5%", "Bootstrap 97.5%", "Cross-validated AUC (20 partitions)")})


def t_refits():
    t = table("t34_holdout_refit_summary").rename(columns={"min": "Min", "max": "Max"})
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Configuration"})


def t_gap():
    t = table("t35_cv_holdout_gap").rename(columns={"CV AUC (20 partitions)": "Cross-validated AUC (20 partitions)"})
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Configuration"})


# ------------------------------------------------------------------ registry
def register(R):
    L = S["ofat"]["letter"]
    T, F = "Table", "Figure"
    sc, d, va = S["screening"], S["data"], S.get("validation", {})
    tb = sc["time_B_factor"]
    n_sensor = next(r["n"] for r in d["pick_fits"])
    items = [
        ("A", "t:data", T, "SECOM data set overview", t_data_overview, dict(widths=[11, 4])),
        ("A", "t:split", T, "Time-ordered split into development and holdout runs", t_split,
         dict(widths=[4.4, 1.6, 1.6, 2.4, 3.0, 3.0], right=("From", "To"))),
        ("A", "f:data", F, f"(a) Weekly fail rate. Dark bars: the {d['weekly_chi2']['weeks']} development weeks with at least 20 "
                           "production runs, used for the quoted range and the chi-square test; light bars: the partial first week "
                           "and the holdout period (the week in which the holdout starts is split at the dashed line). (b) "
                           "Distribution of the share of missing values per sensor (log scale)", "f01_data_overview", {}),
        ("A", "t:factors", T, "Factors and levels; coded values on a log10 scale, center = geometric mean of the levels", t_factors, dict(widths=[1.4, 5.4, 2.2, 2.2, 2.2, 1.6])),
        ("A", "t:leaves", T, f"Leaves per tree actually grown with 600 trees on one training fold ({num(sc['train_fold_runs'], 0)} "
                             "production runs); every leaf keeps at least 20 production runs, so no tree reaches 64 leaves", t_leaves,
         dict(font=7.5)),
        ("A", "t:plan", T, "Sequence of experiments. One run = one setting evaluated on one partition (5-fold cross-validation)", t_plan,
         dict(widths=[3.0, 4.8, 1.2, 2.3, 4.7], font=7.5)),
        ("B", "t:bestcounts", T, "Best-fitting distribution over the eligible sensors, by the Anderson-Darling statistic and by the PPCC", t_best_counts, {}),
        ("B", "t:sensorfits", T, "Fit statistics of the probability plots in the next figure. No P-value is computed for the Weibull A²; "
                                 "median-rank plotting positions", t_sensor_fits,
         dict(font=7.5, widths=[1.2, 1.9, 1.1, 1.0, 4.8, 1.5, 1.3, 1.4])),
        ("B", "f:sensors", F, f"Normal, lognormal and Weibull probability plots of three sensors (n = {num(n_sensor, 0)} each). Blue points: "
                              "best-fitting distribution. PPCC: probability plot correlation coefficient; A²: Anderson-Darling statistic",
         "f02_sensor_probability_plots", dict(width=15.5)),
        ("B", "f:noise", F, "Noise study of the response at the design center: probability plots of 500 single-fold AUC values and of 100 run responses, histogram, and the detectable effect of the 2^{5} design versus the number of blocks", "f03_response_noise", {}),
        ("B", "t:noisefits", T, "Distribution fits of the response in the noise study. No P-value is computed for the Weibull A²", t_response_fits, {}),
        ("C", "f:ofat", F, f"Cross-validated AUC versus the number of sensors kept ({L}), other factors at the design center, 10 partitions per level: (a) mean with 95% confidence interval, (b) box plots", "f09_one_factor_study", {}),
        ("C", "t:ofatsum", T, "Summary statistics per level of sensors kept (10 partitions each)", t_ofat_summary, {}),
        ("C", "t:ofatanova", T, "Single-factor ANOVA (completely randomized view) and randomized complete block ANOVA (partitions as blocks)", t_ofat_anova, dict(font=7.5)),
        ("C", "t:lsd", T, f"Fisher least significant difference (LSD) comparisons of the six levels (α = 0.05, LSD = {S['ofat']['lsd']:.5f})", t_lsd,
         dict(right=("Exceeds LSD",))),
        ("C", "t:tests", T, "Summary of the hypothesis tests of Sections 4.3 and 4.7", t_tests_summary, dict(font=7.0, widths=[4.6, 3.6, 2.4, 1.1, 1.5, 2.6])),
        ("D", "f:ofatreg", F, f"{S['ofat']['chosen_model'].capitalize()} regression of the AUC on the coded level of sensors kept "
                              "(log scale), with 95% confidence and prediction intervals", "f10_one_factor_regression", dict(width=13.5)),
        ("D", "t:ofatreg", T, "Simple linear and quadratic regression of the AUC on the coded level x of sensors kept (ordinary least squares)", t_ofat_regression, dict(font=7.5, widths=[1.6, 6.4, 1.9, 1.9, 1.8, 2.0])),
        ("D", "t:ofatint", T, "Fitted values with 95% confidence intervals (CI) on the mean and prediction intervals (PI) for a new run", t_ofat_intervals, {}),
        ("D", "t:regcoef", T, "Multiple regression of the AUC on the coded factors with block indicators (reduced factorial model, 96 factorial runs; block coefficients not shown)", t_reg_coefs, {}),
        ("D", "t:reganova", T, "ANOVA of the multiple regression: blocks, then the factor terms", t_reg_anova, {}),
        ("D", "t:regpred", T, "Predictions of the multiple regression with 95% CI and PI, averaged over the three partitions", t_reg_predictions,
         dict(font=7.5, widths=[3.4, 1.8, 1.7, 1.7, 1.7, 1.7, 3.0])),
        ("D", "f:resid", F, "Residual analysis of the reduced model with blocks; (c) residuals by block and level of D: residuals "
                            "of opposite sign within a block show the D-by-block interaction", "f07_residuals_factorial", {}),
        ("E", "t:design", T, "2^{5} design in standard order with the center point: coded levels, AUC per block, mean and standard deviation", t_design_responses,
         dict(font=7, widths=[1.2, 1.8, 0.7, 0.7, 0.7, 0.7, 0.7, 1.6, 1.6, 1.6, 1.6, 1.4])),
        ("E", "t:effects", T, f"Effect estimates of the full 2^{{5}} design with t tests (SE of an effect from the pooled error of the full model, "
                              f"{sc['df_error']} degrees of freedom). Last column: P with the D-by-block interaction taken out of the error "
                              f"({sc['error_adjusted']['df']} degrees of freedom); D is then tested against its own partition variation "
                              "(2 degrees of freedom)", t_effects, dict(font=7.5, right=("P < 0.05",))),
        ("E", "t:anova", T, "ANOVA of the full 2^{5} design with blocks and curvature, effects grouped by order", t_anova_grouped, {}),
        ("E", "t:subset", T, "AUC effects of A, B and C in the 24 screening runs with D = +1 and E = -1 (the conditions of the response surface study)", t_subset, {}),
        ("E", "t:anovared", T, "ANOVA of the reduced model with lack of fit and pure error", t_anova_reduced, {}),
        ("E", "f:effects", F, "(a) Normal probability plot of the 31 effects, with a line through the effects that are not significant; (b) Pareto chart of |t|", "f04_effect_plots", {}),
        ("E", "f:main", F, f"Main effects plot; error bars: 95% confidence intervals on the level means from the error mean square of the "
                           f"full model ({sc['df_error']} degrees of freedom); diamond: mean of the center point; dotted line: mean of the "
                           "32 corner treatments", "f05_main_effects", {}),
        ("E", "f:inter", F, ("Interaction plot of the significant two-factor interaction " + sc["sig_2fi"][0]
                              if len(sc["sig_2fi"]) == 1 else
                              "Interaction plots of the significant two-factor interactions"), "f06_interactions", {}),
        ("E", "t:time", T, f"Secondary response: largest effects on the training time (log10 scale). 600 instead of 100 trees multiplies "
                           f"the fit time by {tb['average']:.2f} on average, by {tb['low_A']:.2f} at the low and {tb['high_A']:.2f} at the "
                           "high learning rate (AB interaction)", t_time, {}),
        ("F", "t:fractions", T, "Main effects and two-factor interactions from the full design, the half fraction (I = ABCDE) and the quarter "
                                "fraction (I = ABD = ACE = BCDE). Each half-fraction estimate equals the sum of the full-design effects it "
                                "is aliased with", t_fractions,
         dict(font=7, widths=[1.0, 1.5, 1.4, 1.5, 1.4, 2.0, 1.5, 1.5, 3.7])),
        ("F", "f:fractions", F, "Effect estimates from the full design and the two fractions", "f08_fraction_comparison", {}),
        ("G", "t:path", T, "Path of steepest ascent from the center of A to D, with the fail-class weight fixed at 1", t_rsm_path,
         dict(font=7.0, right=("Sensors kept",))),
        ("G", "t:ccdlevels", T, "Levels of the face-centered central composite design", t_ccd_levels, {}),
        ("G", "t:ccdruns", T, "Central composite design: coded points, settings and AUC per block", t_ccd_runs,
         dict(font=7, widths=[1.1, 1.35, 0.6, 0.6, 0.6, 0.6, 1.45, 1.0, 1.2, 1.2, 1.35, 1.35, 1.35, 1.35])),
        ("G", "t:rsmanova", T, "ANOVA of the second-order model with blocks, lack of fit and pure error", t_rsm_anova, {}),
        ("G", "t:rsmcoef", T, "Coefficients of the second-order model in coded units", t_rsm_coefs, {}),
        ("G", "t:eigen", T, "Eigenvalues of the matrix of second-order coefficients with their eigenvectors", t_eigen,
         dict(font=7.5, right=("Dominant direction",))),
        ("G", "t:optimum", T, "Stationary point of the fitted surface and the optimum inside the region", t_rsm_optimum, dict(font=7.5)),
        ("G", "t:optpart", T, "The second-order model fitted to each partition alone (25 runs each): bounded optimum and linear terms in "
                              "coded units", t_optimum_by_partition, dict(font=7.5)),
        ("G", "f:path", F, "(a) Steepest ascent, mean and per block; (b) normal probability plot of the second-order model residuals", "f11_rsm_path_residuals", {}),
        ("G", "f:contours", F, "Contour plots of the fitted second-order surface; two factors vary, the other two are held at the optimum (star)", "f12_rsm_contours", {}),
        ("H", "t:valcfg", T, "Configurations compared in the validation", t_val_configs, dict(right=("Sensors kept",))),
        ("H", "t:confirm", T, "Confirmation on 20 fresh partitions (seeds 3001 to 3020)", t_confirmation, dict(font=7.5)),
        ("H", "t:pairs", T, "Paired t tests between the configurations on the 20 fresh partitions", t_pairs,
         dict(font=7.5, widths=[6.4, 2.4, 2.0, 1.8, 2.4])),
        ("H", "f:confirm", F, "(a) Confirmation runs per configuration with mean and 95% CI; shaded: 95% prediction interval of the RSM model at the optimum. (b) Optimum versus default, paired by partition", "f15_confirmation", {}),
        ("H", "t:holdout", T, "Time-ordered holdout check (313 newest runs), one fit per configuration; stratified bootstrap 95% interval of the AUC (2,000 resamples)", t_holdout,
         dict(font=7.2, right=("Fails caught in top 10%",))),
        ("H", "t:refits", T, "Holdout AUC over 20 refits on random 90% subsamples of the development runs (seeds 4001 to 4020)", t_refits, {}),
        ("H", "t:gap", T, "Cross-validated AUC and mean holdout AUC per configuration", t_gap, dict(widths=[4.0, 4.0, 4.0, 2.0])),
        ("H", "f:roc", F, "(a) ROC curves of the default configuration and the RSM optimum on the holdout runs, single fit; (b) holdout AUC of 20 refits per configuration, with the cross-validated AUC of the confirmation for comparison", "f16_holdout_roc", {}),
    ]
    for sec, key, kind, cap, render, opts in items:
        R.add(key, kind, cap, (render, opts), sec)


def _natural_width_cm(path, dpi: float = 220.0, max_cm: float = 16.0) -> float:
    """Print width of a saved figure at its design size (figures are saved at 220 dpi), capped at the text width."""
    from PIL import Image
    with Image.open(path) as im:
        return min(max_cm, im.size[0] / dpi * 2.54)


def write_appendix(rep, R):
    rep.page_break()
    rep.h1("Appendix", numbered=False)
    current = None
    titles = dict(SECTIONS)
    for it in R.items:
        if it["section"] != current:
            current = it["section"]
            rep.h2(f"Appendix {current}: {titles[current]}", numbered=False)
        render, opts = it["render"]
        if it["kind"] == "Figure":
            rep.figure(fig(render), it["caption"], width_cm=opts.get("width", _natural_width_cm(fig(render))))
        else:
            df = render()
            rep.table(df, it["caption"], col_widths_cm=opts.get("widths"), font_size=opts.get("font", 8),
                      right_cols=set(opts.get("right", ())))
