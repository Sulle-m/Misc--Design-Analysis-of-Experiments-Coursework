"""Every appendix table and figure, in order. register() numbers them; write_appendix() renders them.

The report guidelines put all figures, graphs and tables in the appendix, so the body
only cites them. Numbers are assigned here, before the body is written.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from report_helpers import S, fig, num, pct, pval, sig, table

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


# ------------------------------------------------------------------ table builders
def _fmt(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = df.copy()
    for c, f in spec.items():
        if c in out:
            out[c] = [f(v) if not (isinstance(v, float) and np.isnan(v)) else "" for v in out[c]]
    return out


def t_data_overview():
    d = S["data"]
    rows = [("Production runs", num(d["runs"], 0)), ("Sensors (columns)", num(d["sensors"], 0)),
            ("Fails / passes", f"{d['fails']} / {num(d['passes'], 0)}"), ("Overall fail rate", pct(d["fail_rate"])),
            ("Period", f"{d['first_run'][:10]} to {d['last_run'][:10]}"),
            ("Missing cells", f"{d['missing_cells_pct']:.2f}%"), ("Constant sensors", str(d["sensors_constant"])),
            ("Sensors missing in more than 50% of runs", str(d["sensors_missing_over_50pct"])),
            ("Sensors without missing values", str(d["sensors_complete"])),
            ("Usable sensors (not constant, at most 50% missing)", str(d["sensors_usable"])),
            ("Runs sharing a time stamp with another run", str(d["duplicate_timestamps"]))]
    return pd.DataFrame(rows, columns=["Property", "Value"])


def t_split():
    t = table("t01_time_split")
    t["Fail rate (%)"] = t["Fail rate (%)"].map(lambda v: f"{v:.2f}")
    return t


def t_factors():
    t = table("t05_factor_levels")
    t["Coding"] = "log10"
    for c in ("Low (-1)", "Center (0)", "High (+1)"):
        t[c] = [f"{v:.3g}" if v < 1 else f"{v:.4g}" for v in t[c]]
    return t


def t_plan():
    s, rsm = S["screening"], S.get("rsm", {})
    rows = [
        ("1 Noise study", "Center setting, 100 partitions", "100", "1001 to 1100", "Distribution and size of the noise; power"),
        ("2 Screening", "2^{5} full factorial + center point, 3 blocks", str(s["n_runs"]), "1, 2, 3", "Effects, interactions, curvature"),
        ("3 One-factor study", f"Factor {S['ofat']['letter']} at 6 levels, others at center", "60", "2001 to 2010",
         "Error bars, box plots, two- and multi-sample tests, regression"),
        ("4 Steepest ascent", "7 points on the path, 3 blocks", str(3 * len(rsm.get("path", [])) or 21), "1, 2, 3", "Move toward the optimum"),
        ("5 Central composite design", "Face-centered CCD in 4 factors, 3 blocks", str(rsm.get("n_runs", 75)), "1, 2, 3", "Second-order model, optimum"),
        ("6 Confirmation", "4 configurations, 20 fresh partitions", "80", "3001 to 3020", "Unbiased check of the optimum"),
        ("7 Holdout check", "4 configurations fitted on all development runs, then 20 times on 90% subsamples", "84",
         "none; subsample seeds 4001 to 4020", "Newest 20% of production runs"),
    ]
    return pd.DataFrame(rows, columns=["Experiment", "Design", "Runs", "Partition seeds", "Purpose"])


def t_sensor_fits():
    t = table("t03_sensor_probability_fits")
    t = t.rename(columns={"AD P-value": "P (AD)"})
    t["Best fit"] = t["Best fit"].map({True: "yes", False: ""})
    t["Distribution"] = t["Distribution"].str.capitalize()
    return _fmt(t[["Sensor", "Distribution", "Best fit", "n", "Parameters", "PPCC", "AD", "P (AD)"]],
                {"PPCC": lambda v: f"{v:.4f}", "AD": lambda v: f"{v:.2f}", "P (AD)": pval})


def t_response_fits():
    t = table("t04_response_distribution_fits").rename(columns={"AD P-value": "P (AD)"})
    t["Distribution"] = t["Distribution"].str.capitalize()
    return _fmt(t, {"PPCC": lambda v: f"{v:.4f}", "AD": lambda v: f"{v:.2f}", "P (AD)": pval})


def t_ofat_summary():
    t = table("t19_ofat_summary")
    t["Level"] = t["Level"].map(lambda v: f"{v:g}")
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in ("Mean", "SD", "CI low", "CI high")})


def _anova_fmt(t):
    t = t.copy()
    t["DF"] = t["DF"].map(lambda v: f"{int(v)}")
    return _fmt(t, {"SS": lambda v: f"{v:.6f}", "MS": lambda v: f"{v:.6f}", "F": lambda v: f"{v:.2f}", "P": pval})


def t_ofat_anova():
    a = table("t20_ofat_anova_oneway")
    a.insert(0, "Analysis", ["One-way"] + [""] * (len(a) - 1))
    b = table("t21_ofat_anova_rcbd")
    b.insert(0, "Analysis", ["Randomized complete block"] + [""] * (len(b) - 1))
    return _anova_fmt(pd.concat([a, b], ignore_index=True))


def t_lsd():
    t = table("t22_ofat_fisher_lsd")
    t["significant"] = t["significant"].map({True: "yes", False: "no"})
    t = t.rename(columns={"pair": "Pair (sensors kept)", "difference": "Difference in mean AUC", "significant": "Exceeds LSD"})
    return _fmt(t, {"Difference in mean AUC": lambda v: f"{v:.4f}"})


def t_tests_summary():
    o, d, v = S["ofat"]["two_sample"], S["data"], S.get("validation", {}).get("paired", {})
    rows = [
        ("Fail rate, development versus holdout period", "Two-proportion z test", f"z0 = {d['prop_test_z0']:.2f}", "-",
         pval(d["prop_test_p"]), "Reject H0"),
        (f"Variances, {o['high_level']:g} versus {o['low_level']:g} sensors", "F test", f"f0 = {o['F0']:.3f}", "9, 9",
         pval(o["F_P"]), "Do not reject H0"),
        (f"Means, {o['high_level']:g} versus {o['low_level']:g} sensors", "Pooled two-sample t test", f"t0 = {o['t_pooled']:.2f}",
         str(o["df_pooled"]), pval(o["P_pooled"]), "Reject H0"),
        (f"Mean difference, {o['high_level']:g} versus {o['low_level']:g} sensors", "Paired t test", f"t0 = {o['t_paired']:.2f}",
         str(o["df_paired"]), pval(o["P_paired"]), "Reject H0"),
    ]
    crd = pd.DataFrame(S["ofat"]["crd"]); rcbd = pd.DataFrame(S["ofat"]["rcbd"])
    r1, r2 = crd.iloc[0], rcbd.iloc[0]
    rows += [("Six levels of sensors kept", "One-way ANOVA", f"f0 = {r1['F']:.2f}", f"{int(r1['DF'])}, {int(crd.iloc[1]['DF'])}", pval(r1["P"]), "Reject H0"),
             ("Six levels of sensors kept", "Randomized complete block ANOVA", f"f0 = {r2['F']:.2f}", f"{int(r2['DF'])}, {int(rcbd.iloc[2]['DF'])}", pval(r2["P"]), "Reject H0")]
    if v:
        rows.append(("Mean difference, RSM optimum versus default", "Paired t test (one-sided)", f"t0 = {v['t0']:.2f}", str(v["df"]),
                     pval(v["P"]), "Reject H0" if v["P"] < 0.05 else "Do not reject H0"))
        rows.append(("Variances, RSM optimum versus default", "F test", f"f0 = {v['F0']:.3f}", f"{v['n'] - 1}, {v['n'] - 1}",
                     pval(v["F_P"]), "Reject H0" if v["F_P"] < 0.05 else "Do not reject H0"))
        rows.append(("Mean difference, RSM optimum versus default", "Two-sample t test (one-sided, unpaired)",
                     f"t0 = {v['two_sample_t0']:.2f}", str(2 * v["n"] - 2), pval(v["two_sample_P"]),
                     "Reject H0" if v["two_sample_P"] < 0.05 else "Do not reject H0"))
        rf = S["validation"]["refit_test"]
        rows.append(("Holdout AUC, RSM optimum versus default over 20 refits", "Paired t test", f"t0 = {rf['t0']:.2f}",
                     str(rf["df"]), pval(rf["P"]), "Reject H0" if rf["P"] < 0.05 else "Do not reject H0"))
    return pd.DataFrame(rows, columns=["Question", "Test", "Statistic", "DF", "P-value", "Decision (α = 0.05)"])


def t_ofat_regression():
    rows = []
    for name in ("linear", "quadratic"):
        m = S["ofat"][name]
        for c in m["coefficients"]:
            rows.append({"Model": name.capitalize(), "Term": c["Term"], "Coef": f"{c['Coef']:.5f}", "SE Coef": f"{c['SE Coef']:.5f}",
                         "T": f"{c['T']:.2f}", "P": pval(c["P"])})
        rows.append({"Model": "", "Term": f"S = {m['S']:.4f}, R-sq = {100 * m['R2']:.1f}%, R-sq(adj) = {100 * m['R2_adj']:.1f}%, "
                     f"lack of fit F = {m['lof']['F']:.2f} (P = {pval(m['lof']['P'])})", "Coef": "", "SE Coef": "", "T": "", "P": ""})
    return pd.DataFrame(rows)


def t_ofat_intervals():
    t = table("t25_ofat_regression_intervals")
    t["Level"] = t["Level"].map(lambda v: f"{v:g}")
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
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Point"})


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
    t["significant"] = t["significant"].map({True: "*", False: ""})
    t = t[["term", "effect", "coefficient", "T", "P", "% contribution", "significant"]].rename(
        columns={"term": "Term", "effect": "Effect", "coefficient": "Coefficient", "% contribution": "Contribution (%)", "significant": "P < 0.05"})
    return _fmt(t, {"Effect": lambda v: f"{v:.4f}", "Coefficient": lambda v: f"{v:.4f}", "T": lambda v: f"{v:.2f}", "P": pval,
                    "Contribution (%)": lambda v: f"{v:.2f}"})


def t_anova_grouped():
    return _anova_fmt(table("t10_anova_full_grouped"))


def t_anova_reduced():
    return _anova_fmt(table("t11_anova_reduced"))


def t_time():
    t = table("t18_effects_training_time").sort_values("P").head(6)
    t = t[["term", "effect", "time factor", "P"]].rename(columns={"term": "Term", "effect": "Effect on log10(seconds)",
                                                                   "time factor": "Multiplies fit time by"})
    return _fmt(t, {"Effect on log10(seconds)": lambda v: f"{v:.3f}", "Multiplies fit time by": lambda v: f"{v:.2f}", "P": pval})


def t_fractions():
    t = table("t17_fraction_comparison")
    t = t.rename(columns={"term": "Term", "Full 2^5 effect": "Full effect", "Full P": "P (full)", "Half effect": "Half effect",
                          "Half P": "P (half)", "Half alias": "Aliased in half with", "Quarter effect": "Quarter effect",
                          "Quarter P": "P (quarter)", "Quarter alias": "Aliased in quarter with"})
    return _fmt(t, {"Full effect": lambda v: f"{v:.4f}", "Half effect": lambda v: f"{v:.4f}", "Quarter effect": lambda v: f"{v:.4f}",
                    "P (full)": pval, "P (half)": pval, "P (quarter)": pval})


def t_rsm_path():
    t = table("t26_rsm_path")
    t = t.rename(columns={"step": "Step", "learning_rate": "Learning rate", "n_trees": "Trees", "max_leaves": "Leaves",
                          "top_k": "Sensors kept", "fail_weight": "Fail weight"})
    t["Learning rate"] = t["Learning rate"].map(lambda v: f"{v:.4f}")
    for c in ("Trees", "Leaves", "Fail weight"):
        t[c] = t[c].map(lambda v: f"{v:g}")
    t["Sensors kept"] = t["Sensors kept"].map(lambda v: v if isinstance(v, str) else f"{float(v):g}")
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in ("Block 1", "Block 2", "Block 3", "Mean", "SD")})


def t_ccd_levels():
    t = table("t27_ccd_levels")
    for c in ("-1", "0", "+1"):
        t[c] = [f"{v:.3g}" if v < 1 else f"{v:g}" for v in t[c]]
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
        t[c] = t[c].map(lambda v: f"{v:g}")
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in ("Block 1", "Block 2", "Block 3", "Mean")})


def t_rsm_anova():
    return _anova_fmt(table("t29_rsm_anova"))


def t_rsm_coefs():
    t = table("t29b_rsm_coefficients")
    return _fmt(t[["Term", "Coef", "SE Coef", "T", "P"]], {"Coef": lambda v: f"{v:.5f}", "SE Coef": lambda v: f"{v:.5f}",
                                                         "T": lambda v: f"{v:.2f}", "P": pval})


def t_rsm_optimum():
    t = table("t29c_rsm_optimum")
    e = table("t29d_rsm_eigen")
    t["Eigenvalue"] = [f"{v:.5f}" for v in e["Eigenvalue"]]
    t["Optimum (natural)"] = [f"{v:.4g}" for v in t["Optimum (natural)"]]
    return _fmt(t, {"Stationary point (coded)": lambda v: f"{v:.3f}", "Optimum (coded)": lambda v: f"{v:.3f}"})


def t_val_configs():
    t = table("t30_validation_configs")
    t["Learning rate"] = t["Learning rate"].map(lambda v: f"{v:.4f}")
    for c in ("Trees", "Max leaves", "Fail weight"):
        t[c] = t[c].map(lambda v: f"{float(v):g}")
    t["Top k"] = t["Top k"].map(lambda v: v if str(v) == "all" else f"{float(v):g}")
    return t


def t_confirmation():
    t = table("t31_confirmation_summary")
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Configuration"})


def t_refits():
    t = table("t34_holdout_refit_summary")
    return _fmt(t, {c: lambda v: f"{v:.4f}" for c in t.columns if c != "Configuration"})


def t_holdout():
    t = table("t32_holdout_results")
    return _fmt(t, {c: lambda v: f"{v:.3f}" for c in ("Holdout AUC", "Bootstrap 2.5%", "Bootstrap 97.5%", "CV AUC (20 partitions)")})


# ------------------------------------------------------------------ registry
def register(R):
    L = S["ofat"]["letter"]
    T, F = "Table", "Figure"
    items = [
        ("A", "t:data", T, "SECOM data set overview", t_data_overview, dict(widths=[10, 4])),
        ("A", "t:split", T, "Time-ordered split into development and holdout runs", t_split, {}),
        ("A", "f:data", F, "(a) Monthly fail rate with the start of the holdout period; (b) distribution of the share of missing values per sensor (log scale)", "f01_data_overview", {}),
        ("A", "t:factors", T, "Factors and levels; coded values on a log10 scale, center = geometric mean of the levels", t_factors, {}),
        ("A", "t:plan", T, "Sequence of experiments. One run = one setting evaluated on one partition (5-fold cross-validation)", t_plan,
         dict(widths=[3.0, 4.8, 1.1, 2.2, 4.9], font=7.5)),
        ("B", "f:sensors", F, "Normal, lognormal and Weibull probability plots of three sensors (n = 1,566 each). Colored panels: best-fitting distribution. PPCC: probability plot correlation coefficient; AD: Anderson-Darling statistic", "f02_sensor_probability_plots", dict(width=15.5)),
        ("B", "t:sensorfits", T, "Fit statistics of the probability plots in the figure above", t_sensor_fits, dict(font=7.5)),
        ("B", "f:noise", F, "Noise study of the response at the design center: probability plots of 500 single-fold AUC values and of 100 run responses, histogram, and the detectable effect of the 2^{5} design versus the number of blocks", "f03_response_noise", {}),
        ("B", "t:noisefits", T, "Distribution fits of the response in the noise study", t_response_fits, {}),
        ("C", "f:ofat", F, f"Cross-validated AUC versus the number of sensors kept ({L}), other factors at the design center, 10 partitions per level: (a) mean with 95% confidence interval, (b) box plots", "f09_one_factor_study", {}),
        ("C", "t:ofatsum", T, "Summary statistics per level of sensors kept (10 partitions each)", t_ofat_summary, {}),
        ("C", "t:ofatanova", T, "Single-factor ANOVA (completely randomized view) and randomized complete block ANOVA (partitions as blocks)", t_ofat_anova, dict(font=7.5)),
        ("C", "t:lsd", T, "Fisher least significant difference comparisons of the six levels (α = 0.05)", t_lsd, {}),
        ("C", "t:tests", T, "Summary of hypothesis tests on two and multiple samples (seven-step procedures in Section 4)", t_tests_summary, dict(font=7.2, widths=[4.6, 3.4, 2.0, 1.1, 1.6, 2.9])),
        ("D", "f:ofatreg", F, "Quadratic regression of the AUC on the coded level of sensors kept, with 95% confidence and prediction intervals", "f10_one_factor_regression", dict(width=11.5)),
        ("D", "t:ofatreg", T, "Simple linear and quadratic regression of the AUC on the coded level x of sensors kept", t_ofat_regression, dict(font=7.5, widths=[1.8, 9.2, 1.6, 1.6, 1.1, 1.3])),
        ("D", "t:ofatint", T, "Fitted values with 95% confidence intervals (CI) on the mean and prediction intervals (PI) for a new partition", t_ofat_intervals, {}),
        ("D", "t:regcoef", T, "Multiple regression of the AUC on the coded factors (reduced factorial model, 96 factorial runs)", t_reg_coefs, {}),
        ("D", "t:reganova", T, "ANOVA for the significance of the multiple regression", t_reg_anova, {}),
        ("D", "t:regpred", T, "Predictions of the multiple regression with 95% CI and PI", t_reg_predictions, dict(font=7.5)),
        ("E", "t:design", T, "2^{5} design in standard order with the center point: coded levels, AUC per block, mean and standard deviation", t_design_responses, dict(font=7, widths=[1.2, 1.8, 0.7, 0.7, 0.7, 0.7, 0.7, 1.6, 1.6, 1.6, 1.6, 1.4])),
        ("E", "t:effects", T, "Effect estimates of the full 2^{5} design with t tests (SE of an effect from the error of the full model)", t_effects, dict(font=7.5)),
        ("E", "t:anova", T, "ANOVA of the full 2^{5} design with blocks and curvature, effects grouped by order", t_anova_grouped, {}),
        ("E", "t:anovared", T, "ANOVA of the reduced model with lack of fit and pure error", t_anova_reduced, {}),
        ("E", "f:effects", F, "(a) Normal probability plot of the 31 effects, significant effects labeled; (b) Pareto chart of |t|", "f04_effect_plots", {}),
        ("E", "f:main", F, "Main effects plot with 95% confidence intervals; diamond: mean of the center point", "f05_main_effects", {}),
        ("E", "f:inter", F, "Interaction plots of the significant two-factor interactions", "f06_interactions", {}),
        ("E", "f:resid", F, "Residual analysis of the reduced model with blocks", "f07_residuals_factorial", {}),
        ("E", "t:time", T, "Secondary response: largest effects on the training time (log10 scale)", t_time, {}),
        ("F", "t:fractions", T, "Main effects and two-factor interactions from the full design, the half fraction (I = ABCDE) and the quarter fraction (I = ABD = ACE = BCDE)", t_fractions, dict(font=6.8, widths=[1.0, 1.4, 1.3, 1.4, 1.3, 2.0, 1.5, 1.4, 3.2])),
        ("F", "f:fractions", F, "Effect estimates from the full design and the two fractions", "f08_fraction_comparison", {}),
        ("G", "t:path", T, "Path of steepest ascent from the design center (fail weight fixed at 1)", t_rsm_path, dict(font=7.2)),
        ("G", "t:ccdlevels", T, "Levels of the face-centered central composite design", t_ccd_levels, {}),
        ("G", "t:ccdruns", T, "Central composite design: coded points, settings and AUC per block", t_ccd_runs, dict(font=6.6, widths=[1.1, 1.35, 0.6, 0.6, 0.6, 0.6, 1.45, 1.0, 1.2, 1.2, 1.35, 1.35, 1.35, 1.35])),
        ("G", "t:rsmanova", T, "ANOVA of the second-order model with blocks, lack of fit and pure error", t_rsm_anova, {}),
        ("G", "t:rsmcoef", T, "Coefficients of the second-order model in coded units", t_rsm_coefs, {}),
        ("G", "t:optimum", T, "Canonical analysis: stationary point, eigenvalues and the optimum inside the region", t_rsm_optimum, dict(font=7.5)),
        ("G", "f:path", F, "(a) Steepest ascent, mean and per block; (b) normal probability plot of the second-order model residuals", "f11_rsm_path_residuals", {}),
        ("G", "f:contours", F, "Contour plots of the fitted second-order surface; two factors vary, the other two are held at the optimum (star)", "f12_rsm_contours", {}),
        ("H", "t:valcfg", T, "Configurations compared in the validation", t_val_configs, {}),
        ("H", "t:confirm", T, "Confirmation on 20 fresh partitions (seeds 3001 to 3020)", t_confirmation, dict(font=7.5)),
        ("H", "f:confirm", F, "(a) Confirmation runs per configuration with mean and 95% CI; shaded: 95% prediction interval of the RSM model at the optimum. (b) Optimum versus default, paired by partition", "f15_confirmation", {}),
        ("H", "t:holdout", T, "Time-ordered holdout check (313 newest runs, 12 fails), one fit per configuration; bootstrap 95% interval of the AUC", t_holdout, dict(font=7.2)),
        ("H", "t:refits", T, "Holdout AUC over 20 refits on random 90% subsamples of the development runs (seeds 4001 to 4020)", t_refits, {}),
        ("H", "f:roc", F, "(a) ROC curves of the default configuration and the RSM optimum on the holdout runs, single fit; (b) holdout AUC of 20 refits per configuration, with the cross-validated AUC of the confirmation for comparison", "f16_holdout_roc", {}),
    ]
    for sec, key, kind, cap, render, opts in items:
        R.add(key, kind, cap, (render, opts), sec)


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
            rep.figure(fig(render), it["caption"], width_cm=opts.get("width", 16.0))
        else:
            df = render()
            rep.table(df, it["caption"], col_widths_cm=opts.get("widths"), font_size=opts.get("font", 8))
