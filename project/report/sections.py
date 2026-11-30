"""The body of the report: sections 1 to 5 and the references.

The guidelines ask for no theory and no formulas, only the method and its conditions
(the seven-step procedure for tests), with every figure and table in the appendix.
All numbers come from results/summary.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from report_helpers import P, S, num, pct, pval, sig

D, N, SC, OF = S["data"], S["noise"], S["screening"], S["ofat"]
RSM, VAL = S.get("rsm", {}), S.get("validation", {})
ALPHA = 0.05


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def eff(term):
    for e in SC["effects"]:
        if e["term"] == term:
            return e
    raise KeyError(term)


def a3(x):
    return f"{x:.3f}"


def _g(v) -> str:
    """Integer-looking numbers without a trailing '.0' ('all' stays as it is)."""
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def day(iso: str) -> str:
    """'2008-10-02' -> 'October 2' (American style, as in the rest of the report)."""
    return pd.Timestamp(iso).strftime("%B ") + str(pd.Timestamp(iso).day)


def a4(x):
    return f"{x:.4f}"


def and_list(items, word="and") -> str:
    """['A', 'C', 'D'] -> 'A, C and D'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {word} " + items[-1]


def cfg(name) -> dict:
    """Settings of a validation configuration ('Default', 'Design center', 'Best factorial corner', 'RSM optimum')."""
    return {r["Configuration"]: r for r in VAL["configs"]}[name]


def cfg_text(name) -> str:
    """'learning rate 0.02, 100 trees, 8 leaves, 300 sensors, fail-class weight 1'."""
    c = cfg(name)
    k = c["Top k"]
    sensors = "all sensors" if str(k) == "all" else f"{float(k):g} sensors"
    return (f"learning rate {float(c['Learning rate']):g}, {float(c['Trees']):g} trees, {float(c['Max leaves']):g} leaves, "
            f"{sensors}, fail-class weight {float(c['Fail weight']):.3g}")


def leaves(lr_level: str) -> dict:
    """Mean leaves per tree reached at each leaf limit, with many sensors and no class weight, at the low or high learning rate."""
    rows = [r for r in SC["leaves_reached"] if r["Fail weight"] == 1.0 and r["Sensors kept"] == max(x["Sensors kept"] for x in SC["leaves_reached"])]
    lr = min(r["Learning rate"] for r in rows) if lr_level == "low" else max(r["Learning rate"] for r in rows)
    return {int(r["Leaf limit"]): r for r in rows if r["Learning rate"] == lr}


def seven(rep, title, steps):
    """Seven-step procedure as a compact numbered list under a bold lead-in.

    The title and steps 1 to 6 are kept with the next paragraph, so a procedure never starts at the foot of a page
    and is never split before its conclusion.
    """
    from docx.shared import Cm
    rep.para(f"**{title}**", space_after=2, keep_with_next=True)
    labels = ["Parameter of interest", "Null hypothesis", "Alternative hypothesis", "Test statistic",
              "Reject H_{0} if", "Computation", "Conclusion"]
    for i, (lab, txt) in enumerate(zip(labels, steps), 1):
        p = rep.para(f"{i}. *{lab}:* {txt}", space_after=1, size=9.5, keep_with_next=i < 7, keep_together=True)
        p.paragraph_format.left_indent = Cm(0.6)
    rep.para("", space_after=2)


# ================================================================== 1 Introduction
def introduction(rep, R):
    rep.h1("Introduction")
    rep.para(
        "Semiconductor manufacturing is monitored by hundreds of sensors, yet only a small share of production runs fails "
        "the in-house line test. Recognizing those runs from sensor data alone saves test capacity and reduces scrap. The "
        f"SECOM data set (McCann and Johnston, 2008) records {num(D['sensors'], 0)} anonymized sensor signals for "
        f"{num(D['runs'], 0)} production runs of one semiconductor process between July and October 2008; {D['fails']} "
        f"of them ({pct(D['fail_rate'])}) failed the test ({R.ref('t:data')}).")
    rep.para(
        "A gradient-boosted tree classifier can rank the runs by their risk of failing. How well it ranks them depends on "
        "hyperparameters, such as the learning rate or the number of trees, that are usually tuned by trial and error. "
        "Here the classifier is treated as an experimental system instead: five hyperparameters are the factors, and the "
        "response is the area under the receiver operating characteristic curve (ROC-AUC, or AUC for short), which "
        "measures how well the classifier ranks failed runs above passed runs.")
    rep.para(
        "The objective is to maximize the cross-validated AUC on the older 80% of the production runs, and to check "
        "whether the optimized setting also holds on the newest 20%, which were set aside before any experiment and used "
        "only in the final check. Along the way the report covers every required analysis: probability plots of a large "
        "data set, the response as a function of one factor with error bars and box plots, decision making for two and "
        "multiple samples, regression with confidence and prediction intervals, a full and fractional factorial design "
        "in five factors, and the response surface method (RSM).")


# ================================================================== 2 Experimental set-up
def setup(rep, R):
    rep.h1("Experimental set-up")
    rep.h2("Data and preprocessing")
    rep.para(
        f"In the comma-separated values (CSV) version of the data, the day and the month of every time stamp with a day "
        f"of 12 or less were swapped ({D['time_stamps_repaired']} of {num(D['runs'], 0)} stamps). Swapping them back puts "
        f"every run between {day(D['first_run'])} and {day(D['last_run'])}, 2008, in chronological file order "
        f"(non-decreasing; {D['repeated_timestamps']} stamps repeat), which confirms the repair. The oldest "
        f"{num(D['dev_runs'], 0)} production runs ({day(D['dev_from'])} to {day(D['dev_to'])}, {D['dev_fails']} fails) "
        "form the development set on which every designed experiment was carried out; the newest "
        f"{D['holdout_runs']} ({day(D['holdout_from'])} to {day(D['holdout_to'])}, {D['holdout_fails']} fails) were held "
        f"out ({R.ref('t:split')}). Of the {D['sensors']} sensors, {D['sensors_constant']} are constant and "
        f"{D['sensors_missing_over_50pct']} are missing in more than half of the runs, which leaves {D['sensors_usable']} "
        f"usable sensors ({RSM.get('n_usable_dev', '')} in the development set; {R.ref('f:data')}).")
    rep.para(
        "Every model fit applies the same preprocessing, learned on its training runs only: sensors missing in more than "
        "half of the runs are dropped, the remaining gaps are filled with the sensor median, constant sensors are "
        "removed, and the k sensors with the largest one-way analysis of variance (ANOVA) F statistic between passes and "
        "fails are kept. The classifier is the histogram-based gradient boosting classifier of scikit-learn (Pedregosa "
        "et al., 2011).")
    rep.h2("Response variable")
    rep.para(
        "The response is the ROC-AUC: the probability that a randomly chosen failed run receives a higher risk score than "
        "a randomly chosen passed run (0.5 means guessing, 1 a perfect ranking). A ranking measure suits the problem "
        "because an engineer inspects the riskiest runs first, and it needs no decision threshold. A row of the data is "
        "called a production run; a run of the experiment evaluates one setting on one partition of the development set. "
        f"A partition is a random stratified split into five folds of about {D['dev_runs'] / 5:.0f} production runs "
        f"(about {D['dev_fails'] / 5:.0f} fails each); five models are fitted, each on four folds, and the response is the "
        "mean AUC on the five left-out folds. Partitions are identified by their random seed and are the repetitions of "
        "the experiment. Every setting can be evaluated on exactly the same partitions, so they were used as blocks. The "
        "training time of a run was recorded as a secondary response.")
    rep.h2("Factors, levels and fixed variables")
    cs = N["center_settings"]
    lo_lr, hi_lr = leaves("low"), leaves("high")
    top_c = max(lo_lr)
    rep.para(
        f"Five factors were studied at the levels of the proposal ({R.ref('t:factors')}): A, the learning rate, the weight "
        "with which each new tree corrects the model (0.02 and 0.2); B, the number of trees (100 and 600); C, the maximum "
        "number of leaves per tree (8 and 64); D, the number of sensors kept (30 and 300); and E, the fail-class weight "
        "of a failed run in the training loss (1 and 14, close to the pass-to-fail ratio). The factors act "
        "multiplicatively, so they were coded -1 and +1 on a log10 scale; the center point is the geometric mean of the "
        f"levels (learning rate {cs['learning_rate']:.3f}, {cs['n_trees']:g} trees, {cs['max_leaves']:g} leaves, "
        f"{cs['top_k']:g} sensors, fail-class weight {cs['fail_weight']:.2f}), with integer factors rounded. Held fixed "
        "were the minimum of 20 production runs per leaf, 255 histogram bins, no early stopping and the random seed of "
        f"the classifier. The minimum leaf size caps the trees: with about {num(SC['train_fold_runs'], 0)} production "
        f"runs per training fold they grew at most {max(r['Most leaves'] for r in SC['leaves_reached'])} leaves under the "
        f"{top_c}-leaf limit ({lo_lr[top_c]['Mean leaves per tree']:.0f} on average at the low learning rate), so the "
        f"high level of C means about {round(lo_lr[top_c]['Mean leaves per tree'], -1):.0f} leaves. At the high learning "
        f"rate the trees stayed small whatever the limit ({min(r['Mean leaves per tree'] for r in hi_lr.values()):.0f} "
        f"to {max(r['Mean leaves per tree'] for r in hi_lr.values()):.0f} leaves on average; {R.ref('t:leaves')}).")
    rep.h2("Experimental plan")
    total_fits = (5 * (100 + SC["n_runs"] + 60 + 3 * len(RSM.get("path", [])) + RSM.get("n_runs", 0) + 80) + 4
                  + 4 * VAL.get("refit_test", {}).get("n", 0))
    rep.para(
        "The study was a sequence of seven experiments, each designed from the results of the previous one "
        f"({R.ref('t:plan')}): a noise study at the center setting; the 2^{{5}} full factorial with a center point in "
        "three blocks, as proposed; a one-factor study of the most influential factor; the path of steepest ascent; a "
        "central composite design (CCD) around the best point of the path; confirmation runs on 20 fresh partitions; and "
        f"the single check on the holdout set, {num(total_fits, 0)} model fits in all. For a given setting and partition "
        "the AUC is deterministic, so the random choice of the partitions takes over the role of randomization; the "
        "training time depends on the state of the computer, so the fits were executed in random order. The analysis "
        "used Python with scikit-learn, statsmodels and SciPy (Pedregosa et al., 2011; Seabold and Perktold, 2010; "
        "Virtanen et al., 2020) and the methods of the textbook (Montgomery et al., 2011); other sources are cited where "
        "they are used. Code, data and notebooks are available on request. AI assistance (Claude) was used for coding "
        "and for checking the analysis, as stated in the proposal.")


# ================================================================== 3 Results
def results(rep, R):
    rep.h1("Results")
    best, worst = SC["best_observed"], SC["worst_observed"]
    rep.para(
        f"**Data.** After the repair, {pct(D['dev_fail_rate'])} of the production runs in the development set and "
        f"{pct(D['holdout_fail_rate'])} in the holdout set failed. The fails are not spread evenly in time: over the "
        f"{D['weekly_chi2']['weeks']} development weeks with at least 20 production runs, the weekly fail rate ranged "
        f"from {pct(D['weekly_rate_min'])} (week of {day(D['weekly_rate_min_week'])}) to {pct(D['weekly_rate_max'])} "
        f"(week of {day(D['weekly_rate_max_week'])}; {R.ref('f:data')}).")
    rep.para(
        f"**Noise.** At the center setting the response averaged {a3(N['run_mean'])} over 100 partitions with a "
        f"standard deviation of {a3(N['run_sd'])}; single folds varied almost three times as much "
        f"({a3(N['fold_sd'])}; {R.ref('f:noise')}). With this noise, three blocks of the 2^{{5}} design detect effects "
        f"of {a3(N['mde_3_blocks'])} AUC with probability 0.90.")
    t8 = SC["top8"]
    top8 = ("The eight best treatments all keep 300 sensors" if t8["D_high"] == 8 else
            f"{WORDS[t8['D_high']].capitalize()} of the eight best treatments keep 300 sensors")
    rep.para(
        f"**Screening.** Over the 99 runs of the factorial the AUC ranged from {a3(SC['auc_min'])} to "
        f"{a3(SC['auc_max'])} ({R.ref('t:design')}). {top8}, and {WORDS[t8['A_low']]} of them use the low learning rate; "
        f"the best observed, {best['treatment']}, averaged {a3(best['Mean'])}. Corner {SC['best_corner_label']} differs "
        "from it only in the fail-class weight, which is not significant, and is called the best factorial corner below. "
        f"The worst treatments keep 30 sensors with the high learning rate (lowest: {worst['treatment']}, "
        f"{a3(worst['Mean'])}). The center point ({a3(SC['mean_center'])}) did not differ significantly from the "
        f"average of the corners ({a3(SC['mean_factorial'])}). Training took "
        f"{[r for r in SC['time_effects'] if r['term'] == 'D'][0]['time factor']:.1f} times longer with 300 than with 30 "
        f"sensors ({R.ref('t:time')}).")
    o = pd.DataFrame(OF["summary"])
    rep.para(
        f"**One-factor study.** With the other factors at the center, the AUC rose at every level of D, from "
        f"{a3(o['Mean'].iloc[0])} with {o['Level'].iloc[0]:g} sensors to {a3(o['Mean'].iloc[-1])} with "
        f"{o['Level'].iloc[-1]:g}, with smaller gains toward the top ({R.ref('f:ofat')}).")
    results_rsm(rep, R)


def results_rsm(rep, R):
    if not RSM or not VAL:
        return
    path = pd.DataFrame(RSM["path"])
    best_row = path.loc[path["step"] == RSM["best_step"]].iloc[0]
    opt = RSM["optimum_settings"]
    conf = {r["Configuration"]: r for r in VAL["confirmation"]}
    rep.para(
        f"**Optimization.** Along the path of steepest ascent the AUC rose from {a3(path['Mean'].iloc[0])} to "
        f"{a3(best_row['Mean'])} at step {int(best_row['step'])} ({_g(best_row['top_k'])} sensors). The central "
        f"composite design around that point gave the optimum inside the region: learning rate "
        f"{opt['learning_rate']:.3f}, {opt['n_trees']:g} trees, {opt['max_leaves']:g} leaves per tree, "
        f"{opt['top_k']:g} sensors and no fail-class weighting, with a predicted cross-validated AUC of "
        f"{a3(RSM['optimum_prediction']['fit'])} ({R.ref('f:contours')}).")
    rs = {r["Configuration"]: r["Mean holdout AUC"] for r in VAL["refit_summary"]}
    rep.para(
        f"**Validation.** On 20 fresh partitions the optimum reached {a3(conf['RSM optimum']['Mean AUC'])}, against "
        f"{a3(conf['Default']['Mean AUC'])} for the default settings of the classifier and "
        f"{a3(conf['Best factorial corner']['Mean AUC'])} for the best factorial corner ({R.ref('t:confirm')}). On the "
        f"newest production runs every configuration scored lower: over 20 refits the mean holdout AUC was "
        f"{a3(rs['RSM optimum'])} for the optimum and {a3(rs['Default'])} for the default ({R.ref('t:refits')}).")


# ================================================================== 4 Statistical analysis
def analysis_section(rep, R):
    rep.h1("Statistical analysis and discussion")
    rep.para(
        "The subsections follow the list of analyses in the guidelines. The screening (Section 4.5) was run before the "
        "one-factor study (Sections 4.2 to 4.4), which repeats its strongest factor on more partitions.")
    probability_plots(rep, R)
    one_factor(rep, R)
    two_multi(rep, R)
    regression(rep, R)
    factorial(rep, R)
    rsm_section(rep, R)
    validation_section(rep, R)


def probability_plots(rep, R):
    rep.h2("Probability plots of a large data set")
    c = D["best_fit_counts"]
    fits = {(r["Sensor"], r["Distribution"]): r for r in D["pick_fits"]}
    p = D["picks"]
    fn, fl, fw = (fits[(p["normal"], "normal")], fits[(p["lognormal"], "lognormal")], fits[(p["weibull"], "weibull")])
    rep.para(
        f"The sensor readings are the large data set: {D['eligible_sensors']} sensors have at least 99% of their "
        "readings present, only positive values and at least 300 distinct values. For each of them a normal and a "
        "lognormal distribution (from the sample mean and standard deviation, of the logarithms for the lognormal) and a "
        "two-parameter Weibull distribution (maximum likelihood) were fitted and judged by the straightness of the "
        "probability plot (median-rank plotting positions; Montgomery et al., 2011, Chapter 3), measured by the "
        "probability plot correlation coefficient (PPCC; Filliben, 1975), and by the Anderson-Darling statistic A^{2} "
        f"(P-values after D'Agostino and Stephens, 1986). By A^{{2}}, the lognormal fits best for {c['lognormal']} "
        f"sensors, the normal for {c['normal']} and the Weibull for {c['weibull']}; the PPCC agrees for "
        f"{100 * D['ad_ppcc_agreement']:.0f}% of them ({R.ref('t:bestcounts')}). Three illustrative sensors, the clearest "
        f"example of each distribution, are shown in {R.ref('f:sensors')} and {R.ref('t:sensorfits')}: sensor "
        f"{p['normal']} is symmetric and consistent with a normal distribution (A^{{2}} = {fn['AD']:.2f}, "
        f"{P(fn['AD P-value'])}); sensor {p['lognormal']} is right-skewed and straight only on the log scale "
        f"(A^{{2}} = {fl['AD']:.2f} for the lognormal against {fits[(p['lognormal'], 'normal')]['AD']:.1f} for the "
        f"normal); sensor {p['weibull']} is slightly left-skewed and fits the Weibull best (A^{{2}} = {fw['AD']:.2f}, "
        f"against {fits[(p['weibull'], 'normal')]['AD']:.2f} for the normal and "
        f"{fits[(p['weibull'], 'lognormal')]['AD']:.1f} for the lognormal).")
    nf = {r["Distribution"]: r for r in N["fits"] if r["Data"] == "fold AUC"}
    rf = [r for r in N["fits"] if r["Data"] == "run AUC"][0]
    rep.para(
        f"With about {num(fn['n'], 0)} values per sensor the Anderson-Darling test detects even small departures: only "
        f"{len(D['ad_pass_sensors'])} of the {D['ad_pass_of']} sensors whose best fit is normal or lognormal pass it at "
        f"α = 0.05, and for the median sensor even the best fit has A^{{2}} = {D['best_fit_AD_median']:.1f}. The plots "
        "were therefore read comparatively. Most sensors are strongly skewed, which favors a tree-based classifier that "
        "is insensitive to monotone transformations, and the normality needed by the later tests has to be checked on "
        f"the response itself. The 500 single-fold AUC values of the noise study are nearly symmetric (skewness "
        f"{N['fold_skew']:.2f}) and fit the normal best (A^{{2}} = {nf['normal']['AD']:.2f}, "
        f"{P(nf['normal']['AD P-value'])}), ahead of the lognormal ({nf['lognormal']['AD']:.2f}) and the Weibull "
        f"({nf['weibull']['AD']:.2f}). For the run response, the mean of five folds, normality is not rejected either "
        f"(A^{{2}} = {rf['AD']:.2f}, {P(rf['AD P-value'])}), so normal-theory methods apply ({R.ref('f:noise')}, "
        f"{R.ref('t:noisefits')}). Averaging the five folds reduced the standard deviation by a factor of "
        f"{N['sd_reduction']:.2f}, more than the {np.sqrt(5):.2f} expected for independent folds, because the folds of a "
        "partition are complementary.")


def one_factor(rep, R):
    rep.h2("Response as a function of one factor")
    o = pd.DataFrame(OF["summary"])
    bo = {float(k): v for k, v in OF["box_outliers"].items()}
    out_txt = and_list([f"{WORDS[v]} at {k:g}" for k, v in sorted(bo.items()) if v])
    rep.para(
        "The number of sensors kept (D), the factor with the largest effect in the screening, was set to six levels "
        "equally spaced on the log scale between 30 and 300, with the other factors at the center. Every level was "
        f"evaluated on the same ten partitions ({R.ref('f:ofat')}, {R.ref('t:ofatsum')}). The error bars (95% confidence "
        "intervals on the mean) and the box plots show the same picture: the AUC rises at every step, with smaller "
        f"gains toward the top. The spread between partitions is similar at all levels (standard deviations "
        f"{o['SD'].min():.3f} to {o['SD'].max():.3f}); the box plots flag single partitions as outliers ({out_txt} "
        "sensors) without a systematic pattern. The thin lines, one per partition, cross often: a partition that is "
        "hard at one level is not necessarily hard at another.")


def two_multi(rep, R):
    rep.h2("Decision making for two and multiple samples")
    t = OF["two_sample"]
    rc = OF["rcbd_checks"]
    crd, rcbd = pd.DataFrame(OF["crd"]), pd.DataFrame(OF["rcbd"])
    hl, ll = f"{t['high_level']:g}", f"{t['low_level']:g}"
    t_c9 = stats.t.ppf(1 - ALPHA / 2, t["df_paired"])
    rep.para(
        "All tests use α = 0.05; the main ones follow the seven-step procedure of the textbook (Montgomery et al., 2011, "
        f"Chapters 4 and 5). The first two compare the extreme levels of the one-factor study, {hl} and {ll} sensors, "
        "ten partitions each.")
    seven(rep, "F test on the ratio of two variances", [
        f"the variances σ_{{1}}^{{2}} and σ_{{2}}^{{2}} of the AUC with {hl} and {ll} sensors.",
        "σ_{1}^{2} = σ_{2}^{2}.", "σ_{1}^{2} is not equal to σ_{2}^{2}.",
        "f_{0} = s_{1}^{2}/s_{2}^{2}, F distribution with 9 and 9 degrees of freedom; requires normal populations "
        f"(Anderson-Darling: {P(t['high_AD_p'])} and {P(t['low_AD_p'])}) and independent samples. The samples share the "
        "partitions, so the Pitman-Morgan test for paired samples (Pitman, 1939; Morgan, 1939) is the valid check.",
        f"P < 0.05, equivalently f_{{0}} < {t['F_crit'][0]:.3f} or f_{{0}} > {t['F_crit'][1]:.3f}.",
        f"s_{{1}} = {a4(t['sd_high'])}, s_{{2}} = {a4(t['sd_low'])}, f_{{0}} = {t['F0']:.3f}, {P(t['F_P'])}.",
        f"H_{{0}} is not rejected, and the Pitman-Morgan test agrees (t_{{0}} = {t['pitman_t']:.2f}, {t['pitman_df']} "
        f"degrees of freedom, {P(t['pitman_P'])})."])
    seven(rep, "Paired t test on the difference in means", [
        f"the mean difference μ_{{D}} in AUC between {hl} and {ll} sensors on the same partition.",
        "μ_{D} = 0.", "μ_{D} is not equal to 0.",
        f"t_{{0}} = mean difference divided by its standard error, t distribution with {t['df_paired']} degrees of "
        f"freedom; requires approximately normal differences (Anderson-Darling: {P(t['diff_AD_p'])}).",
        f"P < 0.05, equivalently |t_{{0}}| > t_{{0.025,{t['df_paired']}}} = {t_c9:.3f}.",
        f"mean difference {a4(t['mean_diff'])}, standard deviation {a4(t['sd_diff'])}, t_{{0}} = {t['t_paired']:.2f}, "
        f"{P(t['P_paired'])}; 95% confidence interval ({a4(t['ci_diff_paired'][0])}, {a4(t['ci_diff_paired'][1])}).",
        f"H_{{0}} is rejected: keeping {hl} sensors instead of {ll} raises the AUC by about {t['mean_diff']:.3f}, and "
        f"{'all ten' if OF['paired_diff_positive'] == 10 else WORDS.get(OF['paired_diff_positive'], OF['paired_diff_positive'])} "
        f"partitions gain ({OF['paired_diff_min']:.3f} to {OF['paired_diff_max']:.3f})."])
    rep.para(
        f"The pooled two-sample t test agrees (t_{{0}} = {t['t_pooled']:.2f}, {t['df_pooled']} degrees of freedom, "
        f"{P(t['P_pooled'])}). Pairing gains nothing here: the two AUC values of a partition are uncorrelated "
        f"(r = {t['corr']:.2f}), although neighboring levels rank the partitions alike (r = {rc['adjacent_r_min']:.2f} to "
        f"{rc['adjacent_r_max']:.2f}). The difficulty of a partition carries over to a similar number of sensors, not "
        f"from {ll} to {hl}, which is why blocking helps in the six-level ANOVA.")
    r1, r2 = crd.iloc[0], rcbd.iloc[0]
    blk = rcbd.iloc[1]
    mse1, mse2 = crd.iloc[1]["MS"], rcbd.iloc[2]["MS"]
    df1, df2 = int(r2["DF"]), int(rcbd.iloc[2]["DF"])
    seven(rep, "Randomized complete block ANOVA of the six levels", [
        "the mean AUC at the six levels of sensors kept.",
        "all six level means are equal.", "at least two level means differ.",
        f"f_{{0}} = treatment mean square divided by error mean square, F distribution with {df1} and {df2} degrees of "
        "freedom, with the ten partitions as blocks; requires normal errors with constant variance and no "
        f"treatment-by-block interaction. Checks: residual normality (Anderson-Darling: {P(rc['resid_AD_p'])}), equal "
        f"spread (Levene: {P(rc['levene_P'])}), Tukey's test for nonadditivity ({P(rc['tukey_P'])}; Montgomery, 2017).",
        f"P < 0.05, equivalently f_{{0}} > f_{{0.05,{df1},{df2}}} = {stats.f.ppf(1 - ALPHA, df1, df2):.2f}.",
        f"f_{{0}} = {r2['F']:.2f}, {P(r2['P'])}; for the blocks f_{{0}} = {blk['F']:.2f}, {P(blk['P'])} "
        f"({R.ref('t:ofatanova')}).",
        "H_{0} is rejected: the number of sensors kept changes the mean AUC."])
    ns_pairs = [" versus ".join(sorted((f"{float(x):g}" for x in q.split(" - ")), key=float)) for q in OF["lsd_not_significant"]]
    close = " versus ".join(sorted((f"{float(x):g}" for x in OF["lsd_closest_pair"].split(" - ")), key=float))
    rep.para(
        "With random partitions the residual is the level-by-partition interaction, the proper error for the levels. The "
        "unequal correlations between levels violate the sphericity behind the exact F test, but the Greenhouse-Geisser "
        f"correction (ε = {rc['gg_epsilon']:.2f}; Greenhouse and Geisser, 1959) still gives {P(rc['gg_P'])}. The "
        f"one-way ANOVA reaches the same decision (f_{{0}} = {r1['F']:.2f}, {P(r1['P'])}), but blocking reduced the "
        f"error mean square by {100 * (1 - mse2 / mse1):.0f}%, from {mse1:.6f} to {mse2:.6f}. Fisher's least "
        f"significant difference (LSD; {OF['lsd']:.5f}, {OF['lsd_df']} degrees of freedom) separates "
        f"{OF['lsd_pairs_significant']} of the {OF['lsd_pairs_total']} pairs ({R.ref('t:lsd')}); only "
        f"{and_list(ns_pairs)} sensors cannot be told apart, and {close} only just (difference "
        f"{OF['lsd_closest_diff']:.5f}).")
    rt, wc = D["runs_test"], D["weekly_chi2"]
    rep.para(
        f"**Fail rate in time.** A two-proportion z test finds no difference between the fail rates of the two periods "
        f"({pct(D['dev_fail_rate'])} against {pct(D['holdout_fail_rate'])}, z_{{0}} = {D['prop_test_z0']:.2f}, "
        f"{P(D['prop_test_p'])}), but its condition of independent production runs with one fail probability per period "
        "fails. In the development period the fails cluster in time: a runs test (Wald and Wolfowitz, 1940) counts "
        f"{rt['runs']} unbroken sequences of passes or of fails against {rt['expected']:.1f} expected (exact one-sided "
        f"{P(rt['P_exact_one_sided'])}), and the weekly fail rates differ (chi-square test of homogeneity over "
        f"{wc['weeks']} weeks: χ^{{2}} = {wc['chi2']:.1f}, {wc['df']} degrees of freedom, {P(wc['P'])}; "
        f"{WORDS[wc['expected_below_5']]} expected counts are below 5, and a Monte Carlo test with fixed margins agrees). "
        f"With the variance inflated by the observed dispersion (factor {D['dispersion_phi']:.1f}; McCullagh and Nelder, "
        f"1989), the z test gives {P(D['prop_test_p_adj'])}: no significant difference in the overall fail rate, but a "
        f"rate that is not stable from week to week. All tests of Sections 4.3 and 4.7 are summarized in "
        f"{R.ref('t:tests')}.")


def regression(rep, R):
    rep.h2("Regression with confidence and prediction intervals")
    lin = OF["linear"]
    cq = {c["Term"]: c for c in OF["quadratic"]["coefficients"]}
    bl, pt = OF["blocked"], OF["pred_top"]
    chosen = OF["chosen_model"]
    ints = {r["Level"]: r for r in OF["intervals"]}
    i300 = ints[300.0] if 300.0 in ints else list(ints.values())[-1]
    rep.para(
        "**Simple regression.** The AUC of the one-factor study was regressed on the coded level x of sensors kept "
        f"(-1 for 30, +1 for 300 sensors; Montgomery et al., 2011, Chapter 6). The straight line explains "
        f"{100 * lin['R2']:.0f}% of the variation (f_{{0}} = {lin['F']:.1f}, {P(lin['F_P'])}), its lack-of-fit test with "
        f"the ten runs per level as replicates does not reject ({P(lin['lof']['P'])}), and a quadratic term is "
        f"{'not ' if cq['x squared']['P'] >= ALPHA else ''}significant (t_{{0}} = {cq['x squared']['T']:.2f}, "
        f"{P(cq['x squared']['P'])}), so the {chosen} model was retained ({R.ref('t:ofatreg')}); its residuals show no "
        f"departure from normality ({P(OF['lin_resid_AD_p'] if chosen == 'linear' else OF['quad_resid_AD_p'])}). At 300 "
        f"sensors it predicts a mean AUC of {a3(i300['fit'])} with a 95% confidence interval (CI) of "
        f"({a3(i300['CI low'])}, {a3(i300['CI high'])}); the AUC on a single new partition is expected within the 95% "
        f"prediction interval (PI) ({a3(i300['PI low'])}, {a3(i300['PI high'])}; {R.ref('f:ofatreg')}, "
        f"{R.ref('t:ofatint')}), {(i300['PI high'] - i300['PI low']) / (i300['CI high'] - i300['CI low']):.1f} times as "
        "wide because it includes the partition-to-partition variation. The textbook fit treats the 60 runs as "
        "independent, although the partitions are shared by all levels. With the partitions as blocks the quadratic "
        f"term is significant ({P(bl['quad_x2_P'])}) while the line still shows no significant lack of fit "
        f"({P(bl['lof_lin_P'])}); the curvature lowers the prediction at {pt['level']:g} sensors by only "
        f"{pt['linear'] - pt['quadratic']:.4f} ({a3(pt['quadratic'])} against {a3(pt['linear'])}; observed "
        f"{a3(pt['observed'])}), so the line is kept for the intervals on a new partition. The blocked fit also shows a "
        f"significant gain from {bl['mid_level']:g} to {bl['high_level']:g} sensors ({bl['gain_mid_to_high']:.3f}, "
        f"t_{{0}} = {bl['gain_t']:.2f}, {bl['gain_df']} degrees of freedom, {P(bl['gain_P'])}): diminishing but not "
        "vanishing returns.")
    rg = SC["regression"]
    co = {c["Term"]: c for c in SC["coefficients"]}
    preds = {r["Point"].split(" ")[0]: r for r in SC["predictions"]}
    bc, ce = preds["best"], preds["center"]
    sig_t = [t for t in co if t != "Constant" and co[t]["P"] < ALPHA]
    ns_t = [t for t in co if t != "Constant" and co[t]["P"] >= ALPHA]
    rep.para(
        f"**Multiple regression.** The reduced model of the factorial (Section 4.5: {and_list(SC['selected_terms'])}) "
        "was written as a multiple regression on the 96 factorial runs with two block indicators "
        f"({R.refs('t:regcoef', 't:reganova')}). The factor terms are jointly significant (partial "
        f"f_{{0}} = {rg['F_terms']:.1f} with {rg['F_terms_df1']} and {rg['F_terms_df2']} degrees of freedom, "
        f"{P(rg['F_terms_P'])}); with the blocks, R^{{2}} = {100 * rg['R2']:.1f}%, adjusted {100 * rg['R2_adj']:.1f}% and "
        f"predicted {100 * rg['R2_pred']:.1f}%. The t tests reject H_{{0}}: β = 0 for {and_list(sig_t)}"
        + (f", but not for {and_list(ns_t)}, which stays in the model because AC contains it (hierarchy)" if ns_t else "")
        + f". At the best factorial corner ({SC['best_corner_label']}: {cfg_text('Best factorial corner')}; B and E are "
        f"not in the model, so their cheaper levels were taken) the model predicts {a3(bc['fit'])} with 95% CI "
        f"({a3(bc['CI low'])}, {a3(bc['CI high'])}) and PI ({a3(bc['PI low'])}, {a3(bc['PI high'])}); the observed "
        f"mean, {a3(bc['Observed mean (3 blocks)'])}, lies inside the CI ({R.ref('t:regpred')}). At the center the "
        f"model predicts {a3(ce['fit'])} (CI {a3(ce['CI low'])} to {a3(ce['CI high'])}) against an observed "
        f"{a3(ce['Observed mean (3 blocks)'])}, consistent with no detectable curvature. The residuals show no departure "
        f"from normality ({P(SC['resid_AD_p'])}) and a constant spread ({R.ref('f:resid')}).")


def factorial(rep, R):
    rep.h2("Full and fractional factorial design")
    gD, gA, gAC, gE = eff("D"), eff("A"), eff("AC"), eff("E")
    ad, ea, ln = SC["additivity"], SC["error_adjusted"], SC["lenth"]
    n_sig = len(SC["significant_terms"])
    assert set(SC["significant_terms"]) == {"A", "D", "AC"}, "the text below describes A, D and AC"
    rep.para(
        f"The 2^{{5}} design with a center point was run in three blocks, 99 runs in all ({R.ref('t:design')}). The 31 "
        "effects were estimated with contrasts and tested in an ANOVA with, in this order, the blocks, the 31 effects "
        f"and a single-degree-of-freedom curvature term ({R.refs('t:effects', 't:anova')}; Montgomery et al., 2011, "
        f"Chapter 7). The pooled error mean square, {SC['mse']:.6f} on {SC['df_error']} degrees of freedom, gives a "
        f"standard error of {SC['se_effect']:.4f} for every effect, and with it {WORDS[n_sig]} effects are significant "
        f"at α = 0.05 ({R.refs('f:effects', 'f:main')}).")
    sub = {r["term"]: r for r in SC["subset_D_high_E_low"]}
    hi_lr = leaves("high")
    rep.para(
        f"**D, sensors kept:** {gD['effect']:+.4f} (t_{{0}} = {gD['T']:.1f}, {P(gD['P'])}), "
        f"{gD['% contribution']:.0f}% of the total variation; keeping 300 instead of 30 sensors is by far the most "
        f"important choice. **A, learning rate:** {gA['effect']:+.4f} ({P(gA['P'])}); a low learning rate ranks the "
        f"production runs better. **AC:** {gAC['effect']:+.4f} ({P(gAC['P'])}); a high learning rate costs "
        f"{-SC['A_at_C']['low']:.3f} AUC with 8 leaves per tree but only {-SC['A_at_C']['high']:.3f} with the largest "
        f"trees ({R.ref('f:inter')}). A plausible mechanism: the leaf limit only binds at the low learning rate, while at "
        f"the high one the trees grew {min(r['Mean leaves per tree'] for r in hi_lr.values()):.0f} to "
        f"{max(r['Mean leaves per tree'] for r in hi_lr.values()):.0f} leaves whatever the limit. Under the conditions of "
        f"the response surface study (D = +1, E = -1; 24 runs) only A is significant ({sub['A']['effect']:+.4f}, "
        f"{P(sub['A']['P'])}; {R.ref('t:subset')}).")
    rep.para(
        "In the normal probability plot D lies far off the line, while A and AC sit at the ends of the line formed by "
        f"the other effects: significant but small, with about {31 * ALPHA:.1f} false positives expected among 31 tests. "
        f"E has no significant effect ({gE['effect']:+.4f}, {P(gE['P'])}), nor do B and C have a significant main "
        f"effect, and the blocks do not differ (f_{{0}} = {SC['block_F']:.2f}, {P(SC['block_P'])}). The center point "
        f"({a4(SC['mean_center'])}) does not differ from the corner average ({a4(SC['mean_factorial'])}; "
        f"f_{{0}} = {SC['curvature_F']:.3f}, {P(SC['curvature_P'])}), but with one center run per block this curvature "
        f"test is weak: the 95% CI of the difference is ({SC['curvature_ci'][0]:+.3f}, {SC['curvature_ci'][1]:+.3f}), "
        f"and detection with probability 0.90 needs a curvature of about {SC['curvature_detectable_90']:.3f}. The "
        f"reduced model with {and_list(SC['selected_terms'])} shows no significant lack of fit against the pooled error "
        f"(f_{{0}} = {SC['lof_F']:.2f}, {P(SC['lof_P'])}; {R.ref('t:anovared')}): it captures the large effects, and "
        "steepest ascent is the next step (Section 4.6).")
    db = ad["D_by_block"]
    extra = ea["extra"]
    ex_eff = [abs(v) for v in ea["extra_effects"].values()]
    robust = [t_ for t_ in ln["active"] if t_ in SC["significant_terms"]]
    rep.para(
        "**Additivity and the error term.** The blocked analysis assumes that each effect is the same in every "
        f"partition. For D this fails: its effect is {db[0]:.3f}, {db[1]:.3f} and {db[2]:.3f} in the three partitions "
        f"(D-by-block f_{{0}} = {ad['DxB_F']:.1f}, {P(ad['DxB_P'])}; {R.ref('f:resid')}c), and this interaction makes "
        f"up {100 * ad['DxB_share_of_error_SS']:.0f}% of the pooled error sum of squares. For a new partition, D must be "
        "judged against its own variation between partitions, a test with only 2 degrees of freedom "
        f"(t_{{0}} = {ad['D_vs_interaction_t']:.2f}, {P(ad['D_vs_interaction_P'])}); the one-factor study settles it "
        "with ten partitions (Section 4.3). The other effects, tested against the error that remains once the D-by-block "
        f"interaction is a model term ({ea['df']} degrees of freedom), gain precision: {WORDS[len(extra)]} small "
        f"interactions also become significant ({and_list(extra)}, {min(ex_eff):.3f} to {max(ex_eff):.3f}; "
        f"{R.ref('t:effects')}), and the reduced model then shows lack of fit (f_{{0}} = {ea['lof_F']:.2f}, "
        f"{P(ea['lof_P'])}). Lenth's method, which needs no error term (Montgomery, 2017), flags only "
        f"{and_list(ln['active'])}. So {and_list(robust)} are robust, AC holds under both error terms, and the small "
        "interactions depend on the choice of error.")
    half = {r["term"]: r for r in SC["half"]}
    q = {r["term"]: r for r in SC["quarter"]}
    sig_half = [t for t, r in half.items() if r["P"] < ALPHA]
    sig_q = [t for t, r in q.items() if r["P"] < ALPHA]
    full_sig = [t for t in SC["significant_terms"] if len(t) <= 2]
    missed = [t for t in full_sig if t not in sig_half]
    bcde = eff("BCDE")["effect"]
    rep.para(
        "**Fractional factorials.** The data were reanalyzed as if only a fraction had been run "
        f"({R.ref('t:fractions')}, {R.ref('f:fractions')}). The half fraction 2^{{5-1}} with I = ABCDE (resolution V) "
        "keeps 16 treatments; each estimate equals the sum of the aliased full-design effects, for example A: "
        f"{half['A']['effect']:+.5f} = {gA['effect']:+.5f} (A) {bcde:+.5f} (BCDE). It finds {and_list(sig_half)} "
        f"({P(half['D']['P'])}) but misses {and_list(missed)} ({and_list([P(half[t]['P']) for t in missed])}): the "
        f"standard error of an effect grows by about √2 and the error has {SC['half_error_df']} instead of "
        f"{SC['df_error']} degrees of freedom. The quarter fraction 2^{{5-2}} with D = AB and E = AC "
        "(I = ABD = ACE = BCDE, resolution III) keeps 8 treatments and also finds only "
        f"{' and '.join(sig_q)}; its estimate of E is {q['E']['effect']:+.4f} instead of {gE['effect']:+.4f} because E "
        f"is aliased with AC ({gAC['effect']:+.4f}). Fractionation here costs detection power before aliasing becomes "
        "the main problem.")


def rsm_section(rep, R):
    rep.h2("Response surface method")
    if not RSM:
        return
    write_rsm(rep, R)


def validation_section(rep, R):
    rep.h2("Validation and discussion")
    if not VAL:
        return
    write_validation(rep, R)


def write_rsm(rep, R):
    path = pd.DataFrame(RSM["path"])
    first = path.iloc[0]
    best = path.loc[path["step"] == RSM["best_step"]].iloc[0]
    beyond = path[path["step"] > RSM["best_step"]]
    coefs = {c["Term"]: c for c in RSM["coefficients"]}
    an = {r["Source"]: r for r in RSM["anova"]}
    lev = {r["Factor"]: r for r in RSM["levels"]}
    opt, pr = RSM["optimum_settings"], RSM["optimum_prediction"]
    xs, lam = RSM["stationary_point"], RSM["eigenvalues"]
    sc = {c["Term"]: c["Coef"] for c in SC["coefficients"]}
    stb, ad, tc = RSM["stats_blocked"], RSM["additivity"], RSM["trees_contrast"]
    quad_p = [coefs[t]["P"] for t in ("AA", "BB", "CC", "DD")]
    eig = {e["Dominant direction"]: e["Value"] for e in RSM["eigen"]}
    bnd = [l for l, u in zip("ABCD", RSM["optimum_coded"]) if abs(u) >= 0.999]
    tb = SC["time_B_factor"]
    fxb, sh, lt = RSM["factor_by_block"], RSM["ss_share"], RSM["leaves_top_C"]
    stu = RSM["stats_unblocked"]
    byp = pd.DataFrame(RSM["optimum_by_partition"])
    assert byp["Learning rate"].nunique() == 1, "the per-partition optima no longer share the learning rate"
    step_factor = (OF["levels"][-1] / OF["levels"][0]) ** (0.25 / 2)
    rep.para(
        "The screening found no significant curvature (a weak test), so the first-order model was used to move toward "
        "better settings by the method of steepest ascent, and a second-order model was fitted once the response "
        "stopped rising (Montgomery et al., 2011, Chapter 7). The fail-class weight was fixed at 1 (no weighting), the "
        "simplest setting, because it had no significant effect.")
    rep.para(
        f"**Steepest ascent.** At the start of the path the gradient of the reduced model is {sc['D']:+.4f} per coded "
        f"unit for D, {sc['A']:+.4f} for A, {sc.get('C', 0.0):+.4f} for C and zero for B. D was therefore the base "
        f"factor and moved 0.25 coded units per step (a factor of {step_factor:.2f} in the number of sensors), while "
        f"the learning rate fell slightly ({R.ref('t:path')}, {R.ref('f:path')}). The mean AUC rose from "
        f"{a3(first['Mean'])} at step 0 (the center of A to D, fail-class weight 1) to {a3(best['Mean'])} at step "
        f"{int(best['step'])} ({_g(best['top_k'])} sensors, learning rate {best['learning_rate']:.3f}) and then stayed "
        f"level within the noise ({a3(beyond['Mean'].min())} to {a3(beyond['Mean'].max())}), where the three "
        "partitions disagree.")
    rep.para(
        f"**Central composite design.** Around step {int(best['step'])} a face-centered CCD in A, B, C and D was run in "
        f"the three blocks: 16 factorial, 8 axial and 1 center point, {RSM['n_runs']} runs "
        f"({R.refs('t:ccdlevels', 't:ccdruns')}). A, B and C cover the same coded range as in the screening, now "
        f"centered on their path values (learning rate {lev['A']['-1']:.3f} to {lev['A']['+1']:.2f}), D spans "
        f"{_g(lev['D']['-1'])} to {_g(lev['D']['+1'])} sensors, and the trees again stay below the highest leaf limit "
        f"of {lt['limit']} (about {lt['mean']:.0f} leaves). In the second-order model with blocks "
        f"({R.refs('t:rsmanova', 't:rsmcoef')}) the linear terms are significant (f_{{0}} = {an['Linear']['F']:.2f}, "
        f"{P(an['Linear']['P'])}), carried by A ({coefs['A']['Coef']:+.4f} per coded unit, {P(coefs['A']['P'])}) and D "
        f"({coefs['D']['Coef']:+.4f}, {P(coefs['D']['P'])}), and the square terms are significant as a group "
        f"(f_{{0}} = {an['Square']['F']:.2f}, {P(an['Square']['P'])}), although no single quadratic coefficient is "
        f"(P = {min(quad_p):.2f} to {max(quad_p):.2f}). The interactions ({P(an['Interaction']['P'])}) and the lack of "
        f"fit ({P(RSM['lof_P'])}) are not significant, and the residuals show no departure from normality "
        f"({P(RSM['resid_AD_p'])}; {R.ref('f:path')}). As in the screening, however, the effect of D depends on the "
        f"partition (D-by-block f_{{0}} = {ad['DxB_F']:.1f}, {P(ad['DxB_P'])}; effect {ad['D_diff_by_block'][0]:.3f}, "
        f"{ad['D_diff_by_block'][1]:.3f} and {ad['D_diff_by_block'][2]:.3f}), and against this variation D is not "
        f"significant (t_{{0}} = {ad['D_vs_interaction_t']:.2f}, 2 degrees of freedom, {P(ad['D_vs_interaction_P'])}); "
        f"A, B and C show no significant interaction with the partitions (A-by-block {P(fxb['A']['P'])}). With the "
        f"blocks the model explains {100 * stb['R2']:.1f}% of the variation (adjusted {100 * stb['R2_adj']:.1f}%, "
        f"predicted {100 * stb['R2_pred']:.1f}%), but {100 * sh['blocks']:.0f}% is the difference between the "
        f"partitions and only {100 * sh['factors']:.0f}% the factor terms; without blocks the predicted R^{{2}} is "
        f"negative ({100 * stu['R2_pred']:.0f}%).")
    rep.para(
        f"**Canonical analysis and optimum.** All four eigenvalues of the matrix of second-order coefficients are "
        f"negative ({min(lam):.4f} to {max(lam):.5f}; {R.ref('t:eigen')}), so the fitted surface has a maximum, but its "
        f"stationary point lies far outside the region (coded A = {xs[0]:.0f}, B = {xs[1]:.0f}) because the eigenvalue "
        f"along B, the number of trees, is practically zero ({eig['B']:.5f}). The surface is a rising ridge, nearly flat "
        "in that direction but still rising slowly toward lower learning rates and more trees (Montgomery, 2017; "
        f"{R.ref('f:contours')}). With a standard error of {RSM['se_quadratic_coef']:.4f} per quadratic coefficient, "
        "none of the eigenvalues is clearly different from zero. The optimum was therefore taken as the highest "
        f"predicted point inside the region ({R.ref('t:optimum')}): learning rate {opt['learning_rate']:.3f}, "
        f"{opt['n_trees']:g} trees, {opt['max_leaves']:g} leaves per tree, {opt['top_k']:g} sensors and fail-class "
        f"weight 1, with a predicted AUC of {a3(pr['fit'])}, 95% CI ({a3(pr['CI low'])}, {a3(pr['CI high'])}) from the "
        f"blocked model, conditional on partitions 1 to 3; a run on a new partition is expected within the PI "
        f"({a3(pr['PI low'])}, {a3(pr['PI high'])}) from the model without blocks. The optimum lies on the boundary in "
        f"{and_list(bnd)}, so a further step toward lower learning rates could pay off. The trees matter little: "
        f"{tc['n_trees_low']:g} instead of {opt['n_trees']:g} trees lose a predicted {tc['diff']:.3f} (standard error "
        f"{tc['se']:.3f}, {P(tc['P'])}), while 600 instead of 100 trees multiplied the training time by "
        f"{tb['average']:.2f} on average and by {tb['low_A']:.2f} at the low learning rate ({R.ref('t:time')}). Fitted "
        f"to each partition alone, the optimum keeps the lowest learning rate but moves to {byp['Sensors kept'].min():g} "
        f"to {byp['Sensors kept'].max():g} sensors, {byp['Trees'].min():g} to {byp['Trees'].max():g} trees and "
        f"{byp['Leaves per tree'].min():g} to {byp['Leaves per tree'].max():g} leaves ({R.ref('t:optpart')}): with "
        "three partitions only the learning rate of the optimum is determined.")


def write_validation(rep, R):
    conf = {r["Configuration"]: r for r in VAL["confirmation"]}
    hold = {r["Configuration"]: r for r in VAL["holdout"]}
    refit = {r["Configuration"]: r for r in VAL["refit_summary"]}
    gap = {r["Configuration"]: r for r in VAL["gap"]}
    pairs = {r["Comparison"]: r for r in VAL["pairs"]}
    pr, rf, om, hd = VAL["paired"], VAL["refit_test"], VAL["optimism"], VAL["holdout_diff"]
    un, rcmp = VAL["uncertainty"], VAL["refit_compare"]
    od, co, ck = rcmp["optimum_vs_default"], rcmp["center_vs_optimum"], rcmp["center_vs_corner"]
    pred = RSM["optimum_prediction"]
    opt_c = conf["RSM optimum"]
    n_in = round(20 * VAL["rsm_pi_coverage"])
    bc_opt = pairs["Best factorial corner - RSM optimum"]
    bc_def = pairs["Default - Best factorial corner"]
    assert un["ci_pred_all"][0] <= opt_c["Mean AUC"] <= un["ci_pred_all"][1]
    rep.para(
        "The optimum was selected on partitions 1 to 3, so its predicted value is optimistic. Four configurations were "
        f"therefore evaluated on 20 partitions that played no role in the search ({R.ref('t:valcfg')}, "
        f"{R.ref('t:confirm')}, {R.ref('f:confirm')}): the default settings of the classifier ({cfg_text('Default')}), "
        "the design center, the best factorial corner and the RSM optimum. The optimum reached a mean AUC of "
        f"{a3(opt_c['Mean AUC'])} (95% CI ({a3(opt_c['CI low'])}, {a3(opt_c['CI high'])})), {om['rsm_drop']:.3f} below "
        f"the prediction, and {n_in} of the 20 runs fell inside its prediction interval. The CI of the prediction is "
        "conditional on partitions 1 to 3; with the partition-to-partition variation of the CCD blocks added (standard "
        f"deviation {un['sigma_b']:.4f}) it becomes ({a3(un['ci_pred_all'][0])}, {a3(un['ci_pred_all'][1])}) and contains "
        f"the confirmed mean (shortfall t_{{0}} = {un['t_shortfall']:.2f}, about {un['df_shortfall']:.0f} degrees of "
        f"freedom, {P(un['P_shortfall'])}). The design center and the best factorial corner, also run on partitions 1 "
        f"to 3, scored {om['partition_effect']:.3f} lower on fresh partitions, so roughly that much of the drop may come "
        f"from easier partitions, but with a standard error of {un['se_partition_effect']:.3f} this part cannot be told "
        f"from zero. The remaining {om['selection_optimism']:.3f} is the optimism of choosing the maximum of a surface "
        "fitted to three partitions; the data cannot separate the two parts.")
    seven(rep, "Paired t test, optimum versus default configuration", [
        "the mean difference μ_{D} in cross-validated AUC between the optimum and the default on the same partition.",
        "μ_{D} = 0.", "μ_{D} > 0 (the optimum is better).",
        f"t_{{0}} = mean difference divided by its standard error, t distribution with {pr['df']} degrees of freedom; "
        f"requires approximately normal differences (Anderson-Darling: {P(pr['diff_AD_p'])}).",
        f"P < 0.05, equivalently t_{{0}} > t_{{0.05,{pr['df']}}} = {pr['t_crit_one_sided']:.3f}.",
        f"mean difference {pr['mean_diff']:+.4f}, standard deviation {pr['sd_diff']:.4f}, t_{{0}} = {pr['t0']:.2f}, "
        f"{P(pr['P'])}; 95% CI ({pr['ci_diff'][0]:+.4f}, {pr['ci_diff'][1]:+.4f}); the optimum scored higher on "
        f"{pr['wins']} of the 20 partitions.",
        ("H_{0} is rejected: the optimum ranks the production runs better than the default settings." if pr["P"] < ALPHA
         else "H_{0} is not rejected: there is no evidence that the optimum beats the default on fresh partitions (its "
              f"mean is {abs(pr['mean_diff']):.3f} {'lower' if pr['mean_diff'] < 0 else 'higher'}).")])
    means = {k: v["Mean AUC"] for k, v in conf.items()}
    assert min(means, key=means.get) == "Design center" and max(means, key=means.get) == "Best factorial corner"
    n_pairs = len(VAL["pairs"])
    rep.para(
        f"Pairing matters here (r = {pr['corr']:.2f}; the unpaired t test gives t_{{0}} = {pr['two_sample_t0']:.2f}, "
        f"one-sided {P(pr['two_sample_P'])}), but there is no gain to detect. The Pitman-Morgan test finds no "
        f"significant difference in spread ({P(pr['pitman_P'])}); the F test ({P(pr['F_P'])}) is not valid for these "
        f"correlated samples. Among all six pairs ({R.ref('t:pairs')}), the best factorial corner has the highest mean "
        f"({a3(means['Best factorial corner'])}) and beats the optimum by {bc_opt['Mean difference']:.3f} "
        f"(t_{{0}} = {bc_opt['t0']:.2f}, {P(bc_opt['P (two-sided)'])}, below the Bonferroni threshold of "
        f"0.05/{n_pairs} = {ALPHA / n_pairs:.4f}) but not the default ({P(bc_def['P (two-sided)'])}); the design center "
        f"is clearly worst ({a3(means['Design center'])}). The response surface did not improve on the best corner of "
        "the screening, and no tuned setting beats the defaults significantly.")
    names = {"Design center": "the design center", "RSM optimum": "the optimum", "Default": "the default",
             "Best factorial corner": "the best corner"}
    order = sorted(refit, key=lambda k: -refit[k]["Mean holdout AUC"])
    ranked = [f"{names[k]} ({a3(refit[k]['Mean holdout AUC'])})" for k in order]
    if rf["P"] < ALPHA and od["ci_two_way"][0] > 0:
        verdict = "is significant for these production runs but borderline once their sampling is included"
    elif rf["P"] < ALPHA:
        verdict = "is significant for these production runs but not established once their sampling is included"
    else:
        verdict = "is not significant"
    rep.para(
        f"**Holdout check.** Fitted once on all {num(D['dev_runs'], 0)} development runs, the four configurations "
        f"scored between {a3(min(h['Holdout AUC'] for h in hold.values()))} and "
        f"{a3(max(h['Holdout AUC'] for h in hold.values()))} on the {D['holdout_runs']} newest production runs, with "
        f"wide stratified bootstrap intervals (Efron and Tibshirani, 1993; {R.ref('t:holdout')}, {R.ref('f:roc')}). "
        f"Refitted on 20 random 90% subsamples of the development runs ({R.ref('t:refits')}), {ranked[0]} has the "
        f"highest mean holdout AUC, followed by {and_list(ranked[1:])}. Trained on the same subsample, the optimum beats "
        f"the default in {rf['wins']} of 20 refits (mean difference {rf['mean_diff']:+.3f}, paired t_{{0}} = "
        f"{rf['t0']:.2f}, {rf['df']} degrees of freedom, {P(rf['P'])}). That test is conditional on the "
        f"{D['holdout_runs']} holdout runs, which every refit scores; a two-way bootstrap that also resamples them gives "
        f"the 95% interval ({od['ci_two_way'][0]:+.3f}, {od['ci_two_way'][1]:+.3f}). The advantage of the optimum "
        f"is therefore {verdict.removeprefix('is ')}.")
    gaps = {k: g["Gap"] for k, g in gap.items()}
    assert min(gaps, key=gaps.get) == "Design center" and max(gaps, key=gaps.get) == "Best factorial corner"
    caught = and_list([str(v) for v in VAL["fails_caught_top10"]], "or")
    dc = cfg("Design center")
    rep.para(
        f"**Discussion.** Cross-validation and the holdout disagree. Every configuration loses {min(gaps.values()):.2f} "
        f"to {max(gaps.values()):.2f} AUC on the newest production runs ({R.ref('t:gap')}), and the ranking changes: the "
        f"design center, worst under cross-validation and the only configuration with few sensors "
        f"({float(dc['Top k']):g}) and a fail-class weight above 1, loses least, and the best corner loses most. With "
        f"{D['holdout_fails']} fails these differences are not established: the design center leads the optimum by "
        f"{co['mean_diff']:.3f} (refits {P(co['P_refit'])}; two-way interval ({co['ci_two_way'][0]:+.3f}, "
        f"{co['ci_two_way'][1]:+.3f})), and even its lead over the best corner (refits t_{{0}} = {ck['t0']:.2f}) is not "
        f"significant once the holdout runs are resampled ({ck['ci_two_way'][0]:+.3f}, {ck['ci_two_way'][1]:+.3f}). "
        f"Flagging the 10% riskiest holdout production runs ({VAL['n_flagged_top10']}) catches only {caught} of the "
        f"{D['holdout_fails']} fails, about what random flagging would catch ({VAL['chance_top10']:.1f}). The holdout "
        "cannot show what causes the drop, but the clustering of the fails in time (Section 4.3) points to a process "
        "that changes from week to week: cross-validation within one period overstates how well the detector will work "
        "in the next one.")
    rep.para(
        "**Limitations.** This is a computer experiment on one data set. Three partitions per design point were too few "
        "for the response surface, and the fitted optimum did not hold up on fresh partitions. The leaf limit of "
        f"{max(leaves('low'))} was never reached. The sensors are ranked one at a time, which ignores sensors that are "
        "informative only in combination. A time-ordered validation inside the experiment, training on earlier and "
        "testing on later weeks, would optimize the quantity that matters in production.")


# ================================================================== 5 Conclusion and references
def conclusion(rep, R):
    rep.h1("Conclusion")
    if not (RSM and VAL):
        return
    pr = VAL["paired"]
    od = VAL["refit_compare"]["optimum_vs_default"]
    conf = {r["Configuration"]: r for r in VAL["confirmation"]}
    pairs = {r["Comparison"]: r for r in VAL["pairs"]}
    refit = {r["Configuration"]: r["Mean holdout AUC"] for r in VAL["refit_summary"]}
    gap = [g["Gap"] for g in VAL["gap"]]
    opt = RSM["optimum_settings"]
    gD, gAC, t = eff("D"), eff("AC"), OF["two_sample"]
    ccd_ac = {c["Term"]: c for c in RSM["coefficients"]}["AC"]
    dc = cfg("Design center")
    lo_lr = leaves("low")
    assert max(refit, key=refit.get) == "Design center" and min(refit, key=refit.get) == "Best factorial corner"
    rep.para(
        "Five hyperparameters of a gradient-boosted fault detector for the SECOM process were studied as the factors of "
        "a sequence of designed experiments, with the cross-validated ROC-AUC as the response and random partitions of "
        "the data as blocks. The number of sensors kept dominates: 300 instead of 30 sensors raises the AUC by "
        f"{gD['effect']:.3f} on average in the factorial and by {t['mean_diff']:.3f} at the center setting, with "
        "diminishing returns toward all usable sensors. A low learning rate helps. The screening suggested that it "
        f"helps most with small trees (AC, {P(gAC['P'])}), but the central composite design did not confirm this "
        f"interaction (same sign, {P(ccd_ac['P'])}). The fail-class weight and the number of trees have no detectable "
        "effect, and the tree size no detectable main effect, within the studied ranges; the trees grew only about "
        f"{round(lo_lr[max(lo_lr)]['Mean leaves per tree'], -1):.0f} of the {max(lo_lr)} leaves allowed.")
    rep.para(
        "The design-of-experiments tools showed both their value and their limits. Ten partitions settled the effect "
        "of D, which three could not because it varied strongly between them; the same variation makes the small "
        "interactions of the screening depend on the choice of error term. Both fractions found only the dominant "
        "factor, and the quarter fraction confused the fail-class weight with the AC interaction. The response surface "
        f"on three partitions pointed to an optimum (learning rate {opt['learning_rate']:.3f}, {opt['n_trees']:g} trees, "
        f"{opt['max_leaves']:g} leaves, {opt['top_k']:g} sensors) whose predicted AUC of "
        f"{a3(RSM['optimum_prediction']['fit'])} shrank to {a3(conf['RSM optimum']['Mean AUC'])} on fresh partitions: no "
        f"better than the defaults ({P(pr['P'])}) and worse than the best factorial corner "
        f"({P(pairs['Best factorial corner - RSM optimum']['P (two-sided)'])}). Fitted to each partition alone, only its "
        "learning rate stayed the same. Confirmation runs on fresh partitions are therefore essential.")
    rep.para(
        f"On the newest production runs every configuration loses {min(gap):.2f} to {max(gap):.2f} AUC and the ranking "
        f"changes. The optimum tends to beat the default there ({od['wins']} of 20 refits), but with "
        f"{D['holdout_fails']} holdout fails the margin is borderline (95% interval {od['ci_two_way'][0]:.3f} to "
        f"{od['ci_two_way'][1]:.3f}). Within one period, keeping most of the usable sensors with a low learning rate "
        "maximizes the cross-validated AUC, yet the configuration that embodies this recipe, the best corner, had the "
        f"lowest mean holdout AUC ({a3(refit['Best factorial corner'])}), and the design center, with "
        f"{float(dc['Top k']):g} sensors and class weighting, the highest ({a3(refit['Design center'])}), although these "
        "holdout differences are not established. The number of sensors and the class weight should therefore be "
        "chosen with a forward-in-time validation, and the detector retrained on recent production data, because the "
        "change over time is larger than anything gained by tuning.")


def references(rep):
    rep.h1("References", numbered=False)
    for r in [
        "D'Agostino, R. B. and Stephens, M. A. (1986). *Goodness-of-Fit Techniques*. Marcel Dekker.",
        "Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.",
        "Filliben, J. J. (1975). The probability plot correlation coefficient test for normality. *Technometrics* 17, 111-117.",
        "Greenhouse, S. W. and Geisser, S. (1959). On methods in the analysis of profile data. *Psychometrika* 24, 95-112.",
        "McCann, M. and Johnston, A. (2008). SECOM [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305",
        "McCullagh, P. and Nelder, J. A. (1989). *Generalized Linear Models*, 2nd edition. Chapman and Hall.",
        "Montgomery, D. C. (2017). *Design and Analysis of Experiments*, 9th edition. Wiley.",
        "Montgomery, D. C., Runger, G. C. and Hubele, N. F. (2011). *Engineering Statistics*, 5th edition, SI version. Wiley.",
        "Morgan, W. A. (1939). A test for the significance of the difference between the two variances in a sample from a normal bivariate population. *Biometrika* 31, 13-19.",
        "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research* 12, 2825-2830.",
        "Pitman, E. J. G. (1939). A note on normal correlation. *Biometrika* 31, 9-12.",
        "Seabold, S. and Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92-96.",
        "Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17, 261-272.",
        "Wald, A. and Wolfowitz, J. (1940). On a test whether two samples are from the same population. *Annals of Mathematical Statistics* 11, 147-162.",
    ]:
        rep.para(r, space_after=3, size=9, align="left")


def write_body(rep, R):
    introduction(rep, R)
    setup(rep, R)
    results(rep, R)
    analysis_section(rep, R)
    conclusion(rep, R)
    references(rep)
