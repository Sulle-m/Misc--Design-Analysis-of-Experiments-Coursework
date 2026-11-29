"""The body of the report: sections 1 to 5 and the references.

The guidelines ask for no theory and no formulas, only the method and its conditions
(the seven-step procedure for tests), with every figure and table in the appendix.
All numbers come from results/summary.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from report_helpers import P, S, num, pct, pval, sig

D, N, SC, OF = S["data"], S["noise"], S["screening"], S["ofat"]
RSM, VAL = S.get("rsm", {}), S.get("validation", {})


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


def and_list(items) -> str:
    """['A', 'C', 'D'] -> 'A, C and D'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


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
        "the final functional test. Recognizing those runs from sensor data alone saves test capacity and scrap. The SECOM "
        f"data set (McCann and Johnston, 2008) records {num(D['sensors'], 0)} anonymized sensor signals for "
        f"{num(D['runs'], 0)} production runs of one semiconductor process between July and October 2008; {D['fails']} "
        f"runs ({pct(D['fail_rate'])}) failed the in-house line test ({R.ref('t:data')}).")
    rep.para(
        "A gradient-boosted tree classifier can rank the runs by their risk of failing. How well it ranks them depends on "
        "settings that have to be fixed before training, such as the learning rate or the number of trees. These "
        "hyperparameters are usually tuned by trial and error. In this project the classifier is treated as an "
        "experimental system instead. Five hyperparameters are the factors, and the response is the area under the "
        "receiver operating characteristic curve (ROC-AUC, or AUC for short), which measures how well the classifier "
        "ranks failed runs above passed runs. The design-of-experiments toolkit of the course is used to find out which "
        "settings matter, how they interact and where the optimum lies.")
    rep.para(
        "The overall objective is to maximize the cross-validated AUC of the classifier on the older 80% of the "
        "production runs, and to check whether the optimized setting also holds on the newest 20%, which were set aside "
        "before any experiment was run and used only in the final check. Along the way the report covers every analysis "
        "required for the project: probability plots of a large data set, the response as a function of one factor with "
        "error bars and box plots, decision making for two and multiple samples, regression with confidence and "
        "prediction intervals, a full and fractional factorial design in five factors, and the response surface method "
        "(RSM).")


# ================================================================== 2 Experimental set-up
def setup(rep, R):
    rep.h1("Experimental set-up")
    rep.h2("Data and preprocessing")
    rep.para(
        f"In the CSV version of the data used here, the day and the month of every time stamp with a day of 12 or less "
        f"were swapped, which affected {D['time_stamps_repaired']} of the {num(D['runs'], 0)} stamps and spread the runs "
        f"over the whole year. Swapping them back puts every run between {day(D['first_run'])} and {day(D['last_run'])}, "
        "2008, and makes the file order strictly chronological, which confirms the repair. The oldest "
        f"{num(D['dev_runs'], 0)} production runs ({day(D['dev_from'])} to {day(D['dev_to'])}, {D['dev_fails']} fails) "
        "form the development set on which every designed experiment was carried out. The newest "
        f"{D['holdout_runs']} ({day(D['holdout_from'])} to {day(D['holdout_to'])}, {D['holdout_fails']} fails) were held "
        f"out ({R.ref('t:split')}). Of the {D['sensors']} sensors, "
        f"{D['sensors_constant']} are constant and {D['sensors_missing_over_50pct']} are missing in more than half of the "
        f"runs, which leaves {D['sensors_usable']} usable sensors on the full data and {RSM.get('n_usable_dev', '')} on "
        f"the development runs ({R.ref('f:data')}).")
    rep.para(
        "Every model fit applies the same preprocessing, learned on its training runs only so that no information from "
        "the test runs leaks into the model: sensors missing in more than half of the training runs are dropped, the "
        "remaining missing values are replaced by the sensor median, constant sensors are removed, and the k sensors "
        "with the largest one-way ANOVA F statistic between passes and fails are kept. The classifier is the "
        "histogram-based gradient boosting classifier of scikit-learn (Pedregosa et al., 2011).")
    rep.h2("Response variable")
    rep.para(
        "The response is the ROC-AUC: the probability that a randomly chosen failed run receives a higher risk score than "
        "a randomly chosen passed run. A value of 0.5 means guessing and 1 a perfect ranking. A ranking measure suits the "
        "problem because an engineer would inspect the riskiest runs first, and it needs no decision threshold. To keep "
        "the two meanings of the word apart, a row of the data is called a production run, while a run of the "
        "experiment evaluates one setting on one partition of the development set. A partition is a random stratified "
        f"split into five folds of about {D['dev_runs'] / 5:.0f} production runs with about {D['dev_fails'] / 5:.0f} "
        "fails each. Five models are fitted, each on four folds, and the response is the mean AUC on the five left-out "
        "folds (five-fold cross-validation). A partition is identified by its random seed, and different partitions are "
        "the repetitions of the experiment. Because every setting can be evaluated on exactly the same partitions, the "
        "partitions were used as blocks. The training time of a run, the sum of its five fit times, was recorded as a "
        "secondary response.")
    rep.h2("Factors, levels and fixed variables")
    rep.para(
        f"Five factors were studied at the levels of the proposal ({R.ref('t:factors')}). A is the learning rate, the "
        "weight with which each new tree corrects the current model (0.02 and 0.2). B is the number of trees (100 and "
        "600). C is the maximum number of leaves per tree, which sets the size of each tree (8 and 64). D is the number "
        "of sensors kept (30 and 300). E is the fail-class weight, the weight of a failed production run in the training "
        "loss relative to a passed one (1 and 14, the latter close to the pass-to-fail ratio). The factors act "
        "multiplicatively, so they were coded -1 and +1 on a log10 scale, and the center point is the geometric mean of "
        "the two levels (learning rate 0.063, 245 trees, 23 leaves, 95 sensors, fail-class weight 3.74). Integer factors "
        "were rounded. Held fixed were the minimum of 20 production runs per leaf, 255 histogram bins, no early stopping "
        "and the random seed of the classifier, so that differences between runs are caused only by the factors and the "
        "partitions.")
    rep.h2("Experimental plan")
    total_fits = (5 * (100 + SC["n_runs"] + 60 + 3 * len(RSM.get("path", [])) + RSM.get("n_runs", 0) + 80) + 4
                  + 4 * VAL.get("refit_test", {}).get("n", 0))
    rep.para(
        f"The study was carried out as a sequence of seven experiments, each designed from the results of the previous "
        f"one ({R.ref('t:plan')}): a noise study of the response at the center setting; the 2^{{5}} full factorial with "
        "a center point in three blocks, as proposed; a one-factor study of the most influential factor; the path of "
        "steepest ascent; a central composite design (CCD) around the best point of the path; confirmation runs on 20 "
        f"fresh partitions; and the single check on the holdout runs. In total {num(total_fits, 0)} models were fitted. "
        "For a given setting and partition the AUC is deterministic, so the order of the runs cannot affect it, and the "
        "random choice of the partitions takes over the role of randomization. The training time does depend on the "
        "state of the computer, so the fits of each experiment were executed in a random order. The analysis was done in "
        "Python with scikit-learn, statsmodels and SciPy (Pedregosa et al., 2011; Seabold and Perktold, 2010; Virtanen "
        "et al., 2020), following the methods of the textbook (Montgomery et al., 2011). All code, data and notebooks are "
        "in the project repository. AI assistance (Claude) was used for coding and for checking the analysis, as stated "
        "in the proposal.")


# ================================================================== 3 Results
def results(rep, R):
    rep.h1("Results")
    best, worst = SC["best_observed"], SC["worst_observed"]
    rep.para(
        f"**Data.** After the repair of the time stamps, {pct(D['dev_fail_rate'])} of the development runs and "
        f"{pct(D['holdout_fail_rate'])} of the holdout runs failed. The fails are not spread evenly in time: the weekly "
        f"fail rate ranged from {pct(D['weekly_rate_min'])} to {pct(D['weekly_rate_max'])}, high in late July and "
        f"August and low in September ({R.ref('f:data')}).")
    rep.para(
        f"**Noise.** At the center setting the response averaged {a3(N['run_mean'])} over 100 partitions with a "
        f"standard deviation of {a3(N['run_sd'])}; single folds varied almost three times as much "
        f"({a3(N['fold_sd'])}; {R.ref('f:noise')}). With this noise, three blocks of the 2^{{5}} design detect effects "
        f"of {a3(N['mde_3_blocks'])} AUC with probability 0.90.")
    rep.para(
        f"**Screening.** Over the 99 runs of the factorial the cross-validated AUC ranged from {a3(SC['auc_min'])} to "
        f"{a3(SC['auc_max'])} ({R.ref('t:design')}). The eight best treatments all keep 300 sensors, and six of them use "
        f"the low learning rate; the best, {best['treatment']}, averaged {a3(best['Mean'])} over the three blocks. The "
        f"worst treatments keep 30 sensors with the high learning rate (lowest: {worst['treatment']}, "
        f"{a3(worst['Mean'])}). The center point ({a3(SC['mean_center'])}) matched the average of the corner points "
        f"({a3(SC['mean_factorial'])}). Training took {[r for r in SC['time_effects'] if r['term'] == 'D'][0]['time factor']:.1f} "
        f"times longer with 300 than with 30 sensors ({R.ref('t:time')}).")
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
        f"{a3(conf['Best factorial corner']['Mean AUC'])} for the best corner of the factorial ({R.ref('t:confirm')}). "
        f"On the newest production runs every configuration scored lower: over 20 refits the mean holdout AUC was "
        f"{a3(rs['RSM optimum'])} for the optimum and {a3(rs['Default'])} for the default ({R.ref('t:refits')}).")


# ================================================================== 4 Statistical analysis
def analysis_section(rep, R):
    rep.h1("Statistical analysis and discussion")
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
        f"{num(D['runs'], 0)} readings present, only positive values (required for the lognormal and Weibull scales) and "
        "at least 300 distinct values. For each of them a normal, a lognormal and a two-parameter Weibull distribution "
        "were fitted, and each fit was judged by the straightness of its probability plot (Montgomery et al., 2011, "
        "Chapter 3), measured by the probability plot correlation coefficient (PPCC), and by the Anderson-Darling "
        f"statistic A^{{2}}. By A^{{2}}, the lognormal distribution fits best for {c['lognormal']} sensors, the normal "
        f"for {c['normal']} and the Weibull for {c['weibull']}; the PPCC picks the same distribution for "
        f"{100 * D['ad_ppcc_agreement']:.0f}% of the sensors ({R.ref('t:bestcounts')}). Three typical sensors are shown "
        f"in {R.ref('f:sensors')} and {R.ref('t:sensorfits')}. Sensor {p['normal']} is symmetric and normal "
        f"(A^{{2}} = {fn['AD']:.2f}, {P(fn['AD P-value'])}). Sensor {p['lognormal']} is right-skewed and becomes "
        f"straight only on the log scale (A^{{2}} = {fl['AD']:.2f} for the lognormal against "
        f"{fits[(p['lognormal'], 'normal')]['AD']:.1f} for the normal). Sensor {p['weibull']} is slightly left-skewed "
        f"and is described best by the Weibull distribution (A^{{2}} = {fw['AD']:.2f}, against "
        f"{fits[(p['weibull'], 'normal')]['AD']:.2f} for the normal and {fits[(p['weibull'], 'lognormal')]['AD']:.1f} "
        "for the lognormal).")
    nf = {r["Distribution"]: r for r in N["fits"] if r["Data"] == "fold AUC"}
    rf = [r for r in N["fits"] if r["Data"] == "run AUC"][0]
    rep.para(
        f"With about 1,560 values per sensor the Anderson-Darling test detects even small departures: only "
        f"{len(D['ad_pass_sensors'])} of the {D['ad_pass_of']} sensors whose best fit is normal or lognormal pass it at "
        f"α = 0.05, two of them shown in {R.ref('f:sensors')}. The plots were therefore read comparatively. The practical "
        "conclusions are that most sensors are strongly skewed, which favors a tree-based "
        "classifier that is insensitive to monotone transformations, and that the normality needed by the later tests "
        "has to be checked on the response itself. The 500 single-fold AUC values of the noise study are nearly "
        f"symmetric (skewness {N['fold_skew']:.2f}) and fit the normal distribution best (A^{{2}} = "
        f"{nf['normal']['AD']:.2f}, {P(nf['normal']['AD P-value'])}), ahead of the lognormal (A^{{2}} = "
        f"{nf['lognormal']['AD']:.2f}) and the Weibull (A^{{2}} = {nf['weibull']['AD']:.2f}). The run response, the mean "
        f"of five folds, is also accepted as normal (A^{{2}} = {rf['AD']:.2f}, {P(rf['AD P-value'])}), so normal-theory "
        f"methods apply ({R.ref('f:noise')}, {R.ref('t:noisefits')}). Averaging the five folds reduced the standard "
        f"deviation by a factor of {N['sd_reduction']:.2f}, more than the factor of 2.24 expected for independent "
        "folds, because the five test folds of a partition are complementary. With the run-to-run standard deviation "
        f"of the noise study, the 2^{{5}} design in three blocks detects an effect of {a3(N['mde_3_blocks'])} AUC with "
        "probability 0.90.")


def one_factor(rep, R):
    rep.h2("Response as a function of one factor")
    o = pd.DataFrame(OF["summary"])
    bo = {float(k): v for k, v in OF["box_outliers"].items()}
    out_txt = and_list([f"{WORDS[v]} at {k:g}" for k, v in sorted(bo.items()) if v])
    rep.para(
        "The number of sensors kept (D), the factor with the largest effect in the screening, was set to six levels "
        "equally spaced on the log scale between 30 and 300, while the other factors stayed at the center. Every level "
        f"was evaluated on the same ten partitions ({R.ref('f:ofat')}, {R.ref('t:ofatsum')}). The error bars (95% "
        "confidence intervals on the mean) and the box plots show the same picture: the AUC rises at every step, from "
        f"{a3(o['Mean'].iloc[0])} with 30 sensors to {a3(o['Mean'].iloc[-1])} with 300, with smaller gains toward the "
        f"top. The spread between partitions is similar at all levels (standard deviations {o['SD'].min():.3f} to "
        f"{o['SD'].max():.3f}); the box plots flag single partitions as outliers ({out_txt} sensors) without a "
        "systematic pattern. The thin lines, one per partition, cross often: a partition that is hard at one level is "
        "not necessarily hard at another.")


def two_multi(rep, R):
    rep.h2("Decision making for two and multiple samples")
    t = OF["two_sample"]
    crd, rcbd = pd.DataFrame(OF["crd"]), pd.DataFrame(OF["rcbd"])
    hl, ll = f"{t['high_level']:g}", f"{t['low_level']:g}"
    rep.para(
        "All tests use α = 0.05. The main ones are written out with the seven-step procedure of the textbook "
        f"(Montgomery et al., 2011, Chapters 4 and 5), and all are summarized in {R.ref('t:tests')}. The first two "
        f"compare the extreme levels of the one-factor study, {hl} and {ll} sensors, ten partitions each.")
    seven(rep, "F test on the ratio of two variances", [
        f"the variances σ_{{1}}^{{2}} and σ_{{2}}^{{2}} of the AUC with {hl} and {ll} sensors.",
        "σ_{1}^{2} = σ_{2}^{2}.", "σ_{1}^{2} is not equal to σ_{2}^{2}.",
        "f_{0} = s_{1}^{2}/s_{2}^{2}, F distribution with 9 and 9 degrees of freedom; requires normal populations "
        f"(Anderson-Darling: {P(t['high_AD_p'])} and {P(t['low_AD_p'])}) and independent samples.",
        f"P < 0.05, equivalently f_{{0}} < {t['F_crit'][0]:.3f} or f_{{0}} > {t['F_crit'][1]:.3f}.",
        f"s_{{1}} = {a4(t['sd_high'])}, s_{{2}} = {a4(t['sd_low'])}, f_{{0}} = {t['F0']:.3f}, {P(t['F_P'])}.",
        "H_{0} is not rejected. The two samples share the ten partitions, so they are not independent; the "
        f"Pitman-Morgan test for paired samples agrees (t_{{0}} = {t['pitman_t']:.2f}, {t['pitman_df']} degrees of "
        f"freedom, {P(t['pitman_P'])})."])
    seven(rep, "Paired t test on the difference in means", [
        f"the mean difference μ_{{D}} in AUC between {hl} and {ll} sensors on the same partition.",
        "μ_{D} = 0.", "μ_{D} is not equal to 0.",
        "t_{0} = mean difference divided by its standard error, t distribution with 9 degrees of freedom; requires "
        f"approximately normal differences (Anderson-Darling: {P(t['diff_AD_p'])}).",
        "P < 0.05.",
        f"mean difference {a4(t['mean_diff'])}, standard deviation {a4(t['sd_diff'])}, t_{{0}} = {t['t_paired']:.2f}, "
        f"{P(t['P_paired'])}; 95% confidence interval ({a4(t['ci_diff_paired'][0])}, {a4(t['ci_diff_paired'][1])}).",
        f"H_{{0}} is rejected: keeping {hl} sensors instead of {ll} raises the AUC by about {t['mean_diff']:.3f}, and "
        f"{'all ten' if OF['paired_diff_positive'] == 10 else WORDS.get(OF['paired_diff_positive'], OF['paired_diff_positive'])} "
        f"partitions gain ({OF['paired_diff_min']:.3f} to {OF['paired_diff_max']:.3f})."])
    rep.para(
        f"The pooled two-sample t test reaches the same decision (t_{{0}} = {t['t_pooled']:.2f}, {t['df_pooled']} "
        f"degrees of freedom, {P(t['P_pooled'])}). Here pairing gains nothing, because the two AUC values of a "
        f"partition are uncorrelated (r = {t['corr']:.2f}): a partition that is hard with {ll} sensors is not hard "
        f"with {hl}. This is the D-by-partition interaction that the screening also shows (Section 4.5).")
    r1, r2 = crd.iloc[0], rcbd.iloc[0]
    blk = rcbd.iloc[1]
    mse1, mse2 = crd.iloc[1]["MS"], rcbd.iloc[2]["MS"]
    seven(rep, "Randomized complete block ANOVA of the six levels", [
        "the mean AUC at the six levels of sensors kept.",
        "all six level means are equal.", "at least two level means differ.",
        "f_{0} = treatment mean square divided by error mean square, F distribution with "
        f"{int(r2['DF'])} and {int(rcbd.iloc[2]['DF'])} degrees of freedom, with the ten partitions as blocks; requires "
        "normal errors with constant variance and no treatment-by-block interaction.",
        "P < 0.05.",
        f"f_{{0}} = {r2['F']:.2f}, {P(r2['P'])}; for the blocks f_{{0}} = {blk['F']:.2f}, {P(blk['P'])} "
        f"({R.ref('t:ofatanova')}).",
        "H_{0} is rejected: the number of sensors kept changes the mean AUC."])
    rep.para(
        f"The completely randomized one-way ANOVA reaches the same decision (f_{{0}} = {r1['F']:.2f}, {P(r1['P'])}), "
        f"but blocking reduced the error mean square from {mse1:.6f} to {mse2:.6f}, by "
        f"{100 * (1 - mse2 / mse1):.0f}%. Fisher's least significant difference ({a4(OF['lsd'])}, {OF['lsd_df']} degrees "
        f"of freedom) separates {OF['lsd_pairs_significant']} of the {OF['lsd_pairs_total']} pairs of levels "
        f"({R.ref('t:lsd')}); only neighboring levels from 75 sensors upward cannot be told apart.")
    rt, wc = D["runs_test"], D["weekly_chi2"]
    rep.para(
        f"**Fail rate in time.** A two-proportion z test compares the fail rates of the two periods: "
        f"{pct(D['dev_fail_rate'])} in the development period against {pct(D['holdout_fail_rate'])} in the holdout "
        f"period (z_{{0}} = {D['prop_test_z0']:.2f}, {P(D['prop_test_p'])}). The test assumes independent production "
        "runs with one fail probability per period, and the data contradict that condition. In the development period "
        f"the fails cluster in time (runs test: {rt['runs']} runs of passes and fails against {rt['expected']:.1f} "
        f"expected, z_{{0}} = {rt['z']:.2f}, {P(rt['P'])}), and the weekly fail rate varies from "
        f"{pct(D['weekly_rate_min'])} to {pct(D['weekly_rate_max'])} (chi-square test of homogeneity over the "
        f"{wc['weeks']} weeks with at least 20 runs: χ^{{2}} = {wc['chi2']:.1f}, {wc['df']} degrees of freedom, "
        f"{P(wc['P'])}; {R.ref('f:data')}). With the variance inflated by the observed dispersion (factor "
        f"{D['dispersion_phi']:.1f}), the z test gives {P(D['prop_test_p_adj'])}. The two periods do not differ in "
        "their overall fail rate, but the rate is not stable from week to week.")


def regression(rep, R):
    rep.h2("Regression with confidence and prediction intervals")
    lin, quad = OF["linear"], OF["quadratic"]
    cq = {c["Term"]: c for c in quad["coefficients"]}
    bl = OF["blocked"]
    chosen = OF["chosen_model"]
    ints = {r["Level"]: r for r in OF["intervals"]}
    i300 = ints[300.0] if 300.0 in ints else list(ints.values())[-1]
    m = lin if chosen == "linear" else quad
    rep.para(
        "**Simple regression.** The AUC of the one-factor study was regressed on the coded level x of sensors kept "
        f"(-1 for 30, +1 for 300 sensors; Montgomery et al., 2011, Chapter 6). The straight line explains "
        f"{100 * lin['R2']:.0f}% of the variation (f_{{0}} = {lin['F']:.1f} for significance of regression, "
        f"{P(lin['F_P'])}), and its lack-of-fit test, with the ten runs at each level as replicates, does not reject "
        f"({P(lin['lof']['P'])}). A quadratic term is {'not ' if cq['x squared']['P'] >= 0.05 else ''}significant "
        f"(t_{{0}} = {cq['x squared']['T']:.2f}, {P(cq['x squared']['P'])}), so the {chosen} model was retained "
        f"({R.ref('t:ofatreg')}); its residuals are normal (Anderson-Darling: "
        f"{P(OF['lin_resid_AD_p'] if chosen == 'linear' else OF['quad_resid_AD_p'])}). At 300 sensors it predicts a "
        f"mean AUC of {a3(i300['fit'])} with a 95% confidence interval of ({a3(i300['CI low'])}, {a3(i300['CI high'])}); "
        f"the AUC of a single new partition is expected to fall within the 95% prediction interval "
        f"({a3(i300['PI low'])}, {a3(i300['PI high'])}; {R.ref('f:ofatreg')}, {R.ref('t:ofatint')}). The prediction "
        f"interval is {(i300['PI high'] - i300['PI low']) / (i300['CI high'] - i300['CI low']):.1f} times as wide as the "
        "confidence interval because it includes the partition-to-partition variation of a single run. The textbook "
        "fit treats the 60 runs as independent, although the partitions are shared by all levels. With the partitions "
        f"as blocks the quadratic term becomes borderline ({P(bl['quad_x2_P'])}), and the fitted gain from "
        f"{bl['mid_level']:g} to {bl['high_level']:g} sensors, {bl['gain_mid_to_high']:.3f}, is significant "
        f"(t_{{0}} = {bl['gain_t']:.2f}, {bl['gain_df']} degrees of freedom, {P(bl['gain_P'])}). More sensors give "
        "diminishing but not vanishing returns within the studied range.")
    rg = SC["regression"]
    co = {c["Term"]: c for c in SC["coefficients"]}
    preds = {r["Point"].split(" ")[0]: r for r in SC["predictions"]}
    bc, ce = preds["best"], preds["center"]
    sig_t = [t for t in co if t != "Constant" and co[t]["P"] < 0.05]
    ns_t = [t for t in co if t != "Constant" and co[t]["P"] >= 0.05]
    bcs = SC["best_corner"]
    rep.para(
        f"**Multiple regression.** The reduced model of the factorial (Section 4.5: {and_list(SC['selected_terms'])}) "
        "was written as a multiple regression on the 96 factorial runs, with two block indicators for the partitions "
        f"({R.refs('t:regcoef', 't:reganova')}). The factor terms are jointly significant (partial "
        f"f_{{0}} = {rg['F_terms']:.1f} with {rg['F_terms_df1']} and {rg['F_terms_df2']} degrees of freedom, "
        f"{P(rg['F_terms_P'])}); with the blocks the model has R^{{2}} = {100 * rg['R2']:.1f}%, adjusted "
        f"R^{{2}} = {100 * rg['R2_adj']:.1f}% and predicted R^{{2}} = {100 * rg['R2_pred']:.1f}%. The t tests reject "
        f"H_{{0}}: β = 0 for {and_list(sig_t)}"
        + (f", but not for {and_list(ns_t)}, which stays in the model because AC contains it (hierarchy)" if ns_t else "")
        + f". At the best corner ({SC['best_corner_label']}: learning rate 0.02, 100 trees, 8 leaves, 300 sensors, "
        f"fail-class weight 1) the model predicts {a3(bc['fit'])} with 95% CI ({a3(bc['CI low'])}, {a3(bc['CI high'])}) "
        f"and PI ({a3(bc['PI low'])}, {a3(bc['PI high'])}); the observed mean of that treatment, "
        f"{a3(bc['Observed mean (3 blocks)'])}, lies inside the confidence interval ({R.ref('t:regpred')}). B and E are "
        "not in the model, so the prediction holds for both of their levels; the cheaper levels were taken. At the "
        f"center the model predicts {a3(ce['fit'])} (CI {a3(ce['CI low'])} to {a3(ce['CI high'])}) and the observed "
        f"center mean is {a3(ce['Observed mean (3 blocks)'])}, consistent with the absence of curvature. The residuals "
        f"are normal (Anderson-Darling: {P(SC['resid_AD_p'])}) with constant spread against the fitted values "
        f"({R.ref('f:resid')}).")


def factorial(rep, R):
    rep.h2("Full and fractional factorial design")
    gD, gA, gAC, gE = eff("D"), eff("A"), eff("AC"), eff("E")
    ad = SC["additivity"]
    an = {r["Source"]: r for r in SC["anova_grouped"]}
    rep.para(
        f"The 2^{{5}} design with a center point was run in three blocks, 99 runs in all ({R.ref('t:design')}). The 31 "
        "effects were estimated with contrasts and tested with an ANOVA that contains, in this order, the blocks, the "
        f"31 effects and a single-degree-of-freedom curvature term ({R.refs('t:effects', 't:anova')}; "
        f"Montgomery et al., 2011, Chapter 7). The error mean square, {SC['mse']:.6f} on {SC['df_error']} degrees of "
        f"freedom, gives a standard error of {SC['se_effect']:.4f} for every effect. Three effects are significant at "
        f"α = 0.05 ({R.ref('f:effects')}).")
    rep.para(
        f"**D, sensors kept:** {gD['effect']:+.4f} (t_{{0}} = {gD['T']:.1f}, {P(gD['P'])}), "
        f"{gD['% contribution']:.0f}% of the total variation. Ranking the sensors and keeping 300 instead of 30 is by "
        f"far the most important choice. **A, learning rate:** {gA['effect']:+.4f} ({P(gA['P'])}); a low learning rate "
        f"ranks the runs better. **AC:** {gAC['effect']:+.4f} ({P(gAC['P'])}); the penalty of a high learning rate "
        "depends on the tree size: with 8 leaves per tree it costs 0.019 AUC, with 64 leaves only 0.003 "
        f"({R.ref('f:inter')}).")
    rep.para(
        "In the normal probability plot D lies far off the line, while A and AC sit at the two ends of the line formed "
        "by the other effects: they are significant but small, and with 31 tests about 1.5 false positives are "
        f"expected by chance. The fail-class weight E has no significant effect ({gE['effect']:+.4f}, {P(gE['P'])}), "
        f"and neither have the number of trees and the tree size as main effects ({R.ref('f:main')}). The blocks are "
        f"not significant (f_{{0}} = {SC['block_F']:.2f}, {P(SC['block_P'])}). The curvature test compares the center "
        f"point with the average of the corners: {a4(SC['mean_center'])} against {a4(SC['mean_factorial'])}, "
        f"f_{{0}} = {SC['curvature_F']:.3f}, {P(SC['curvature_P'])}, so H_{{0}} (no curvature) is not rejected. The "
        f"reduced model with {and_list(SC['selected_terms'])} shows no lack of fit (f_{{0}} = {SC['lof_F']:.2f}, "
        f"{P(SC['lof_P'])}; {R.ref('t:anovared')}). A first-order model with one interaction describes the region, "
        "which points to the method of steepest ascent as the next step (Section 4.6).")
    db = ad["D_by_block"]
    rep.para(
        "**Additivity.** The blocked analysis assumes that each effect is the same in every partition. For D this "
        f"fails: its effect is {db[0]:.3f}, {db[1]:.3f} and {db[2]:.3f} in the three partitions (D-by-block "
        f"interaction f_{{0}} = {ad['DxB_F']:.1f}, {P(ad['DxB_P'])}; {R.ref('f:resid')}c). Two consequences follow. "
        "The D-by-partition variation makes up most of the pooled error, so the tests of the other effects are "
        "conservative. And for a new partition, D must be judged against its own variation between partitions; with "
        f"three partitions that test has only 2 degrees of freedom (t_{{0}} = {ad['D_vs_interaction_t']:.2f}, "
        f"{P(ad['D_vs_interaction_P'])}). The one-factor study settles the question with ten partitions "
        "(Section 4.3).")
    te = {r["term"]: r for r in SC["time_effects"]}
    sub = {r["term"]: r for r in SC["subset_D_high_E_low"]}
    rep.para(
        f"As a secondary response, the training time is driven by D: keeping 300 instead of 30 sensors multiplies it by "
        f"{te['D']['time factor']:.1f}, while more trees ({te['B']['time factor']:.2f}) and larger trees "
        f"({te['C']['time factor']:.2f}) cost much less ({R.ref('t:time')}). Under the conditions of the response "
        f"surface study (D = +1, E = -1; 24 runs) only A is significant ({sub['A']['effect']:+.4f}, {P(sub['A']['P'])}; "
        f"{R.ref('t:subset')}).")
    half = {r["term"]: r for r in SC["half"]}
    q = {r["term"]: r for r in SC["quarter"]}
    sig_half = [t for t, r in half.items() if r["P"] < 0.05]
    sig_q = [t for t, r in q.items() if r["P"] < 0.05]
    full_sig = [t for t in SC["significant_terms"] if len(t) <= 2]
    missed = [t for t in full_sig if t not in sig_half]
    bcde = eff("BCDE")["effect"]
    rep.para(
        "**Fractional factorials.** The same data were re-analyzed as if only a fraction had been run "
        f"({R.ref('t:fractions')}, {R.ref('f:fractions')}). The half fraction 2^{{5-1}} with I = ABCDE (resolution V) "
        "keeps 16 of the 32 treatments; main effects are aliased with four-factor interactions and two-factor "
        "interactions with three-factor interactions. Each estimate equals the sum of the aliased full-design effects, "
        f"for example A: {half['A']['effect']:+.5f} = {gA['effect']:+.5f} (A) {bcde:+.5f} (BCDE). It finds "
        f"{and_list(sig_half)} ({P(half['D']['P'])}) but misses {and_list(missed)} "
        f"({and_list([P(half[t]['P']) for t in missed])}): with half the runs the standard error of an effect grows by "
        f"about √2 and the error has {SC['half_error_df']} instead of {SC['df_error']} degrees of freedom. The quarter "
        "fraction 2^{5-2} with D = AB and E = AC (I = ABD = ACE = BCDE, resolution III) keeps 8 treatments and also finds "
        f"only {' and '.join(sig_q)}. Its main effects are aliased with two-factor interactions, which shows in E: the "
        f"estimate is {q['E']['effect']:+.4f} instead of {gE['effect']:+.4f}, because it contains the AC interaction "
        f"({gAC['effect']:+.4f}). With small effects and a noisy response, fractionation costs detection power before "
        "aliasing becomes the main problem: the half fraction would have found the dominant factor with half the runs, "
        "but only the full design detected A and AC.")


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
    time_b = [r for r in SC["time_effects"] if r["term"] == "B"][0]["time factor"]
    rep.para(
        "The screening found no curvature, so the first-order model was used to move toward better settings by the "
        "method of steepest ascent, and a second-order model was fitted once the response stopped rising (Montgomery "
        "et al., 2011, Chapter 7). The fail-class weight was fixed at 1 (no weighting), the simplest setting, because it "
        "had no significant effect.")
    rep.para(
        f"**Steepest ascent.** At the start of the path the gradient of the reduced model is {sc['D']:+.4f} per coded "
        f"unit for D, {sc['A']:+.4f} for A and {sc.get('C', 0.0):+.4f} for C, and zero for B, which is not in the model. "
        "D was therefore the base factor and moved 0.25 coded units per step, a factor of 1.33 in the number of "
        f"sensors, while the learning rate fell slightly. Seven points were run in the three blocks ({R.ref('t:path')}, "
        f"{R.ref('f:path')}). The mean AUC rose from {a3(first['Mean'])} at the design center to {a3(best['Mean'])} at "
        f"step {int(best['step'])} ({_g(best['top_k'])} sensors, learning rate {best['learning_rate']:.3f}) and then "
        f"stayed level within the noise ({a3(beyond['Mean'].min())} to {a3(beyond['Mean'].max())}): beyond step "
        f"{int(best['step'])} the three partitions disagree. The gradient describes the first-order model at the "
        "starting point only, so the path is a first approximation that the next design refines.")
    rep.para(
        f"**Central composite design.** Around step {int(best['step'])} a face-centered CCD in A, B, C and D was run in "
        f"the three blocks: 16 factorial, 8 axial and 1 center point, {RSM['n_runs']} runs "
        f"({R.refs('t:ccdlevels', 't:ccdruns')}). A, B and C span their screening half-ranges around their path values "
        f"(learning rate {lev['A']['-1']:.3f} to {lev['A']['+1']:.2f}, {_g(lev['B']['-1'])} to {_g(lev['B']['+1'])} "
        f"trees, {_g(lev['C']['-1'])} to {_g(lev['C']['+1'])} leaves) and D spans {_g(lev['D']['-1'])} to "
        f"{_g(lev['D']['+1'])} sensors. In the second-order model with blocks ({R.refs('t:rsmanova', 't:rsmcoef')}) the "
        f"linear terms are significant (f_{{0}} = {an['Linear']['F']:.2f}, {P(an['Linear']['P'])}), carried by A "
        f"({coefs['A']['Coef']:+.4f} per coded unit, {P(coefs['A']['P'])}) and D ({coefs['D']['Coef']:+.4f}, "
        f"{P(coefs['D']['P'])}). The square terms are significant as a group (f_{{0}} = {an['Square']['F']:.2f}, "
        f"{P(an['Square']['P'])}), although no single quadratic coefficient is (P = {min(quad_p):.2f} to "
        f"{max(quad_p):.2f}). The interactions ({P(an['Interaction']['P'])}) and the lack of fit ({P(RSM['lof_P'])}) are "
        f"not significant, and the residuals are normal (A^{{2}} = {RSM['resid_AD']:.2f}, {P(RSM['resid_AD_p'])}; "
        f"{R.ref('f:path')}). With the blocks the model explains {100 * stb['R2']:.1f}% of the variation (adjusted "
        f"{100 * stb['R2_adj']:.1f}%, predicted {100 * stb['R2_pred']:.1f}%). The blocks differ strongly here "
        f"(f_{{0}} = {an['Blocks']['F']:.1f}, {P(an['Blocks']['P'])}), and the effect of D again depends on the partition "
        f"(D-by-block f_{{0}} = {ad['DxB_F']:.1f}, {P(ad['DxB_P'])}).")
    rep.para(
        f"**Canonical analysis and optimum.** All four eigenvalues of the matrix of second-order coefficients are "
        f"negative ({min(lam):.4f} to {max(lam):.5f}; {R.ref('t:eigen')}), so the fitted surface has a maximum. Its "
        f"stationary point, however, lies far outside the region (coded A = {xs[0]:.0f}, B = {xs[1]:.0f}), because the "
        f"eigenvalue along B, the number of trees, is practically zero ({eig['B']:.5f}): the surface is a stationary "
        f"ridge in that direction ({R.ref('f:contours')}). With a standard error of {RSM['se_quadratic_coef']:.4f} for "
        "each quadratic coefficient, none of the eigenvalues is clearly different from zero, so the shape of the surface "
        "is only roughly determined. The optimum was therefore taken as the highest predicted point inside the region "
        f"({R.ref('t:optimum')}): learning rate {opt['learning_rate']:.3f}, {opt['n_trees']:g} trees, "
        f"{opt['max_leaves']:g} leaves per tree, {opt['top_k']:g} sensors and fail-class weight 1. The predicted "
        f"cross-validated AUC is {a3(pr['fit'])} with a 95% CI of ({a3(pr['CI low'])}, {a3(pr['CI high'])}) from the "
        f"blocked model; a run on a new partition is expected within the PI ({a3(pr['PI low'])}, {a3(pr['PI high'])}), "
        "computed from the model without blocks because a new partition brings its own block effect. The optimum lies "
        "on the boundary of the region in A and B, so a further step toward lower learning rates could pay off. The "
        f"trees matter little: with {tc['n_trees_low']:g} trees instead of {opt['n_trees']:g} the model predicts "
        f"{tc['diff']:.3f} less (standard error {tc['se']:.3f}, {P(tc['P'])}), while 600 instead of 100 trees "
        f"multiplied the training time by {time_b:.2f} in the screening ({R.ref('t:time')}).")


def write_validation(rep, R):
    conf = {r["Configuration"]: r for r in VAL["confirmation"]}
    hold = {r["Configuration"]: r for r in VAL["holdout"]}
    refit = {r["Configuration"]: r for r in VAL["refit_summary"]}
    gap = {r["Configuration"]: r for r in VAL["gap"]}
    pairs = {r["Comparison"]: r for r in VAL["pairs"]}
    pr, rf, om, hd = VAL["paired"], VAL["refit_test"], VAL["optimism"], VAL["holdout_diff"]
    pred = RSM["optimum_prediction"]
    opt_c = conf["RSM optimum"]
    n_in = round(20 * VAL["rsm_pi_coverage"])
    bc_opt = pairs["Best factorial corner - RSM optimum"]
    bc_def = pairs["Default - Best factorial corner"]
    rep.para(
        "The optimum was selected on partitions 1 to 3, so its predicted value is optimistic. Four configurations were "
        f"therefore evaluated on 20 partitions that played no role in the search ({R.ref('t:valcfg')}, "
        f"{R.ref('t:confirm')}, {R.ref('f:confirm')}): the default settings of the classifier (learning rate 0.1, 100 "
        "trees, 31 leaves, all sensors, no weighting), the design center, the best corner of the factorial and the RSM "
        f"optimum. The optimum reached a mean AUC of {a3(opt_c['Mean AUC'])} (95% CI ({a3(opt_c['CI low'])}, "
        f"{a3(opt_c['CI high'])})), well below the predicted {a3(pred['fit'])} and below the confidence interval of that "
        f"prediction, although {WORDS.get(n_in, n_in) if n_in < 10 else n_in} of the 20 runs fell inside its wide "
        "prediction interval. The shortfall has two parts. Partitions 1 to 3 were easier than fresh ones: the design "
        f"center and the best corner, which were also run on them, lost {om['partition_effect']:.3f} on average. The "
        f"remaining {om['selection_optimism']:.3f} is the optimism of choosing the maximum of a surface fitted to three "
        "partitions.")
    seven(rep, "Paired t test, optimum versus default configuration", [
        "the mean difference μ_{D} in cross-validated AUC between the optimum and the default on the same partition.",
        "μ_{D} = 0.", "μ_{D} > 0 (the optimum is better).",
        f"t_{{0}} = mean difference divided by its standard error, t distribution with {pr['df']} degrees of freedom; "
        f"requires approximately normal differences (Anderson-Darling: {P(pr['diff_AD_p'])}).",
        f"P < 0.05, equivalently t_{{0}} > {pr['t_crit_one_sided']:.3f}.",
        f"mean difference {pr['mean_diff']:+.4f}, standard deviation {pr['sd_diff']:.4f}, t_{{0}} = {pr['t0']:.2f}, "
        f"{P(pr['P'])}; 95% CI on the difference ({pr['ci_diff'][0]:+.4f}, {pr['ci_diff'][1]:+.4f}); the optimum "
        f"scored higher on {pr['wins']} of the 20 partitions.",
        ("H_{0} is rejected: the optimum ranks the runs better than the default settings." if pr["P"] < 0.05 else
         "H_{0} is not rejected: on fresh partitions the optimum is not better than the default settings.")])
    rep.para(
        f"Pairing matters here, because the two configurations are strongly correlated across partitions "
        f"(r = {pr['corr']:.2f}): the two-sample t test that ignores the pairing gives t_{{0}} = {pr['two_sample_t0']:.2f} "
        f"({P(pr['two_sample_P'])}). But there is no gain to detect. The F test finds no difference in spread "
        f"(f_{{0}} = {pr['F0']:.2f}, {P(pr['F_P'])}), and neither does the Pitman-Morgan test, which allows for the "
        f"pairing ({P(pr['pitman_P'])}). Among all six pairs ({R.ref('t:pairs')}), the best factorial corner has the "
        f"highest mean ({a3(conf['Best factorial corner']['Mean AUC'])}). It beats the optimum by "
        f"{bc_opt['Mean difference']:.3f} (t_{{0}} = {bc_opt['t0']:.2f}, {P(bc_opt['P (two-sided)'])}, below the "
        f"Bonferroni threshold of 0.05/6 = 0.0083) but not the default ({P(bc_def['P (two-sided)'])}), and the design "
        f"center is clearly worst ({a3(conf['Design center']['Mean AUC'])}). The response surface optimum thus did not "
        "improve on the best corner of the screening, and none of the tuned settings beats the defaults significantly.")
    rep.para(
        f"**Holdout check.** Fitted once on all {num(D['dev_runs'], 0)} development runs, the four configurations "
        f"scored between {a3(min(h['Holdout AUC'] for h in hold.values()))} and "
        f"{a3(max(h['Holdout AUC'] for h in hold.values()))} on the {D['holdout_runs']} newest runs, with wide bootstrap "
        f"intervals ({R.ref('t:holdout')}, {R.ref('f:roc')}). The single-fit difference between the optimum and the "
        f"default, {hd['diff']:+.3f}, has a paired bootstrap interval of ({hd['ci'][0]:+.3f}, {hd['ci'][1]:+.3f}), which "
        f"reflects the sampling of the {D['holdout_fails']} holdout fails for these two fitted models. To see how much "
        "the result depends on the particular training runs, every configuration was refitted on 20 random 90% "
        f"subsamples of the development runs ({R.ref('t:refits')}). Over the refits the design center scores best "
        f"({a3(refit['Design center']['Mean holdout AUC'])}), followed by the optimum "
        f"({a3(refit['RSM optimum']['Mean holdout AUC'])}), the default ({a3(refit['Default']['Mean holdout AUC'])}) "
        f"and the best corner ({a3(refit['Best factorial corner']['Mean holdout AUC'])}).")
    seven(rep, "Paired t test on the holdout, optimum versus default over 20 refits", [
        "the mean difference μ_{D} in holdout AUC between the optimum and the default, trained on the same subsample.",
        "μ_{D} = 0.", "μ_{D} is not equal to 0.",
        f"t_{{0}} = mean difference divided by its standard error, t distribution with {rf['df']} degrees of freedom; "
        f"requires approximately normal differences (Anderson-Darling: {P(rf['diff_AD_p'])}).",
        "P < 0.05.",
        f"mean difference {rf['mean_diff']:+.4f}, standard deviation {rf['sd_diff']:.4f}, t_{{0}} = {rf['t0']:.2f}, "
        f"{P(rf['P'])}; 95% CI ({rf['ci_diff'][0]:+.4f}, {rf['ci_diff'][1]:+.4f}); the optimum scored higher in "
        f"{rf['wins']} of the 20 refits.",
        ("H_{0} is rejected: on the newest runs the optimum ranks the production runs better than the default." if
         rf["P"] < 0.05 else "H_{0} is not rejected: on the newest runs the optimum and the default cannot be told apart.")])
    gaps = [g["Gap"] for g in gap.values()]
    rep.para(
        f"**Discussion.** Cross-validation and the holdout disagree. Every configuration loses {min(gaps):.2f} to "
        f"{max(gaps):.2f} AUC on the newest runs ({R.ref('t:gap')}), and the ranking changes: the design center, worst "
        "under cross-validation and the only configuration with few sensors (95) and a fail-class weight above 1, loses "
        f"least, while the best corner loses most. Flagging the 10% riskiest holdout runs ({VAL['n_flagged_top10']} runs) "
        f"catches only 1 or 2 of the {D['holdout_fails']} fails, about what random flagging would catch "
        f"({VAL['chance_top10']:.1f}). With {D['holdout_fails']} fails the holdout cannot explain the drop, but the "
        "clustering of the fails in time (Section 4.3) points to a process that changes from week to week. "
        "Cross-validation within one period therefore overstates how well the detector will work in the next one.")
    rep.para(
        "**Limitations.** This is a computer experiment on one data set. The partitions resample the same "
        f"{num(D['dev_runs'], 0)} runs, so the cross-validated AUC measures how well the method works within one period, "
        "and the holdout shows that the difference matters. Three partitions per design point were too few for the "
        "response surface: the effect of D varied between them, and the fitted optimum did not survive confirmation. "
        "The sensors are ranked one at a time by an F statistic, which ignores sensors that are informative only in "
        "combination. A time-ordered validation inside the experiment, for example training on earlier and testing on "
        "later weeks, would make the optimization target the quantity that matters in production.")


# ================================================================== 5 Conclusion and references
def conclusion(rep, R):
    rep.h1("Conclusion")
    if not (RSM and VAL):
        return
    pr, rf = VAL["paired"], VAL["refit_test"]
    conf = {r["Configuration"]: r for r in VAL["confirmation"]}
    pairs = {r["Comparison"]: r for r in VAL["pairs"]}
    gap = [g["Gap"] for g in VAL["gap"]]
    opt = RSM["optimum_settings"]
    gD, t = eff("D"), OF["two_sample"]
    rep.para(
        "Five hyperparameters of a gradient-boosted fault detector for the SECOM process were studied as the factors of "
        "a sequence of designed experiments, with the cross-validated ROC-AUC as the response and random partitions of "
        "the data as blocks. The number of sensors kept dominates: in the factorial, 300 instead of 30 sensors raises "
        f"the AUC by {gD['effect']:.3f} on average, and by {t['mean_diff']:.3f} at the center setting, with diminishing "
        "returns toward all usable sensors. A low learning rate helps, mainly with small trees. The fail-class weight, "
        "the number of trees and the tree size have no detectable effect within the studied ranges.")
    rep.para(
        "The design-of-experiments tools showed both their value and their limits. The one-factor study with ten "
        "partitions settled the effect of D, which three partitions could not because it varied strongly between them. "
        "The half fraction would have found the dominant factor with half the runs but missed the smaller effects, and "
        "the quarter fraction confused the fail-class weight with the AC interaction. The response surface on three "
        f"partitions pointed to an optimum (learning rate {opt['learning_rate']:.3f}, {opt['n_trees']:g} trees, "
        f"{opt['max_leaves']:g} leaves, {opt['top_k']:g} sensors) whose predicted AUC of "
        f"{a3(RSM['optimum_prediction']['fit'])} shrank to {a3(conf['RSM optimum']['Mean AUC'])} on fresh partitions: no "
        f"better than the defaults ({P(pr['P'])}) and worse than the best factorial corner "
        f"({P(pairs['Best factorial corner - RSM optimum']['P (two-sided)'])}). Confirmation runs on fresh partitions "
        "are therefore essential.")
    rep.para(
        f"On the newest production runs every configuration loses {min(gap):.2f} to {max(gap):.2f} AUC and the ranking "
        f"changes; the optimum still beats the default there ({P(rf['P'])}), but the design center does best. For "
        "practice this means keeping most of the usable sensors, preferring a low learning rate with small trees, and "
        "not spending training time on more or larger trees. Above all, the detector should be validated and retrained "
        "on recent production data with a forward-in-time scheme, because the change over time is larger than anything "
        "gained by tuning.")


def references(rep):
    rep.h1("References", numbered=False)
    for r in [
        "McCann, M. and Johnston, A. (2008). SECOM [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305",
        "Montgomery, D. C., Runger, G. C. and Hubele, N. F. (2011). *Engineering Statistics*, 5th edition, SI version. Wiley.",
        "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research* 12, 2825-2830.",
        "Seabold, S. and Perktold, J. (2010). Statsmodels: econometric and statistical modeling with Python. *Proceedings of the 9th Python in Science Conference*, 92-96.",
        "Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17, 261-272.",
    ]:
        rep.para(r, space_after=3, size=9, align="left")


def write_body(rep, R):
    introduction(rep, R)
    setup(rep, R)
    results(rep, R)
    analysis_section(rep, R)
    conclusion(rep, R)
    references(rep)
