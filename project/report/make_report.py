"""Build the project report once from the notebook results.

Run from the repository root with the project environment:
    .venv/bin/python project/report/make_report.py
It writes report/secom-doe-report.docx (from here on edited in Word) and a PDF preview
report/secom-doe-report.pdf. Every number comes from results/summary.json and every
figure from results/figures/, both written by the notebooks in project/notebooks.
"""
import json
import os
from pathlib import Path

import pandas as pd

from docx_tools import Report, export_pdf

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = Path(os.environ.get("SECOM_RESULTS", PROJECT / "results"))     # override only for test builds
OUT = Path(os.environ.get("SECOM_REPORT", HERE / "secom-doe-report.docx"))
TEMPLATE = PROJECT / "examples" / "03_statapult-mm-launch-factorial.docx"
S = json.loads((RESULTS / "summary.json").read_text())
FIG, TAB = RESULTS / "figures", RESULTS / "tables"
D, NO, FA, SE, OP = S["data"], S["noise"], S["factorial"], S["sensors"], S["optimum"]
ALPHA = 0.05


# ------------------------------------------------------------------ formatting helpers
def a3(x):
    """AUC, effects and differences with three decimals."""
    return f"{x:.3f}"


def pv(p):
    return "P < 0.001" if p < 0.001 else f"P = {p:.3f}"


def pcell(p):
    return "" if pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def n(x):
    return f"{x:,}"


def ci(lo_hi, digits=3):
    return f"{lo_hi[0]:.{digits}f} to {lo_hi[1]:.{digits}f}"


def and_list(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def normality(p, what="residuals"):
    """Plain wording of an Anderson-Darling normality check."""
    if p >= ALPHA:
        return f"the {what} look normal (Anderson-Darling {pv(p)})"
    return (f"the {what} are somewhat skewed (Anderson-Darling {pv(p)}), as the scores in section 4.1; the F and t "
            "tests are fairly robust to this")


def table_csv(name):
    return pd.read_csv(TAB / f"{name}.csv")


NAMES = {"A": "learning rate", "B": "number of trees", "C": "max leaves per tree", "D": "sensors kept", "E": "fail-class weight"}
LESS = {"A": "a smaller learning rate", "B": "fewer trees", "C": "smaller trees", "D": "fewer sensors", "E": "a smaller fail-class weight"}
MORE = {"A": "a larger learning rate", "B": "more trees", "C": "larger trees", "D": "more sensors", "E": "a larger fail-class weight"}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def build():
    r = Report(TEMPLATE)
    r.cover("Design & Analysis of Experimentation:\nFactorial and RSM study of a\nmachine-learning wafer-fault detector",
            "December 2026", "Sulaiman Malik and Julianne Khademian", "Academic year 2026-2027")
    r.contents()
    introduction(r)
    setup(r)
    results(r)
    analysis(r)
    conclusion(r)
    references(r)
    r.save(OUT, "Factorial and RSM study of a machine-learning wafer-fault detector", "Sulaiman Malik, Julianne Khademian")
    export_pdf(OUT, OUT.with_suffix(".pdf"))
    print("wrote", OUT, "and", OUT.with_suffix(".pdf"))


def nxt(r, kind="Figure"):
    return r.n[kind] + 1


# ------------------------------------------------------------------ 1 introduction
def introduction(r):
    r.heading("Introduction")
    r.para("In a chip factory every wafer run passes through hundreds of process steps, and sensors record what "
           "happens along the way. Only a few runs fail the final line test, but each failure is expensive. A "
           "machine-learning model can learn from past runs which sensor patterns come before a failure, so that "
           "risky runs can be flagged early.")
    r.para("Such a model has settings that must be chosen before it is trained, called hyperparameters: for example "
           "how fast it learns and how many sensors it looks at. They are normally tuned by trying many combinations "
           "and keeping the one with the best score. Tuning is therefore an experiment: each combination is a "
           "treatment and its score is the response, which makes it a natural subject for the methods of this course.")
    r.para("The objective of this project is to find out which of five hyperparameters of a gradient-boosting model "
           "change its ability to detect failing runs, to find the best combination of the important ones with a "
           "response surface, and to check whether the tuned model is really better than the untuned default, first on "
           "fresh splits of the training data and then on the newest production runs. Section 2 describes the data, "
           "the model and how a setting is scored, section 3 gives the results and section 4 the statistical analysis.")


# ------------------------------------------------------------------ 2 experimental set-up
def setup(r):
    r.heading("Experimental set-up")
    r.heading("Data", 2)
    r.para(f"We use the public SECOM data set (McCann and Johnston, 2008): {n(D['runs'])} production runs from a "
           f"semiconductor factory, each with {D['sensors']} anonymized sensor readings, the result of the line test "
           f"({D['fails']} fails, {D['fail_pct']:.1f}%) and the date and time of that test. In the CSV version we received, "
           f"the day and the month of {D['stamps_changed']} time stamps were swapped. We repaired them and checked them "
           f"against the original UCI file, with which all {n(D['runs'])} agree. The organized data set is delivered "
           "with the report as secom-organized.zip.")
    r.para(f"The runs are split by time, as the model would be used in the factory: trained on the past and applied "
           f"to the future. The development runs (19 July to 2 October 2008: {n(D['dev_runs'])} runs, {D['dev_fails']} "
           f"fails) are used in every experiment. The test runs (3 to 17 October: {D['test_runs']} runs, "
           f"{D['test_fails']} fails) are used only once, at the very end.")

    r.heading("The model and how a setting is scored", 2)
    r.para("The model is gradient boosting (HistGradientBoostingClassifier from scikit-learn; Pedregosa et al., 2011). It adds small decision "
           "trees one after the other, each tree correcting part of the errors of the trees before it, and gives every "
           "run a risk score. Before the trees, three preparation steps are learned from the training runs: sensors "
           "that are missing in more than half of the runs or never change are dropped, missing readings are filled "
           "in with the median, and only the *k* sensors that best separate passes from fails are kept (ranked by the "
           "one-way ANOVA F statistic).")
    r.para(f"A setting is scored with 5-fold cross-validation (Figure {nxt(r)}). The {D['dev_days']} production days of "
           "the development data are dealt at random into 5 folds of about 250 runs with a similar number of fails, and "
           "all runs of one day stay in the same fold. The model is trained on 4 folds and validated on the fifth, until "
           "every fold has been the validation fold once. The preparation steps are learned from the training folds "
           "only, so nothing about the validation fold leaks into the model. Keeping days together matters because "
           "fails come in bursts: a model validated on a day it has also seen in training looks better than it is.")
    r.figure(FIG / "f00_scoring-scheme.png", "How one run is scored: the newest runs are locked away as the test set; "
             "the development runs are divided into 5 folds of whole production days, and the score of the run is the "
             "mean ROC-AUC of the 5 validation folds.", width_cm=15)
    r.para("The quality of the risk scores is measured with the ROC-AUC: the probability that a randomly chosen failed "
           "run gets a higher score than a randomly chosen passed run (0.5 is guessing, 1 is perfect). One run of an "
           "experiment is one setting on one split of the data into folds (not to be confused with the production runs "
           "in the data), and its response is the mean ROC-AUC of the "
           "5 validation folds. The model itself has no randomness, so the split is the only source of variation "
           "between repeated runs: repeating a setting on several splits gives the replicates, and when all settings "
           "of an experiment use the same splits, the splits are blocks. A repeat re-divides the same development "
           "runs, so the tests in section 4 tell whether a difference is reliable on these runs; only the test runs "
           "tell how a model does on new production days.")

    r.heading("Variables", 2)
    lv = FA_LEVELS
    r.table([
        ["Role", "Variable", "Levels and meaning"],
        ["Response", "ROC-AUC", "Mean ROC-AUC over the 5 validation folds of one split"],
        ["Factor A", "Learning rate", f"{lv['A'][0]:g} and {lv['A'][2]:g} (center {lv['A'][1]:.3f}): how much of each new tree's correction is used"],
        ["Factor B", "Number of trees", f"{lv['B'][0]:g} and {lv['B'][2]:g} (center {lv['B'][1]:g}): how many correction steps"],
        ["Factor C", "Max leaves per tree", f"{lv['C'][0]:g} and {lv['C'][2]:g} (center {lv['C'][1]:g}): upper limit on the size of one tree"],
        ["Factor D", "Sensors kept (*k*)", f"{lv['D'][0]:g} and {lv['D'][2]:g} (center {lv['D'][1]:g}) of the {D['usable_dev']} usable sensors"],
        ["Factor E", "Fail-class weight", f"{lv['E'][0]:g} and {lv['E'][2]:g} (center {lv['E'][1]:.2f}): how many times a failed run counts in training"],
        ["Block", "Split", "One random division of the development days into 5 folds, set by its seed"],
        ["Fixed", "Other settings", "At least 20 training runs per leaf, no early stopping, the rest at the library defaults"],
    ], "Variables of the study. The factor levels are coded -1 and +1 on a log scale, so the center is the geometric "
       "mean of the two levels.", widths_cm=[2.0, 3.3, 10.7])
    r.para("Changes from the proposal: max leaves per tree has the levels 8 and 32 instead of 8 and 64, because every leaf "
           "must hold at least 20 of the about 1,000 training runs, so a tree can never have more than about 50 leaves and a "
           "limit of 64 would never be reached; the random data splits keep whole production days together, and the test "
           "runs start at a day boundary; and the statistics were done in Python (statsmodels and SciPy) instead of "
           "Minitab or R.")

    r.heading("Experiments", 2)
    r.table([
        ["", "Experiment", "Design", "Runs", "Analysis (section)"],
        ["E1", "Noise check", "Center setting on 100 splits", "100", "Probability plots (4.1)"],
        ["E2", "Screening", "2^{5} factorial plus center point, the same 3 splits as blocks", "99", "Effects, ANOVA, half fraction (4.2)"],
        ["E3", "Sensors kept", "6 levels, 10 runs each, every run on its own split", "60", "Box plots, ANOVA, t test, regression (4.3, 4.4)"],
        ["E4", "Response surface", "Path of steepest ascent (5 points, 3 splits), then a 3 x 3 face-centered design in A and B on 8 new splits as blocks", "15 + 72", "Second-order model, optimum (4.5)"],
        ["E5", "Confirmation and test", "Tuned and default on 20 new splits, then once on the test runs", "40 + 2", "Paired t test, test AUC (4.6)"],
    ], "The five experiments. Each experiment has its own new splits.", widths_cm=[0.8, 2.8, 5.8, 1.3, 5.3], right=[3])
    r.para("All hypothesis tests follow the seven-step procedure of the textbook (Montgomery, Runger and Hubele) with a significance level of 0.05; it "
           "is written out in full for the one-way ANOVA (section 4.3) and the paired t test (section 4.6). The "
           "conditions of each method (independence, normality, equal variances) are checked where it is used.")


FA_LEVELS = {}   # factor: (low, center, high), read from the table written by notebook 03


# ------------------------------------------------------------------ 3 results
def results(r):
    r.heading("Results")
    best = FA["best"]
    r.para(f"Table {nxt(r, 'Table')} summarizes the ROC-AUC measured in the five experiments. The center setting scored "
           f"{a3(NO['mean'])} on average over 100 splits, with a standard deviation of {a3(NO['sd'])}: this is how much "
           "the score of one run moves only because the development runs are divided into folds differently. In the "
           f"screening factorial the best corner, with a learning rate of {best['Learning rate']:g}, {best['Number of trees']} "
           f"trees, at most {best['Max leaves per tree']} leaves, {best['Sensors kept']} sensors and a weight of "
           f"{best['Fail-class weight']:g}, scored {a3(FA['best_auc'])} on average, and the worst corner {a3(FA['worst_auc'])}. "
           f"In E3 the mean AUC rose from {a3(SE['means'][0])} with 10 sensors to {a3(max(SE['means']))} with "
           f"{SE['levels'][SE['means'].index(max(SE['means']))]} sensors. The tuned setting of "
           f"the response surface scored {a3(OP['tuned_mean'])} on 20 new splits, against {a3(OP['default_mean'])} for "
           f"the untuned default. On the test runs the two scored {a3(OP['test']['tuned']['auc'])} and "
           f"{a3(OP['test']['default']['auc'])}.")
    c = OP["confirm_auc"]
    rows = [["Experiment", "Settings", "Runs", "Mean AUC", "SD", "Lowest", "Highest"],
            ["E1 Noise check", "Center setting", "100", a3(NO["mean"]), a3(NO["sd"]), a3(NO["min"]), a3(NO["max"])],
            ["E2 Screening", "32 corners and center", "99", a3(FA["auc_mean"]), a3(FA["auc_sd"]), a3(FA["auc_min"]), a3(FA["auc_max"])],
            ["E3 Sensors kept", "10 to 320 sensors", "60", a3(SE["auc_mean"]), a3(SE["auc_sd"]), a3(SE["auc_min"]), a3(SE["auc_max"])],
            ["E4 Response surface", "9 grid points", "72", a3(OP["rsm_auc"]["mean"]), a3(OP["rsm_auc"]["sd"]), a3(OP["rsm_auc"]["min"]), a3(OP["rsm_auc"]["max"])],
            ["E5 Confirmation", "Tuned setting", "20", a3(c["tuned"]["mean"]), a3(c["tuned"]["sd"]), a3(c["tuned"]["min"]), a3(c["tuned"]["max"])],
            ["", "Default setting", "20", a3(c["default"]["mean"]), a3(c["default"]["sd"]), a3(c["default"]["min"]), a3(c["default"]["max"])],
            ["E5 Test runs", "Tuned / default", "1 / 1", f"{a3(OP['test']['tuned']['auc'])} / {a3(OP['test']['default']['auc'])}", "", "", ""]]
    r.table(rows, "ROC-AUC of the runs of each experiment (development runs, except the last row).",
            widths_cm=[3.3, 3.6, 1.3, 2.5, 1.5, 1.6, 1.6], right=[2, 3, 4, 5, 6])


# ------------------------------------------------------------------ 4 analysis
def analysis(r):
    r.heading("Statistical analysis and discussion")
    probability_plots(r)
    factorial(r)
    one_factor(r)
    regression(r)
    response_surface(r)
    confirmation(r)


def probability_plots(r):
    r.heading("Probability plots of the run scores", 2)
    ad, adp = NO["ad"], NO["ad_p"]
    spread = 100 * NO["sd"] / NO["mean"]
    intro = (f"The 100 run scores of experiment E1 are our large data set. Figure {nxt(r)} shows them in normal, "
             "lognormal and Weibull probability plots (textbook chapter 3, plotting positions (*j* - 0.5)/*n*), each "
             "with the Anderson-Darling statistic AD and the P-value for the null hypothesis that the scores follow that "
             "distribution. ")
    if adp["normal"] >= ALPHA:
        weib = "is rejected" if adp["Weibull"] < ALPHA else "is not rejected either"
        body = (f"The normal plot is close to a straight line (AD = {ad['normal']:.2f}, {pv(adp['normal'])}) and so is the "
                f"lognormal plot ({pv(adp['lognormal'])}). Because the scores vary by only about {spread:.0f}% around "
                "their mean, these two distributions are practically the same here. The two-parameter Weibull "
                f"{weib} ({pv(adp['Weibull'])}). We therefore treat the run scores as normal, which the t and F tests "
                "below assume.")
    else:
        body = (f"The normal and the lognormal plot bend at the low end, where a few splits gave clearly lower scores "
                f"(down to {a3(NO['min'])}), and the test rejects both (normal AD = {ad['normal']:.2f}, "
                f"{pv(adp['normal'])}; lognormal {pv(adp['lognormal'])}). The two-parameter Weibull, which has a longer "
                f"tail toward low values, fits (AD = {ad['Weibull']:.2f}, {pv(adp['Weibull'])}). So some splits are "
                "harder than others: they happen to put difficult production days together in one validation fold. "
                "This matters less for the analysis than it may seem. In the blocked experiments every setting is "
                "scored on the same splits, so a hard split lowers all settings alike and is removed as a block effect; "
                "and t and F tests on means are fairly robust to a mild skew like this one. We check the residuals of "
                "every model.")
    r.para(intro + body)
    r.figure(FIG / "f01_probability-plots.png", f"Normal, lognormal and Weibull probability plots of the 100 run scores of "
             f"the center setting (E1), with the fitted distribution as a line and the Anderson-Darling test in each panel.")


def factorial(r):
    r.heading("Full and fractional factorial design", 2)
    eff, p = FA["effects"], FA["p"]
    important = FA["important"]
    big = [t for t in eff if abs(eff[t]) >= FA["practical"]]
    r.para("The screening experiment E2 tests all 32 combinations of the low and high levels of the five factors plus "
           "the center point, each on the same three splits (99 runs). An effect is the change in mean AUC when a factor "
           "goes from its low to its high level, averaged over the other factors; an interaction such as AC means that "
           f"the effect of A depends on the level of C (textbook chapter 7). Figure {nxt(r)} shows the 31 effects in a "
           "normal probability plot: effects that are only noise fall near the dashed line, real effects lie far from it.")
    r.figure(FIG / "f02_effects-normal-plot.png", "Normal probability plot of the 31 effects of the 2^{5} factorial. The "
             "dashed line is where pure noise would fall; the shaded band marks effects smaller than 0.01 AUC.", width_cm=11.5)
    parts = []
    for t in sorted(big, key=lambda t: -abs(eff[t])):
        if len(t) == 1:
            lo, hi = FA_LEVELS[t][0], FA_LEVELS[t][2]
            parts.append(f"the {NAMES[t]} ({t}: from {lo:g} to {hi:g}, {eff[t]:+.3f})")
        else:
            parts.append(f"the interaction {t} ({eff[t]:+.3f})")
    r.para(f"{WORDS.get(len(big), str(len(big))).capitalize()} effects are at least 0.01 AUC, the smallest size we decided in advance to call important (outside "
           f"the shaded band): {and_list(parts)}. Figure {nxt(r)} shows the main effects and, in the last panel, the effect "
           "of the number of sensors in each split.")
    two = FA.get("interaction")
    r.figure(FIG / "f04_main-effects.png", "Main effects: mean AUC of the 48 corner runs at the low and high level of each "
             "factor" + (f", the interaction {two}" if two else "") + ", and the effect of the number of sensors in each of "
             "the three splits.")
    d = FA["per_split"]["D"]
    confirmed = [t for t in important if len(t) == 1]
    words = {t: (LESS[t] if eff[t] < 0 else MORE[t]) for t in confirmed}
    r.para(f"Table {nxt(r, 'Table')} gives the ANOVA, in which every effect is tested with an F test ({'α'} = 0.05). "
           f"The {and_list([NAMES[t] for t in confirmed])} {'are' if len(confirmed) > 1 else 'is'} significant "
           + (f"(both {pv(p[confirmed[0]])})" if len(confirmed) == 2 and pv(p[confirmed[0]]) == pv(p[confirmed[1]]) else f"({and_list([pv(p[t]) for t in confirmed])})")
           + f": {and_list(list(words.values()))} give a higher AUC, by about the "
           "same amount in every split. The sensors effect, although the largest, is not confirmed: it was "
           f"{a3(d[0])}, {a3(d[1])} and {a3(d[2])} in the three splits. Within one split, all runs with the same number of "
           "sensors pick exactly the same sensors, so they rise and fall together. We therefore gave D x split its own line "
           f"in the ANOVA and judged D against it; with only three splits this test is weak ({pv(FA['p_d'])}). Experiment E3 "
           "measures the sensors effect with 60 independent runs (section 4.3). All other effects were tested against the "
           f"remaining error with {FA['df_error']} degrees of freedom.")
    rows = [["Source", "df", "SS", "MS", "F_{0}", "P"]]
    for x in table_csv("t07_factorial-anova").itertuples():
        rows.append([x.source, str(x.df), f"{x.SS:.5f}", "" if pd.isna(x.MS) else f"{x.MS:.6f}",
                     "" if pd.isna(x.F0) else f"{x.F0:.2f}", pcell(x.P)])
    r.table(rows, "ANOVA of the 2^{5} factorial with center point. D is tested against D x split (2 df), all other "
            f"sources against the error ({FA['df_error']} df). Interactions are grouped.",
            widths_cm=[5.6, 1.0, 2.0, 2.2, 1.6, 1.6], right=[1, 2, 3, 4, 5], size=8)
    small = FA["small_significant"]
    text = []
    if small:
        text.append(f"{and_list(small)} {'are' if len(small) > 1 else 'is'} statistically significant but smaller than 0.01 "
                    "AUC, so of no practical importance; with 31 tests at α = 0.05 one or two false alarms are expected anyway.")
    rest = [t for t in "ABCDE" if t not in big]
    if rest:
        text.append(f"The {and_list([NAMES[t] for t in rest])} ({and_list(rest)}) {'have' if len(rest) > 1 else 'has'} no "
                    "important effect in this range.")
    lv = FA["leaves"]
    k = list(lv)
    text.append(f"Max leaves per tree is only an upper limit: at the low learning rate the trees used their limit "
                f"({lv[k[0]]:.0f} and {lv[k[1]]:.0f} leaves on average with limits of 8 and 32), at the high learning rate "
                f"only {lv[k[2]]:.0f} and {lv[k[3]]:.0f}, because a leaf needs at least 20 training runs. The fail-class "
                "weight mainly moves the alarm threshold, and the AUC ignores the threshold. Together, the effects of the "
                "learning rate, the number of trees and the tree size all point the same way: a simpler model scores better "
                "on days it has not seen, which suggests that a more complex model also learns patterns that belong only "
                "to the days it was trained on.")
    r.para(" ".join(text))
    curv = FA["curvature"]
    r.para(f"The center point scored {a3(abs(curv))} {'lower' if curv < 0 else 'higher'} than the average corner (95% CI "
           f"{ci(FA['curvature_ci'])}, {pv(FA['curvature_p'])}), so the test finds no curvature; the interval is wide "
           "because there are only three center runs, and the curvature in the number of sensors does show up in E3. For "
           f"the reduced model (blocks, D x split and the important effects) {normality(FA['resid_ad_p'])}.")
    hp, he = FA["half_p"], FA["half_effects"]
    half_imp = FA["half_important"]
    full_imp = [t for t in important if len(t) <= 2]
    alias = {t: "".join(c for c in "ABCDE" if c not in t) for t in he}
    lost = [t for t in full_imp if t not in half_imp]
    gained = [t for t in half_imp if t not in full_imp]
    change = []
    for t in lost:
        change.append(f"{t} shrinks to {he[t]:+.3f} because it is aliased with {alias[t]}")
    for t in gained:
        change.append(f"{t} grows to {he[t]:+.3f} because it is aliased with {alias[t]}")
    r.para(f"Half of the runs, the 16 corners with ABCDE = +1 plus the center runs ({FA['half_runs']} runs), form a "
           "2^{5-1} fractional factorial with defining relation I = ABCDE. It is a resolution V design: main effects are "
           "aliased with four-factor interactions and two-factor interactions with three-factor interactions, so every "
           f"estimate is the full-factorial effect plus that of its alias (Table {nxt(r, 'Table')}). "
           + (f"The fraction finds the same important effects ({and_list(half_imp)})." if not change else
              f"The fraction finds {and_list(half_imp)} important, against {and_list(full_imp)} in the full factorial: "
              f"{'; '.join(change)}. With half the runs it still finds the clearest effect, the {NAMES[max(full_imp, key=lambda t: abs(eff[t]))] if full_imp else ''}, "
              "but small aliased interactions are enough to change the conclusion about an effect near the 0.01 limit."))
    rows = [["Term", "Alias", "Effect (full)", "P (full)", "Effect (half)", "P (half)"]]
    for x in table_csv("t10_half-fraction").itertuples():
        rows.append([x.term, x.alias, a3(x.effect_full), pcell(x.P_full), a3(x.effect_half), pcell(x.P_half)])
    r.table(rows, "Main effects and two-factor interactions estimated from the full 2^{5} (99 runs) and from the half "
            "fraction 2^{5-1} with I = ABCDE (51 runs). P for D is against D x split.",
            widths_cm=[1.4, 1.6, 2.3, 1.9, 2.3, 1.9], right=[2, 3, 4, 5], size=8)


def one_factor(r):
    r.heading("Effect of the number of sensors: two and multiple samples", 2)
    m = SE["means"]
    r.para("Experiment E3 looks more closely at the number of sensors kept: six levels, each twice the previous one "
           "(10 to 320), with the other factors at their center values and ten runs per level. Every run used its own "
           "split, so the 60 runs are independent: a completely randomized experiment. Figure "
           f"{nxt(r)} shows the ten runs per level as box plots, with the mean and its 95% confidence interval as error "
           f"bars. The mean AUC rises steeply from {a3(m[0])} with 10 sensors to {a3(m[1])} with 20 and then hardly "
           f"changes: it peaks at {a3(max(m))} with {SE['levels'][m.index(max(m))]} sensors and is {a3(m[-1])} with 320.")
    r.figure(FIG / "f05_sensors-boxplots.png", "ROC-AUC of the ten runs at each number of sensors kept (box plots and "
             "dots), with the mean and its 95% confidence interval as error bars.", width_cm=14)
    df1, df2 = SE["anova_df"]
    r.para("Multiple samples, one-way ANOVA (seven-step procedure):", keep_next=True, after=2)
    steps = [
        "Parameters of interest: the mean AUC at the six levels, μ_{1} to μ_{6}.",
        "H_{0}: μ_{1} = μ_{2} = ... = μ_{6}.",
        "H_{1}: at least two of the means differ.",
        f"Test statistic: f_{{0}} = MS_{{treatments}} / MS_{{E}}, which follows an F distribution with {df1} and {df2} degrees of freedom under H_{{0}}.",
        "Reject H_{0} if the P-value is below 0.05.",
        f"Computations: f_{{0}} = {SE['anova_f']:.1f}, {pv(SE['anova_p'])}.",
        "Conclusion: " + ("H_{0} is rejected; the number of sensors kept changes the mean AUC." if SE["anova_p"] < ALPHA
                          else "H_{0} is not rejected."),
    ]
    for i, s in enumerate(steps, 1):
        r.para(f"{i}. {s}", after=1)
    sd = SE["sds"]
    r.para(f"Conditions: the runs are independent (each has its own split), {normality(SE['resid_ad_p'])}, and the "
           f"standard deviations per level are similar ({min(sd):.3f} to {max(sd):.3f}).", after=6)
    adj = SE["adjacent"]
    sig_adj = [k for k, v in adj.items() if v["significant"]]
    r.para(f"Fisher's least significant difference is {SE['lsd']:.3f}. Of the five steps between neighboring levels, "
           + (f"only {and_list(sig_adj)} {'is' if len(sig_adj) == 1 else 'are'} larger than this" if sig_adj else "none is larger than this")
           + ": each doubling adds less than the one before. Because the LSD compares many pairs, we use the regression in "
           "section 4.4 as the main analysis of this number-valued factor.")
    r.para(f"Two samples: is doubling from 160 to 320 sensors still worth it? An F test finds "
           + ("no difference" if SE["p_f_var"] >= ALPHA else "a difference")
           + f" between the two variances (f_{{0}} = {SE['f_var']:.2f}, {pv(SE['p_f_var'])}), so the pooled two-sample t "
           f"test applies (H_{{0}}: equal means; H_{{1}}: 320 sensors give a higher mean). The difference, 320 minus 160 "
           f"sensors, is {a3(SE['diff_320_160'])} (95% CI {ci(SE['ci_320_160'])}; t_{{0}} = "
           f"{SE['t_320_160']:.2f}, one-sided {pv(SE['p_320_160'])}): "
           + ("doubling still helps." if SE["p_320_160"] < ALPHA else "the extra 160 sensors give no significant gain."))


def regression(r):
    r.heading("Regression of the AUC on the number of sensors", 2)
    ln, q = SE["line"], SE["quad"]
    pred = SE["predictions"]["100"]
    center = 2 ** SE["x_mean"]
    r.para("Because each level doubles the previous one, we regress the AUC on *x* = log_{2}(sensors), so that one unit "
           f"of *x* is one doubling; *x* is centered at its mean (about {center:.0f} sensors). A straight line has a slope "
           f"of {a3(ln['b1'])} AUC per doubling ({pv(ln['p_b1'])}), but the lack-of-fit test against the six level means "
           + ("rejects it" if SE["lof_line_p"] < ALPHA else "does not reject it")
           + f" ({pv(SE['lof_line_p'])}). Adding a squared term (multiple regression) gives b_{{2}} = {q['b2']:.4f} "
           f"({pv(q['p_b2'])})"
           + (f": the curve bends down, so each doubling adds less than the one before (diminishing returns), and it "
              f"peaks at about {SE['k_best']} sensors." if q["p_b2"] < ALPHA and q["b2"] < 0 else ", which is not significant.")
           + f" Table {nxt(r, 'Table')} gives the coefficients with their t tests. R^{{2}} is low ({q['r2']:.2f}) because one "
           "run carries a lot of split-to-split noise; the level means follow the curve closely.")
    rows = [["Model", "Term", "Estimate", "Std. error", "t_{0}", "P"]]
    for x in table_csv("t13_regression-coefficients").itertuples():
        rows.append([x.model, x.term, f"{x.estimate:.4f}", f"{x._4:.4f}", f"{x.t0:.2f}", pcell(x.P)])
    r.table(rows, f"Regression of the AUC on x = log_{{2}}(sensors), centered. R^{{2}} = {ln['r2']:.2f} for the line and "
            f"{q['r2']:.2f} for the quadratic model; {q['df']} error degrees of freedom.",
            widths_cm=[2.4, 3.0, 2.0, 2.0, 1.6, 1.6], right=[2, 3, 4, 5], size=8)
    r.para(f"Figure {nxt(r)} shows the fitted curve of the quadratic model with two bands. The 95% confidence interval "
           f"(CI) is the range for the mean AUC: at 100 sensors it runs from {ci(pred['ci'])}. The 95% prediction interval "
           f"(PI) is the range for the AUC of one new run: at 100 sensors from {ci(pred['pi'])}. The PI is much wider "
           "because one run carries the full split-to-split noise. The quadratic model passes the lack-of-fit test "
           f"({pv(SE['lof_quad_p'])}), and {normality(SE['resid_ad_p'])}.")
    r.figure(FIG / "f06_regression.png", "AUC against the number of sensors kept (log scale) with the fitted quadratic "
             "model, the 95% confidence interval on the mean and the 95% prediction interval for one new run.", width_cm=14)


def response_surface(r):
    r.heading("Response surface: the best learning rate and number of trees", 2)
    t, fx = OP["tuned"], OP["fixed"]
    path = OP["path"]
    k = OP["best_step"]
    after = path[k + 1:] if k + 1 < len(path) else []
    trend = ("and fell again after that" if after and max(x["auc"] for x in after) < path[k]["auc"] else "")
    r.para("The response surface studies the two factors whose effects the factorial confirmed, the learning rate and "
           "the number of trees. In gradient boosting these two must be tuned together anyway: a smaller learning rate "
           "takes smaller steps, so the best number of trees depends on it. The other factors are fixed at their better "
           f"levels: max leaves {fx['max_leaves']}, fail-class weight {fx['fail_weight']:g}, and {fx['n_sensors']} sensors, "
           "where the regression of section 4.4 peaks. Before the runs we fixed the rules for the path, the design and "
           "the optimum.")
    r.para("First, a path of steepest ascent (textbook chapter 7): starting at the factorial center, each step lowers the "
           f"learning rate by 0.5 coded units and the number of trees by {abs(OP['step_b']):.2f} units, in proportion to "
           "their effects, on the three factorial splits. The mean AUC rose from "
           f"{a3(path[0]['auc'])} at the start to {a3(path[k]['auc'])} at step {k} (learning rate {path[k]['learning_rate']:.3f}, "
           f"{path[k]['n_trees']} trees) {trend} (Figure {nxt(r)}, left). Around that point a face-centered central "
           f"composite design tests three learning rates ({and_list([f'{v:.2g}' for v in OP['lr_levels']])}) and three "
           f"numbers of trees ({and_list([str(v) for v in OP['tree_levels']])}): the four corners, the four face centers "
           "and the center, each on the same eight new splits (72 runs).")
    co = OP["coef"]
    names = {"x1": "*x*_{1} (learning rate)", "x2": "*x*_{2} (trees)", "x1:x2": "*x*_{1}*x*_{2}",
             "I(x1 ** 2)": "*x*_{1}^{2}", "I(x2 ** 2)": "*x*_{2}^{2}"}
    sig = [names[k_] for k_, v in co.items() if v["P"] < ALPHA]
    r.para(f"Table {nxt(r, 'Table')} gives the second-order model, fitted with the splits as blocks: "
           + (f"{and_list(sig)} {'is' if len(sig) == 1 else 'are'} significant" if sig else "no term is significant")
           + f" (R^{{2}} = {OP['r2']:.2f}; lack of fit {pv(OP['lof_p'])}); {normality(OP['resid_ad_p'])}.")
    rows = [["Term", "Coefficient", "P"]]
    for x in table_csv("t17_response-surface-model").itertuples():
        rows.append([names.get(x.term, x.term), f"{x.estimate:+.4f}", pcell(x.P)])
    r.table(rows, "Second-order model of E4 in coded units (-1, 0, +1 for the three levels of each factor), with 8 split "
            "blocks.", widths_cm=[4.2, 2.4, 1.8], right=[1, 2], size=8)
    inside = OP["kind"].startswith("maximum")
    pl = OP["plateau"]
    flat = OP["surface_range"] < 0.01
    max_outside = (not inside) and all(e < 0 for e in OP["eigenvalues"])
    r.para(("The fitted surface has its maximum inside the region" if inside else
            ("The fitted surface has its maximum just outside the region, at slightly fewer trees, so by our rule the "
             "optimum is the best point inside the region, on its edge" if max_outside else
             "The fitted surface has no maximum inside the region; its best point lies on the edge"))
           + f" (Figure {r.n['Figure'] + 1}, right): a learning rate of {t['learning_rate']:g} with {t['n_trees']} trees "
           f"({fx['n_sensors']} sensors, {fx['max_leaves']} leaves, weight {fx['fail_weight']:g}), with a predicted AUC of "
           f"{a3(OP['predicted'])} (95% CI {ci(OP['predicted_ci'])}). "
           + (f"The surface is flat: over the whole design region the fitted AUC changes by only {OP['surface_range']:.3f}. "
              if flat else "")
           + f"Every setting with a learning rate from {pl['learning_rate'][0]:.3f} to {pl['learning_rate'][1]:.3f} and "
           f"{pl['trees'][0]} to {pl['trees'][1]} trees is predicted within 0.005 of the best (dashed line), so the "
           "exact optimum matters little.")
    r.figure(FIG / "f07_response-surface.png", "Left: mean AUC along the path of steepest ascent (thin lines: the three "
             "splits). Right: contour plot of the fitted second-order model of E4 with the nine design points (circles), "
             "the optimum (star) and the region within 0.005 AUC of the best (dashed).")


def confirmation(r):
    r.heading("Confirmation on new splits and final test", 2)
    r.para("A setting picked as the best of many looks better on the splits it was picked on than it really is. "
           "Experiment E5 therefore ran the tuned setting and the untuned default (library settings: learning rate 0.1, "
           "100 trees, 31 leaves, all usable sensors, weight 1) on 20 new splits, the same 20 for both.")
    r.para("Two samples, paired t test (seven-step procedure):", keep_next=True, after=2)
    sig = OP["p"] < ALPHA
    steps = [
        "Parameter of interest: the mean difference μ_{D} in AUC between the tuned and the default setting on the same split.",
        "H_{0}: μ_{D} = 0.",
        "H_{1}: μ_{D} ≠ 0.",
        "Test statistic: t_{0} = (mean difference) / (s_{D} / √20), which follows a t distribution with 19 degrees of freedom under H_{0}.",
        "Reject H_{0} if the P-value is below 0.05.",
        f"Computations: mean difference {OP['diff_mean']:+.3f}, s_{{D}} = {OP['diff_sd']:.3f}, t_{{0}} = {OP['t0']:.2f}, "
        f"{pv(OP['p'])}; 95% CI of μ_{{D}}: {ci(OP['diff_ci'])}.",
        "Conclusion: " + (f"H_{{0}} is rejected; the tuned setting is {'better' if OP['diff_mean'] > 0 else 'worse'} than the default."
                          if sig else "H_{0} is not rejected; on these runs tuning gives no significant gain over the default."),
    ]
    for i, s in enumerate(steps, 1):
        r.para(f"{i}. {s}", after=1)
    r.para(f"Conditions: the 20 splits are independent, and {normality(OP['diff_ad_p'], 'differences')}. "
           f"The tuned setting was better on {OP['tuned_wins']} of the 20 splits.", after=6)
    r.para(f"The tuned setting scored {a3(OP['tuned_mean'])} on the new splits (95% CI {ci(OP['tuned_ci'])}), while the "
           f"response surface predicted {a3(OP['predicted'])}. The difference, {a3(OP['optimism'])}, is the optimism of "
           "picking the best of many settings on the same splits; this is why a setting is always confirmed on data it "
           "was not chosen on.")
    te = OP["test"]
    tu, de = te["tuned"], te["default"]
    above = lambda x: "clearly better than guessing" if x["low"] > 0.5 else "not clearly better than guessing"
    r.para(f"Final test. Before opening the test runs we fixed what to report: the test AUC of the tuned model (the final "
           "model) and of the default, each with an approximate 95% interval (Hanley and McNeil, 1982), the drop from the "
           "cross-validated AUC, and no claim that one beats the other. Both settings were trained on all "
           f"{n(D['dev_runs'])} development runs and scored the {D['test_runs']} test runs once (Table {nxt(r, 'Table')}, "
           f"Figure {nxt(r)}). The tuned model reached {a3(tu['auc'])} (approximate interval {tu['low']:.2f} to "
           f"{tu['high']:.2f}) and the default {a3(de['auc'])} ({de['low']:.2f} to {de['high']:.2f}): "
           + ("neither is clearly better than guessing. " if tu["low"] <= 0.5 and de["low"] <= 0.5 else
              f"the tuned model is {above(tu)} and the default {above(de)}. ")
           + "Both lost "
           f"{a3(min(tu['drop'], de['drop']))} to {a3(max(tu['drop'], de['drop']))} compared with cross-validation. The "
           f"test runs come from a later period with a different failure pattern: {D['test_fails_two_busiest_days']} of the "
           f"{D['test_fails']} test fails fall on two days, so the intervals are, if anything, too narrow, and the test "
           "set is far too small to rank the two settings."
           + (" Neither model detects the October failures: whatever caused them does not show in the sensor patterns "
              "the models learned from July to September. Cross-validation, even with whole days kept together, only "
              "tells how a model does on days like the ones it was trained on, not in a new period."
              if tu["low"] <= 0.5 and de["low"] <= 0.5 else "")
           + " An earlier pilot of this study had already scored some settings on these test runs; no choice in this "
           "report was based on those scores.")
    rows = [["Setting", "CV AUC (20 splits)", "Test AUC", "Approx. 95% interval", "Drop"]]
    for name in ("tuned", "default"):
        x = te[name]
        rows.append([name.capitalize(), a3(x["cv"]), a3(x["auc"]), f"{x['low']:.2f} to {x['high']:.2f}", a3(x["drop"])])
    r.table(rows, f"Final test on the {D['test_runs']} newest runs ({D['test_fails']} fails), after training on all development runs.",
            widths_cm=[2.2, 3.2, 2.0, 3.4, 1.6], right=[1, 2, 3, 4])
    r.figure(FIG / "f08_test-roc.png", "ROC curves of the tuned and the default model on the test runs: the share of fails "
             "caught against the share of passes wrongly flagged, for every alarm threshold. The diagonal is guessing.", width_cm=8)


# ------------------------------------------------------------------ 5 conclusion
def conclusion(r):
    r.heading("Conclusion")
    t, fx = OP["tuned"], OP["fixed"]
    conf = [NAMES[x] for x in FA["important"] if len(x) == 1]
    words = [(LESS[x] if FA["effects"][x] < 0 else MORE[x]) for x in FA["important"] if len(x) == 1]
    rest = [NAMES[x] for x in "ABCDE" if x not in FA["important"] and x != "D"]
    r.para(f"Within the development period, tuning matters. Of the five hyperparameters, the {and_list(conf)} had clear "
           f"effects: {and_list(words)} give a higher AUC, which suggests that simpler models carry over better to days "
           "they have not seen. The number of sensors mattered mostly at the low end: going from 10 to 20 sensors helped "
           f"most, and the regression peaks at about {SE['k_best']} sensors (diminishing returns). The "
           f"{and_list(rest)} made no important difference. The response surface placed the best setting at a learning "
           f"rate of {t['learning_rate']:g} with {t['n_trees']} trees, on a broad, flat top where the product of the "
           "learning rate and the number of trees is small.")
    te = OP["test"]
    test_aucs = [te["tuned"]["auc"], te["default"]["auc"]]
    drops = [te["tuned"]["drop"], te["default"]["drop"]]
    chance = te["tuned"]["low"] <= 0.5 and te["default"]["low"] <= 0.5
    r.para(f"On 20 new splits the tuned setting beat the untuned library default by {a3(OP['diff_mean'])} AUC (95% CI "
           f"{ci(OP['diff_ci'])}, {pv(OP['p'])}), and it fell only {a3(OP['optimism'])} short of its predicted score. On "
           "the newest production runs, however, "
           + (f"both models were no better than guessing (AUC {min(test_aucs):.2f} and {max(test_aucs):.2f}): the October "
              "failures differ from those the models learned from. " if chance else
              f"both models scored much lower (AUC {min(test_aucs):.2f} and {max(test_aucs):.2f}). ")
           + f"The drop from cross-validation to the test runs (about {sum(drops) / 2:.2f}) is far larger than the gain "
           "from tuning. A tuned model must therefore be checked on later production before it is trusted, and the next "
           "step for this process is to find out why the October failures are different, rather than to tune further.")


# ------------------------------------------------------------------ references
def references(r):
    r.plain_heading("References")
    refs = [
        "Montgomery, D. C., Runger, G. C., and Hubele, N. F. *Engineering Statistics*, 5th edition, SI version. Wiley.",
        "McCann, M., and Johnston, A. (2008). SECOM [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305",
        "Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.",
        "Hanley, J. A., and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143, 29-36.",
    ]
    for i, s in enumerate(refs, 1):
        r.para(f"[{i}] {s}", after=3)
    r.plain_heading("Use of AI tools")
    r.para("As declared in the proposal, we used an AI assistant (Claude, Anthropic) to help write and check the Python "
           "code and to review the analysis and the text. We checked the results and are responsible for the content.")


if __name__ == "__main__":
    for row in table_csv("t03_factor-levels").itertuples():
        FA_LEVELS[row.factor[0]] = (row._2, row._3, row._4)
    build()
