# Project: factorial and RSM study of a machine-learning wafer-fault detector

Team: Sulaiman Malik and Julianne Khademian. Weight 8/20 of the course grade. Report due 31 December 2026, 23:59, through the Toledo group file exchange. Questions and feedback session after the Christmas break.

**Status (29 November 2026):** all experiments were rerun on the repaired time stamps (see the data note below) and the report was rebuilt from the new results: `report/secom-doe-report.docx` (Word, built on the KU Leuven template of example report 3) and `report/secom-doe-report.pdf` (rendered check copy). Open items for the team are listed at the end of this file.

## Data note: repaired time stamps

In `data/raw/uci-secom.csv` the day and the month of every time stamp with a day of 12 or less are swapped (604 of the 1,567 stamps), which spreads the runs over the whole of 2008. `secom_doe.data.load_secom` swaps them back and checks that the repaired stamps follow the file order. The data then span July 19 to October 17, 2008, and the time-ordered split is the first 1,254 production runs against the last 313. Every result in this repository uses the repaired stamps; results from before the repair (commit `013a37a` and earlier) are invalid.

## Variables

| Role | Variable | Definition |
|---|---|---|
| Response | ROC-AUC | Mean area under the ROC curve over the 5 test folds of one partition of the development runs (5-fold stratified cross-validation). Probability that a random failed run gets a higher risk score than a random passed run. |
| Secondary response | Training time | Sum of the five fit times of a run (seconds, analyzed on a log10 scale) |
| Factor A | Learning rate | 0.02 and 0.2; center 0.063 |
| Factor B | Number of trees | 100 and 600; center 245 |
| Factor C | Maximum leaves per tree | 8 and 64; center 23 |
| Factor D | Sensors kept (top k) | 30 and 300; center 95. Sensors ranked by the one-way ANOVA F statistic on the training folds |
| Factor E | Fail-class weight | 1 and 14; center 3.74 |
| Block | Partition | A random stratified 5-fold split of the development runs, identified by its seed. All settings of an experiment share the same partitions. |
| Fixed | Classifier settings | scikit-learn HistGradientBoostingClassifier, minimum 20 production runs per leaf, 255 bins, no early stopping, random_state 0 |
| Fixed | Preprocessing | Inside every training fold: drop sensors missing in more than 50% of runs, median imputation, drop constant sensors, keep top k (444 usable sensors on the development runs) |
| Fixed | Data split | Development: first 1,254 production runs (July 19 to October 2, 2008, 87 fails). Holdout: last 313 (October 2 to 17, 17 fails), used only in the final check |

All factors are coded -1 and +1 on a log10 scale; the center point is the geometric mean of the two levels. Integer factors are rounded. Fits run in a seeded random order, so the training time is not confounded with the design order.

## Experiments and main results

| # | Experiment | Design | Main result |
|---|---|---|---|
| 1 | Noise study | Center setting on 100 partitions | Run response mean 0.714, SD 0.021; normal (A² P = 0.54); three blocks detect effects of 0.014 with power 0.90 |
| 2 | Screening | 2^5 full factorial + center point, 3 blocks (99 runs) | D +0.042 (56% of the variation), A -0.011 (P = 0.004), AC +0.008 (P = 0.036). E, B, C, the blocks and the curvature are not significant. The effect of D differs between the three partitions (D x blocks F = 83) |
| 2b | Fractions | Re-analysis as 2^(5-1) (I = ABCDE) and 2^(5-2) (I = ABD = ACE) | Both find only D; A and AC are lost to the larger standard error. The quarter fraction's estimate of E has the wrong sign because E is aliased with AC |
| 3 | One-factor study | D at 6 levels, 10 partitions | 0.682 (30 sensors) to 0.742 (300); RCBD F = 22.8; paired gain of 300 over 30 sensors 0.060 (95% CI 0.040 to 0.080), all ten partitions gain; a straight line in the log level fits (lack of fit P = 0.29) |
| 4 | Steepest ascent | 7 points, mainly along D, 3 blocks | 0.716 at the center to 0.751 at step 3 (225 sensors, learning rate 0.051), level beyond |
| 5 | Central composite design | Face-centered CCD in A, B, C, D around step 3, 3 blocks (75 runs) | A and D linear terms and the square terms (jointly) significant; a stationary ridge along the trees. Optimum inside the region: learning rate 0.016, 600 trees, 16 leaves, 329 sensors, weight 1 (predicted 0.760); 600 instead of 100 trees add only 0.003 (P = 0.52) |
| 6 | Confirmation | 4 configurations on 20 fresh partitions | Optimum 0.736, not better than the default 0.739 (paired P = 0.85). The best factorial corner (0.744) beats the optimum (P = 0.003). The predicted 0.760 was optimistic: about 0.010 partition effect and 0.014 selection optimism |
| 7 | Holdout check | Fit on all development runs; plus 20 refits on 90% subsamples | Every configuration loses 0.06 to 0.16 AUC and the ranking changes (design center best, 0.649). The optimum beats the default over the refits (P = 0.002). Flagging the riskiest 10% catches 1 or 2 of 17 fails, about chance |

Exact numbers are in `results/summary.json` and `results/tables/`.

## The six required analyses and where they are

| # | Required analysis | Where |
|---|---|---|
| 1 | Probability plots of a large data set: normal, lognormal, Weibull | Notebook 01 (226 sensors, three shown) and notebook 02 (500 fold AUC values); report 4.1 |
| 2 | Response versus one factor with error bars and box plots | Notebook 04; report 4.2 |
| 3 | Decision making for two and multiple samples | Notebooks 01, 04, 06 (F test, Pitman-Morgan test, pooled and paired t, one-way ANOVA, RCBD, Fisher LSD, two-proportion z test with runs test and chi-square test of homogeneity); report 4.3 and 4.7 |
| 4 | Single and multiple regression with CI, PI and hypothesis tests | Notebooks 03 and 04; report 4.4 |
| 5 | Full and fractional factorial for at least four factors | Notebook 03; report 4.5 |
| 6 | Response surface method to find the optimum | Notebook 05; report 4.6 |

## Reproducing everything

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name secom-doe
# run the notebooks in order (each writes figures, tables and results/summary.json)
for nb in project/notebooks/0*.ipynb; do jupyter execute --inplace "$nb"; done
# build the report, then update its table of contents and export a PDF with LibreOffice's Python
python project/report/build_report.py
/usr/bin/python3 project/report/finalize_docx.py project/report/secom-doe-report_draft.docx project/report/secom-doe-report.docx project/report/secom-doe-report.pdf
```

Model fits are cached in `data/processed/*_folds.csv` with a signature of the design, the seeds, the protocol, the scikit-learn version and a fingerprint of the data, so re-running a notebook reuses them unless something changed. A full run from scratch takes about an hour on four cores. `requirements.txt` pins the versions that produced the results (Python 3.13).

## Folder layout

| Folder | Holds |
|---|---|
| `brief/` | Instructor documents: report guidelines, blank proposal template |
| `proposal/` | The submitted proposal |
| `examples/` | Three anonymized past reports distributed by the instructor; example 3 is the report template |
| `data/raw/` | `uci-secom.csv`, the CSV version of the UCI SECOM data as uploaded, never edited (its time stamps are repaired on loading) |
| `data/processed/` | Cached fold-level results of every experiment |
| `src/secom_doe/` | Analysis package: configuration, data split, model pipeline and evaluator, designs, statistics, plots, results store |
| `notebooks/` | `01_data-audit` to `06_validation`, executed, each with a guide cell |
| `results/figures/`, `results/tables/` | Every figure and table of the report; `results/summary.json` holds every number quoted in the text |
| `report/` | Report builder (`build_report.py`, `sections.py`, `appendix_plan.py`, `docx_builder.py`, `finalize_docx.py`) and the built report |

## Open items for the team

- Add both student numbers to the cover page if the course expects them.
- Check the department line in the template header ("departement materiaalkunde") against the department that runs the course this year.
- Read the report end to end and make it yours: the feedback session after Christmas asks questions about it.
- Keep or edit the sentence in section 2.4 that declares the AI assistance; it matches what the proposal declared.
- The proposal named Minitab or R for the statistics; the analysis was done in Python (statsmodels, SciPy). Mention this if the instructor asks.
- The response-surface optimum did not survive confirmation. The report says so and treats it as a finding; decide whether you also want to recommend the best factorial corner as the practical setting.
- Textbook references are given by chapter; add section numbers from your copy where you want them.
- If time allows, a forward-in-time validation inside the experiment (train on earlier weeks, test on later ones) would address the main limitation.
