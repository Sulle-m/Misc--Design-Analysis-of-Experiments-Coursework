# Project: factorial and RSM study of a machine-learning wafer-fault detector

Team: Sulaiman Malik and Julianne Khademian. Weight 8/20 of the course grade. Report due 31 December 2026, 23:59, through the Toledo group file exchange. Questions and feedback session after the Christmas break.

**Status (29 November 2026):** all experiments are run and a complete draft report exists: `report/secom-doe-report.docx` (Word, built on the KU Leuven template of example report 3) and `report/secom-doe-report.pdf` (rendered check copy). Open items for the team are listed at the end of this file.

## Variables

| Role | Variable | Definition |
|---|---|---|
| Response | ROC-AUC | Mean area under the ROC curve over the 5 test folds of one partition of the development runs (5-fold stratified cross-validation). Probability that a random failed run gets a higher risk score than a random passed run. |
| Factor A | Learning rate | 0.02 and 0.2; center 0.063 |
| Factor B | Number of trees | 100 and 600; center 245 |
| Factor C | Maximum leaves per tree | 8 and 64; center 23 |
| Factor D | Sensors kept (top k) | 30 and 300; center 95. Sensors ranked by the one-way ANOVA F statistic on the training folds |
| Factor E | Fail-class weight | 1 and 14; center 3.74 |
| Block | Partition | A random stratified 5-fold split of the development runs, identified by its seed. All settings of an experiment share the same partitions. |
| Fixed | Classifier settings | scikit-learn HistGradientBoostingClassifier, minimum 20 runs per leaf, 255 bins, no early stopping, random_state 0 |
| Fixed | Preprocessing | Inside every training fold: drop sensors missing in more than 50% of runs, median imputation, drop constant sensors, keep top k |
| Fixed | Data split | Runs sorted by time. Development: oldest 80% (1,254 runs, 92 fails). Holdout: newest 20% (313 runs, 12 fails), used once at the end |

All factors are coded -1 and +1 on a log10 scale; the center point is the geometric mean of the two levels. Integer factors are rounded.

## Experiments and main results

| # | Experiment | Design | Main result |
|---|---|---|---|
| 1 | Noise study | Center setting on 100 partitions | Run response mean 0.718, sd 0.019; normal (AD P = 0.11); 3 blocks detect effects of 0.013 |
| 2 | Screening | 2^5 full factorial + center point, 3 blocks (99 runs) | D dominates (+0.059, 65% of variation); E negative (-0.013); AD, BD, AC interactions; curvature P = 0.001; blocks F = 36 |
| 2b | Fractions | Re-analysis as 2^(5-1) (I = ABCDE) and 2^(5-2) (I = ABD = ACE) | Half fraction recovers all important effects; quarter fraction hides E and credits AD to B |
| 3 | One-factor study | D at 6 levels, 10 partitions | Rise from 0.670 (30 sensors) to 0.736 (300), plateau from about 120; RCBD F = 28.7; quadratic regression with CI and PI |
| 4 | Steepest ascent | 7 points along D, 3 blocks | Best with all 446 usable sensors (0.737) |
| 5 | Central composite design | Face-centered CCD in A, B, C, D, 3 blocks (75 runs) | Only D significant; surface is a plateau; stationary point is a far-away saddle; optimum lr 0.065, 100 trees, 8 leaves, all sensors, weight 1 (predicted 0.738) |
| 6 | Confirmation | 4 configurations on 20 fresh partitions | Optimum 0.744 vs default 0.735; paired t P = 0.004 (unpaired would miss it, P = 0.07) |
| 7 | Holdout check | Fit on all development runs; plus 20 refits on 90% subsamples | All configurations drop to about 0.61-0.63; optimum vs default not different (paired t over refits, P = 0.19); process drift exceeds tuning gain |

Exact numbers are in `results/summary.json` and `results/tables/`.

## The six required analyses and where they are

| # | Required analysis | Where |
|---|---|---|
| 1 | Probability plots of a large data set: normal, lognormal, Weibull | Notebook 01 (226 sensors, three shown) and notebook 02 (500 fold AUC values); report 4.1 |
| 2 | Response versus one factor with error bars and box plots | Notebook 04; report 4.2 |
| 3 | Decision making for two and multiple samples | Notebooks 01, 04, 06 (F test, pooled and paired t, one-way ANOVA, RCBD, Fisher LSD, two-proportion z); report 4.3 and 4.7 |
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

Model fits are cached in `data/processed/*_folds.csv` with a signature of the design, the seeds and the protocol, so re-running a notebook reuses them unless something changed. A full run from scratch takes about an hour on four cores.

## Folder layout

| Folder | Holds |
|---|---|
| `brief/` | Instructor documents: report guidelines, blank proposal template |
| `proposal/` | The submitted proposal |
| `examples/` | Three anonymized past reports distributed by the instructor; example 3 is the report template |
| `data/raw/` | `uci-secom.csv`, the Kaggle export of the UCI SECOM data as uploaded, never edited |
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
- Textbook references are given by chapter; add section numbers from your copy where you want them.
