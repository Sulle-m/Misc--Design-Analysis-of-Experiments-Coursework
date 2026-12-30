# Project: factorial and RSM study of a machine-learning wafer-fault detector

Team: Sulaiman Malik and Julianne Khademian. Weight 8/20 of the course grade. Report due 31 December 2026, 23:59, through the Toledo group file exchange. Questions and feedback session after the Christmas break.

**Status (30 December 2026):** the project was restarted in a simpler form on 30 November 2026, at the level of the course. The report is `report/secom-doe-report.docx` (Word, on the KU Leuven template of example report 3, every figure and table in the text) with a PDF preview next to it. It was generated once from the notebook results and is now edited by hand in Word. Section 4 was shortened there on 30 December 2026. The whole report was then checked: separate code recomputed all 1,930 fold scores and both test scores from the raw file, and the tables and the numbers in the text were recalculated. Nothing differed; the gaps found in the explanations were closed. `report/make_report.py` still writes the first, longer version, so do not run it again: it overwrites the Word file. The detailed earlier version is in the git history at commit `c0b0735`.

## Data

`data/secom-organized.zip` is the organized data set (also unpacked in `data/processed/`): the original file, a clean file with all 1,567 runs, the development runs (1,260 runs to 2 October 2008, 88 fails) and the test runs (307 runs from 3 October, 16 fails), a data dictionary and a README. In the CSV version we received, the day and the month of 582 time stamps were swapped; notebook 01 repairs them and checks them against the original UCI label file (`data/raw/uci-secom-labels.data`): all 1,567 agree.

## How a setting is scored (machine-learning practice)

- The test runs are locked away and used once, at the very end.
- One run of an experiment is one hyperparameter setting on one split. A split deals the 71 production days of the development runs at random into 5 folds; all runs of a day stay in one fold, so the model is never validated on a day it saw in training. The model is trained on 4 folds and validated on the fifth, five times; the response is the mean ROC-AUC of the 5 validation folds.
- All data preparation (dropping mostly missing and constant sensors, filling in missing readings, keeping the top k sensors) is learned from the training folds only.
- The model has no randomness, so the split is the only source of variation: repeats on different splits are the replicates, and settings compared on the same splits form blocks.

## Variables

| Role | Variable | Levels and meaning |
|---|---|---|
| Response | ROC-AUC | Mean ROC-AUC over the 5 validation folds of one split: the probability that a random failed run gets a higher risk score than a random passed run |
| Factor A | Learning rate | 0.02 and 0.2 (center 0.063) |
| Factor B | Number of trees | 100 and 600 (center 245) |
| Factor C | Max leaves per tree | 8 and 32 (center 16); the proposal had 64, which the trees can never reach |
| Factor D | Sensors kept (k) | 30 and 300 (center 95) of the 444 usable sensors |
| Factor E | Fail-class weight | 1 and 14 (center 3.74) |
| Block | Split | One random division of the development days into 5 folds, set by its seed |
| Fixed | Other settings | HistGradientBoostingClassifier, at least 20 runs per leaf, no early stopping, random_state 0 |

Levels are coded -1 and +1 on a log scale; the center is the geometric mean.

## Experiments and main results

| # | Experiment | Design | Main result |
|---|---|---|---|
| E1 | Noise check | Center setting on 100 splits | Mean AUC 0.659, SD 0.023. Skewed toward low scores: the Anderson-Darling test rejects the normal (P = 0.035) and the lognormal (P = 0.012); the two-parameter Weibull fits (P = 0.24) |
| E2 | Screening | 2^5 factorial plus center point, the same 3 splits as blocks (99 runs) | Important (significant and at least 0.01): learning rate 0.02 to 0.2 -0.018 and trees 100 to 600 -0.010, both P < 0.001. Sensors kept +0.035 but not consistent across splits (0.005, 0.066, 0.033; P = 0.19 against D x split). C, AD, BC, ABD significant but below 0.01 (AD: the learning rate matters less with more sensors); weight not significant (P = 0.10); no curvature (P = 0.63). Half fraction I = ABCDE (51 runs) finds A and AD |
| E3 | Sensors kept | 6 levels from 10 to 320, 10 runs each, every run its own split (60 runs) | One-way ANOVA F = 5.7, P < 0.001; 10 sensors scores lower than every other level by more than the LSD (0.021); no doubling from 20 sensors on is significant; 160 vs 320 no gain (P = 0.77); quadratic in log2(sensors) significant (P = 0.021), peak at about 130 sensors; the bend comes from the 10-sensor level (without it P = 0.95) |
| E4 | Response surface | Path of steepest ascent (5 points, 3 splits), then a 3 x 3 face-centered design in learning rate and trees on 8 new splits (72 runs) | Best path point: learning rate 0.020, 146 trees. Second-order model R^2 0.78, lack of fit P = 0.37; the best point lies on the edge of the region and the squared term of the trees is not significant (P = 0.21), so even fewer trees could do as well. Tuned setting: learning rate 0.013, 59 trees, 8 leaves, 130 sensors, weight 1; predicted 0.709; flat top where learning rate x trees is small |
| E5 | Confirmation and final test | Tuned and default on 20 new splits, then once on the test runs | Tuned 0.705 vs default 0.684: +0.020 (95% CI 0.010 to 0.030), paired t P < 0.001; the predicted 0.709 lies inside the confirmation interval. Test runs: tuned 0.522, default 0.527 (approximate intervals 0.37 to 0.67, in notebook 05): neither is clearly better than guessing |

Exact numbers are in `results/summary.json` and `results/tables/`.

## The six required analyses and where they are

| # | Required analysis | Where |
|---|---|---|
| 1 | Probability plots of a large data set (normal, lognormal, Weibull) | Notebook 02; report 4.1 |
| 2 | Response versus one factor with error bars and box plots | Notebook 04; report 4.3 |
| 3 | Decision making for two and multiple samples | Notebooks 04 and 05 (one-way ANOVA, Fisher LSD, F test and pooled t test, paired t test); report 4.3 and 4.6 |
| 4 | Single and/or multiple regression with CI, PI and hypothesis tests | Notebook 04; report 4.4 |
| 5 | Full and fractional factorial for at least four factors | Notebook 03; report 4.2 |
| 6 | Response surface method to find the optimum | Notebook 05; report 4.5 |

## Reproducing everything

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name secom-doe
for nb in project/notebooks/0*.ipynb; do jupyter execute --inplace "$nb"; done
python project/report/make_report.py      # only to regenerate the report from scratch: it overwrites the Word file
```

Model fits are cached in `data/processed/*-runs.csv` and reused when the same runs are asked again; delete a file to rerun that experiment. A run from scratch takes about an hour on four cores. `make_report.py` exports the PDF preview with LibreOffice.

## Folder layout

| Folder | Holds |
|---|---|
| `brief/` | Instructor documents: report guidelines, blank proposal template |
| `proposal/` | The submitted proposal |
| `examples/` | Three anonymized past reports; example 3 is the report template |
| `data/raw/` | `uci-secom.csv` as received and the UCI label file, never edited |
| `data/processed/` | The organized data files and the cached runs of every experiment |
| `notebooks/` | `01_organize-data` to `05_optimum-and-test` and the shared `helpers.py` |
| `results/` | Figures, tables and `summary.json` with every number the report quotes |
| `report/` | The report (.docx and PDF preview), a four-page study summary (`report-summary.pdf`), a four-page glossary (`report-glossary.pdf`) and the one-time generator (`make_report.py`, `docx_tools.py`) |

## Open items for the team

- Read the report end to end and make it yours: from now on the Word file is the master copy, and the feedback session after Christmas asks questions about it. When Word asks to update fields on opening, say yes: the table of contents is already filled in, and this makes the page numbers match your version.
- Add student numbers to the cover page if the course expects them, and check the department line in the template header ("departement materiaalkunde").
- The guidelines put figures in an appendix; the report keeps every figure and table in the text, as example reports 1 and 3 do. Check the page count after your edits (the guidelines allow 8 to 12 pages for two people).
- Keep or edit the AI statement at the end of section 2.4. The proposal declared AI support "for coding and checks"; the statement says the assistant also drafted the report text and reviewed the analysis, so make it match what you actually did.
- Section 4.6 says that an earlier pilot had already scored four settings, the default among them, on almost the same test runs, and that its tuned setting did not beat the default. The numbers are in `project/results/summary.json` at commit `c0b0735`. That is true and it is good practice to say it; keep it if you rewrite the section.
- Section 4.2 gives a reason for the limit of 0.01 AUC (set before the runs: a smaller change has little practical value). Make sure you agree with it, or put your own reason there, because it decides that the number of trees is important and the max leaves are not.
- After your edits in Word, check the page breaks (for example that the seven steps of a test are not split over two pages) and update the table of contents (right-click, Update Field).
- Changes from the proposal that the report explains (section 2.3): max leaves per tree 8 and 32 instead of 8 and 64; cross-validation keeps whole production days together and the test runs start at a day boundary; three added experiments (E1, E3 and the new splits in E5); 8 splits instead of 3 for the response surface; the statistics were done in Python instead of Minitab or R.
- Submit a PDF exported from Word after your edits. The PDF in `report/` is a preview rendered with LibreOffice.
- Section 2.1 says that the organized data set is delivered with the report. Upload `data/secom-organized.zip` together with the PDF, or delete that sentence.
