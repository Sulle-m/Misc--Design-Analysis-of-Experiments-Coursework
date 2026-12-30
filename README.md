# Design and Analysis of Experimentation (H02V8a)

Coursework repository for the KU Leuven course *Design and Analysis of Experimentation*, academic year 2026-27, instructor Martin Diehl. It holds the assignment notebooks, the instructor's solutions, my own attempts, the project material, and the reference documents needed for the open-book exam.

Course facts, grading and deadlines are in [course-info/README.md](course-info/README.md). The project plan is in [project/README.md](project/README.md). Conventions for working in this repository, including for Claude Code sessions, are in [CLAUDE.md](CLAUDE.md).

## Layout

| Folder | Holds |
|---|---|
| `course-info/` | Introduction slides, course facts, grading rules, textbook reference |
| `reference/` | Statistical tables and formula sheets used in the exam |
| `assignments/NN-<module>/` | Task notebooks, instructor solutions and my work, one folder per lecture module |
| `lectures/` | Lecture slides and notes, one folder per module, filled as material is downloaded |
| `project/` | Brief, proposal, example reports, data, analysis notebooks, results and report |

## Naming convention

Every file follows `<sort-key>_<topic>_<variant>.<ext>`.

- Lowercase only. Words inside a component are joined with hyphens, components with a single underscore. No spaces, brackets, capitals, version numbers or browser download suffixes.
- The sort key is `NN-k` for module `NN`, exercise `k`, or an ISO date `YYYY-MM-DD` for dated material such as slides.
- The variant is one of four words. `task` is the handout exactly as distributed. `solution` is the instructor's answer exactly as distributed. `mine` is my work. `template` is a blank form. Reference and project documents carry a topic only.
- Topics reuse the instructor's own names for the item so Blackboard and the repository stay findable side by side.

## Working on an assignment

1. Copy the `_task` notebook to a `_mine` notebook in the same folder. Never edit `_task` or `_solution` cells.
2. Work in `_mine`. Seed random number generators so results are reproducible.
3. Compare against `_solution` once it is published, and record what differs in the guide cell of `_mine`.

Each notebook starts with a **Notebook guide** cell that states what the notebook is, where it came from, which files it pairs with, its status, and known defects. Solution notebooks also carry a **Note** cell before each code cell explaining the statistics and the code. Instructor cells themselves are byte-for-byte as distributed and have not been re-executed.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyterlab   # optional, to open the notebooks interactively
jupyter lab
```

The distributed notebooks were saved with Python 3.10 to 3.14. Any current Python 3.12 or later works for all of them.

## File index

| Path | Original filename | Blackboard item | Content | Status |
|---|---|---|---|---|
| `course-info/2026-09-25_course-introduction_slides.pdf` | CourseInformation.pdf | Course Information > Introduction Slides | 13 slides: team, structure, textbook, software, project definition, grading, first homework | Reference |
| `course-info/README.md` | Book_ Engineering Statistics.epub (deleted stub) and Blackboard pages | Course Information > Book, Exam information | Course facts, grading, textbook ISBN and link, schedule | Maintained |
| `reference/statistical-tables-normal-t-chi-square.pdf` | distributions.pdf | 03 Hypothesis Testing > Tables | Textbook Appendix A, Tables I to III: cumulative standard normal, t and chi-square percentage points | Reference |
| `reference/formula-sheet-single-sample-tests.pdf` | testing.pdf | 03 Hypothesis Testing > Testing Procedures | Textbook endsheet: summary of single-sample hypothesis testing procedures | Reference |
| `assignments/00-python/00-1_python-tasks_solution.ipynb` | Tasks_solution.ipynb | Python > Task Solution | Instructor solution to the Python warm-up tasks: hello world, counting, NumPy min, sine and cosine plot | Instructor solution |
| `assignments/00-python/00-2_python-practice_task.ipynb` | PythonPractice.ipynb | Python > PythonPractice.ipynb | Practice sheet: NumPy spacing and sampling, Matplotlib plots, SciPy CDF and PDF | Not started |
| `assignments/01-data-summary-and-presentation/01-1_data-summary_task.ipynb` | DataSummary.ipynb | 01 > Data Summary | Write mean and standard deviation functions, compare with NumPy, Bessel's correction | Attempted in `_mine` |
| `assignments/01-data-summary-and-presentation/01-1_data-summary_solution.ipynb` | DataSummary_solution.ipynb | 01 > Data Summary: Solution | Instructor solution using `np.isclose` and `ddof=1` | Instructor solution |
| `assignments/01-data-summary-and-presentation/01-1_data-summary_mine.ipynb` | DataSummary_StudentSolution.ipynb | none (own work) | My attempt: `compute_mean` and `compute_std` compared with NumPy | Attempted, Bessel question unanswered |
| `assignments/01-data-summary-and-presentation/01-2_visualization-1d_task.ipynb` | Visualization1D.ipynb | 01 > Visualization of 1D Data | Draw a histogram and a box plot of 35 random integers by hand | Not started |
| `assignments/01-data-summary-and-presentation/01-2_visualization-1d_solution.ipynb` | Visualization1D_solution.ipynb | 01 > Visualization 1D Data: Solution | Instructor solution: histogram and box plot in Matplotlib with manual bin counts and quartiles | Instructor solution |
| `assignments/02-distributions-and-clt/02-1_visualizing-probabilities_task.ipynb` | VisualizingProbabilities.ipynb | 02 > Visualizing Probabilities | Pick a `scipy.stats` distribution, plot PDF and CDF, bin samples into a PMF, fit back | Not started |
| `assignments/02-distributions-and-clt/02-1_visualizing-probabilities_solution.ipynb` | VisualizingProbabilities_solution.ipynb | 02 > Visualizing Probabilities: Solution | Instructor solution with the gamma distribution, manual PDF and CDF, method of moments and MLE fit | Instructor solution |
| `assignments/02-distributions-and-clt/02-2_central-limit-theorem_task.ipynb` | CentralLimitTheorem.ipynb | 02 > Central Limit Theorem | Demonstrate the central limit theorem experimentally | Not started |
| `assignments/02-distributions-and-clt/02-2_central-limit-theorem_solution.ipynb` | CentralLimitTheorem_solution.ipynb | 02 > Central Limit Theorem: Solution | Instructor solution: means of seven dice, histogram with fitted normal | Instructor solution |
| `assignments/03-hypothesis-testing/03-1_testing-procedure_task.ipynb` | TestingProcedure.ipynb | 03 > TestingProcedure.ipynb | Golf driver coefficient of restitution, textbook Example 4-7: t-test, z-test, chi-square test on the variance | Not started, no solution published |
| `assignments/03-hypothesis-testing/03-2_decision-making_task.pdf` | Excercise3(1).pdf | 03 > Excercise3.pdf | Exercise sheet "Decision Making": hypothesis formulation plus Testing 1 to 4 | Not started |
| `assignments/03-hypothesis-testing/03-2_testing-1_solution.ipynb` | Testing1_solution.ipynb | 03 > Testing1_solution.ipynb | Instructor solution to Testing 1: one-sample proportion z-test, seven-step procedure | Instructor solution |
| `assignments/03-hypothesis-testing/03-2_testing-2_solution.ipynb` | Testing2_solution.ipynb | 03 > Testing2_solution.ipynb | Instructor solution to Testing 2: one-sample t-test on hardness | Instructor solution, wrong conclusion, computation cell missing |
| `assignments/03-hypothesis-testing/03-3_type-ii-error_task.ipynb` | TypeIIError.ipynb | 03 > TypeIIError.ipynb | Type II error for a two-sided z-test, beta versus sample size and mean shift | Not started |
| `assignments/03-hypothesis-testing/03-3_type-ii-error-1_solution.ipynb` | TypeIIError_solution_task1.ipynb | 03 > TypeIIError solution task1 | Instructor solution to Task 1: beta at n = 10 versus n = 20 | Instructor solution |
| `assignments/03-hypothesis-testing/03-3_type-ii-error-2_solution.ipynb` | TypeIIError_solution_task2.ipynb | 03 > Type II Error solution task 2 | Instructor solution to Task 2: beta for a mean shift of 2.0 versus 0.5 | Instructor solution |
| `assignments/04-empirical-models/04-1_linear-regression_task.ipynb` | LinearRegression(1).ipynb | 04 > LinearRegression.ipynb | Bulk modulus of tungsten-rhenium versus rhenium content: fit, compare with `linregress`, predict | Not started, no solution published |
| `assignments/04-empirical-models/04-2_simple-linear-regression_task.ipynb` | SimpleLinearRegression_assingment.ipynb | 04 > Simple Linear Regression 2 | Concrete permeability versus strength, textbook Exercise 6-5: fit, residuals, standard errors, ANOVA, CI and PI | Not started, no solution published |
| `project/brief/project-report-guidelines.pdf` | Project report details.pdf | Course Documents > Project | Report boundary conditions, required structure, six mandatory analyses, deadline | Reference |
| `project/brief/project-proposal_template.pdf` | Proposal.pdf | Course Documents > Project | Blank proposal form | Reference |
| `project/proposal/project-proposal.pdf` | Project-Proposal-SMK-JK.pdf | none (submitted by the team) | Our proposal: factorial and RSM study of a machine-learning wafer-fault detector on the SECOM data set | Submitted |
| `project/examples/01_mof-crystal-shape-factorial.docx` | Example 1.docx | Course Documents > Project | Past report, 2014: metal-organic framework crystal shape, fractional factorial, regression, Minitab | Reference |
| `project/examples/02_double-wall-panel-vibration.docx` | Example 2.docx | Course Documents > Project | Past report, 2014, in Dutch: double-wall panel transfer function, full course toolkit, Minitab | Reference |
| `project/examples/03_statapult-mm-launch-factorial.docx` | Example 3.docx | Course Documents > Project | Past report, 2016-17: M&M statapult, 2^4 full and half-fraction factorial, Excel. Template of our report | Reference |
| `project/data/raw/uci-secom.csv` | archive.zip > uci-secom.csv | none (CSV conversion of UCI SECOM, as distributed on Kaggle) | 1,567 runs, 590 sensors, time stamp and pass/fail label; day and month are swapped in 582 time stamps, repaired in notebook 01 | Raw data, never edited |
| `project/data/raw/uci-secom-labels.data` | secom.zip > secom_labels.data | UCI Machine Learning Repository | Original UCI labels with day/month/year time stamps, used to check the time-stamp repair | Raw data, never edited |
| `project/data/secom-organized.zip` | none (own work) | none | The organized data set: original file, clean file, development and test files, data dictionary and README (also unpacked in `project/data/processed/`) | Complete |
| `project/notebooks/01_organize-data.ipynb` | none (own work) | none | Time-stamp repair checked against UCI, clear column names, 0/1 label, split at midnight before 3 October 2008, data dictionary, ZIP | Complete |
| `project/notebooks/02_noise-check.ipynb` | none (own work) | none | Scoring scheme, center setting on 100 splits, normal, lognormal and Weibull probability plots | Complete |
| `project/notebooks/03_factorial.ipynb` | none (own work) | none | 2^5 factorial with center point on 3 splits, effects, ANOVA with a sensors-by-split term, half fraction | Complete |
| `project/notebooks/04_sensors-and-regression.ipynb` | none (own work) | none | Sensors kept at 6 levels: box plots with error bars, one-way ANOVA, Fisher LSD, F and two-sample t tests, regression with CI and PI | Complete |
| `project/notebooks/05_optimum-and-test.ipynb` | none (own work) | none | Face-centered central composite design in learning rate and number of trees, second-order model, optimum, paired t test on new splits, final test | Complete |
| `project/notebooks/helpers.py` | none (own work) | none | Shared code: paths, factors, model pipeline, cross-validation with whole production days per fold | Complete |
| `project/report/secom-doe-report.docx` | none (own work) | none | Project report on the example 3 template, every figure and table in the text; generated once by `make_report.py`, now edited in Word; PDF preview next to it | Draft for team review |
| `project/report/report-summary.pdf` | none (own work) | none | Four-page study summary of the report that explains each concept in plain language; not part of the submission | Complete |
| `project/report/report-glossary.pdf` | none (own work) | none | Four-page glossary of the terms, symbols and abbreviations in the report, each with its value in our study; not part of the submission | Complete |

## Known defects in distributed notebooks

Each notebook's guide cell lists its full set of known issues with recomputed values. The instructor files are left unfixed so they stay verbatim. The defects below change a conclusion or stop the notebook from running, so read them before relying on these solutions for the exam.

| Notebook | Defect | Consequence |
|---|---|---|
| `03-2_testing-2_solution.ipynb` | The stored conclusion is "Fail to reject". For the stated upper-tailed test the correct values are $t_0 = 2.488$ with 4 degrees of freedom and $P = 0.034$, so $H_0$ is rejected at $\alpha = 0.05$. The computation cell was also deleted before saving. | Wrong decision, and the notebook does not run. The stored output matches a two-sided P-value or the wrong tail. |
| `03-3_type-ii-error-1_solution.ipynb`, `03-3_type-ii-error-2_solution.ipynb` | $\beta$ is computed from the upper critical value only, ignoring the lower one. | Negligible for $\mu = 53$. For $\mu = 51.5$ the exact two-sided value is 0.903 rather than the printed 0.908. |
| `01-2_visualization-1d_solution.ipynb` | `matplotlib.pyplot` is never imported. | Fails on a fresh kernel. |
| `00-1_python-tasks_solution.ipynb` | The task asks for the smallest element, but the code calls `np.max`. The axis labels are also swapped. | The printed value is the maximum. |
| `01-1_data-summary_solution.ipynb` | The success message prints `np.std(s)`, the uncorrected value, although the check that passed used `ddof=1`. | The displayed number is not the one that matched. |
| `02-1_visualizing-probabilities_solution.ipynb` | Sub-task 4, the CDF from the PMF, is missing. `stats.gamma.fit` fits a location parameter that is then discarded. | One sub-task is unanswered, and the plotted MLE curve is not the two-parameter fit. |
| `03-2_testing-1_solution.ipynb` | The P-value comes from a hard-coded `cdf(-1.12)` instead of the computed $z_0$. | The output is 0.1314 instead of 0.1308. The conclusion is unchanged. |

## Not in this repository

- The textbook. See `course-info/README.md` for the ISBN and publisher link.
- Lecture slides and knowledge clips for modules 01 to 04. They go under `lectures/` once downloaded from Course Documents.
- Instructor solutions not yet published: the golf driver testing procedure, Testing 3 and 4 of the exercise sheet, both regression tasks, and the Python practice sheet.
