# Working in this repository

This is the coursework repository of Sulaiman Malik for *Design and Analysis of Experimentation* (H02V8a), KU Leuven, 2026-27. It is the single home for assignment notebooks, instructor solutions, my own attempts, and the graded project. Read `README.md` for the file index and `course-info/README.md` for course facts before doing anything else.

## Course context in one screen

- Instructor Martin Diehl. Lectures Friday 8:30 to 10:25. Flipped classroom: knowledge clips on Toledo, interactive classes.
- Textbook: Montgomery, Runger, Hubele, *Engineering Statistics*, 5th edition, SI version. Hypothesis tests follow the textbook's seven-step procedure. Alpha is 0.05 unless stated otherwise.
- Grade: written open-book exam 12/20, project report 8/20. Project report due 31 December 2026, 23:59, via Toledo. Plan and requirements are in `project/README.md`.
- Modules: 00 Python, 01 Data Summary and Data Presentation, 02 Distributions and Central Limit Theorem, 03 Hypothesis Testing, 04 Building Empirical Models. Later modules on design of experiments and response surfaces will follow the same pattern.

## Layout and naming

- `course-info/`, `reference/`, `assignments/NN-<module>/`, `lectures/NN-<module>/`, `project/`.
- Filenames: `<sort-key>_<topic>_<variant>.<ext>`, lowercase, hyphens inside components, one underscore between components. Sort key is `NN-k` for module and exercise, or an ISO date. Variants are exactly `task`, `solution`, `mine`, `template`. Reference and project documents carry a topic only.
- Topics reuse the instructor's own names for an item. Never keep Blackboard filenames, browser suffixes such as `(1)`, spaces or capitals.
- New material from Blackboard goes into the matching module folder under this convention and gets a row in the file index in `README.md`.

## Rules for notebooks

- `_task` and `_solution` notebooks are instructor files. Never edit, re-execute, fix or reorder their cells. Defects are recorded in the guide cell and in `README.md`, not patched.
- Work happens in `_mine` notebooks. Create one by copying the `_task` notebook. Seed random number generators in own work.
- Every notebook starts with a markdown cell headed `## Notebook guide` with the fields What, Module, Source, Role, Status, Pairs with, Textbook, Known issues, followed by a Walkthrough. Solution and `_mine` notebooks have a markdown cell beginning with `**Note:**` before each non-empty code cell. Keep this format when adding notebooks; update Status when work progresses.
- Explanations should teach the statistics, not only describe the code: name the distribution, the test, the degrees of freedom, and what the SciPy call computes.

## Rules for the project

- The project is a factorial and response-surface study of a gradient-boosted wafer-fault classifier on the UCI SECOM data set, with ROC-AUC as the response. The proposal is `project/proposal/project-proposal.pdf`; the variables, protocol, results and open items are in `project/README.md`.
- Keep the project at the level of a 3 ECTS course: textbook methods only, plain language for a reader who is not a machine-learning expert, no extra techniques. The detailed earlier version is in the history at commit `c0b0735`; do not bring its extras back.
- Analysis notebooks live in `project/notebooks/` named `NN_<topic>.ipynb` in execution order (`01_organize-data` to `05_optimum-and-test`) and share `project/notebooks/helpers.py`. Raw data in `project/data/raw/` (never edited), organized data files and cached runs in `project/data/processed/`, the organized data set as `project/data/secom-organized.zip`, figures and tables in `project/results/`, the report in `project/report/`.
- Evaluation protocol: the test runs (from 3 October 2008) are used once, at the end; every experiment scores a setting with 5-fold cross-validation on the development runs, with whole production days in one fold and all data preparation learned from the training folds only.
- Every figure or table used in the report is produced by a notebook in `project/notebooks/` and saved to `project/results/`, never pasted by hand. All figures and tables sit in the text next to their topic; there is no appendix.
- The report was generated once with `project/report/make_report.py` (every number read from `project/results/summary.json`, which the notebooks write) and is now edited directly in Word: `project/report/secom-doe-report.docx`. If an analysis changes after that, correct the affected numbers in the .docx by hand.
- Environment: `python -m venv .venv`, `pip install -r requirements.txt`, kernel name `secom-doe`. Model fits are cached in `project/data/processed/*-runs.csv` and reused when the same runs are asked again; delete a file to force a rerun.

## Writing style for prose in this repository

- American English spelling. No em dashes or en dashes; use a comma, a colon or a new sentence. No exclamation marks. No emojis.
- Short sentences. Formulas in LaTeX inside `$...$` in notebooks.

## Git

- Work directly on `main`. Commit in logical units with a descriptive subject line.
- Commits are authored by the repository owner. At the start of a session run:
  `git config user.name "Sulle-m"` and `git config user.email "sulaimanmalik0@gmail.com"`.
- Do not add tool attribution lines or model identifiers to commit messages.
- Push with `git push -u origin main`.

## Things to challenge

Act as a critical study partner rather than an agreeable assistant: point out when an approach is statistically weaker than an alternative, when a notebook claims something its code does not show, and when the project plan drifts from the six mandatory analyses in the report guidelines.
