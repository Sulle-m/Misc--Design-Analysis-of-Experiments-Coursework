"""Analysis code for the SECOM factorial and response-surface project.

Modules
-------
config    paths, factor definitions, seeds and constants
data      loading the raw SECOM file and the time-ordered development/holdout split
model     the classifier pipeline and the cross-validated ROC-AUC evaluator with caching
design    factor coding and design generators (factorial, fractions, CCD, steepest ascent)
analysis  effect estimation, ANOVA, regression intervals, probability-plot statistics
plots     the shared figure style and helpers
"""
