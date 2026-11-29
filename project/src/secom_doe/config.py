"""Paths, factor definitions and fixed settings shared by every notebook."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_DIR / "data" / "raw" / "uci-secom.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "results" / "figures"
TAB_DIR = PROJECT_DIR / "results" / "tables"
SUMMARY_JSON = PROJECT_DIR / "results" / "summary.json"

# ---------------------------------------------------------------- protocol constants
DEV_FRACTION = 0.80      # oldest 80 percent of runs form the development set
N_FOLDS = 5              # stratified folds inside one partition (one repetition)
MAX_MISSING = 0.50       # sensors missing in more than half of the training runs are dropped
ALPHA = 0.05             # significance level used throughout
N_JOBS = 4               # parallel workers for model fitting

# Partition seeds. One seed defines one random stratified 5-fold partition of the
# development set. Seeds are reused on purpose so that experiments share blocks.
BLOCK_SEEDS = (1, 2, 3)                      # screening, steepest ascent and CCD blocks
NOISE_SEEDS = tuple(range(1001, 1101))       # 100 partitions for the noise study
OFAT_SEEDS = tuple(range(2001, 2011))        # 10 partitions for the one-factor study
CONFIRM_SEEDS = tuple(range(3001, 3021))     # 20 fresh partitions for confirmation


@dataclass(frozen=True)
class Factor:
    """One hyperparameter studied as a design factor, coded on a log10 scale."""

    letter: str
    key: str          # parameter name used in the code
    label: str        # name used in tables and figures
    unit: str
    low: float
    high: float
    integer: bool
    short: str = ""   # compact name for small figure panels

    @property
    def center(self) -> float:
        """Geometric mean of the low and high level, the coded value 0."""
        return float(np.sqrt(self.low * self.high))

    @property
    def half_range(self) -> float:
        """Half the distance between the levels on the log10 scale."""
        return float((np.log10(self.high) - np.log10(self.low)) / 2)

    def to_natural(self, coded: float) -> float:
        value = 10 ** (np.log10(self.center) + coded * self.half_range)
        return float(round(value)) if self.integer else float(value)

    def to_coded(self, natural: float) -> float:
        return float((np.log10(natural) - np.log10(self.center)) / self.half_range)


FACTORS: tuple[Factor, ...] = (
    Factor("A", "learning_rate", "Learning rate", "-", 0.02, 0.20, False, "Learning rate"),
    Factor("B", "n_trees", "Number of trees", "trees", 100, 600, True, "Trees"),
    Factor("C", "max_leaves", "Maximum leaves per tree", "leaves", 8, 64, True, "Leaves per tree"),
    Factor("D", "top_k", "Sensors kept (top k)", "sensors", 30, 300, True, "Sensors kept"),
    Factor("E", "fail_weight", "Fail-class weight", "-", 1.0, 14.0, False, "Fail-class weight"),
)
LETTERS = tuple(f.letter for f in FACTORS)
BY_LETTER = {f.letter: f for f in FACTORS}

# scikit-learn defaults for HistGradientBoostingClassifier, used as the reference
# configuration ("default") in the comparisons. top_k = all usable sensors.
DEFAULT_SETTINGS = {"learning_rate": 0.1, "n_trees": 100, "max_leaves": 31, "top_k": None, "fail_weight": 1.0}
