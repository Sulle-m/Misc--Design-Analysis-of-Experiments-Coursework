"""Loading the raw SECOM file and splitting it in time.

The Kaggle export uci-secom.csv carries a known defect in its Time column: the
original UCI time stamps are day/month/year, and for every run whose day of the
month is 1 to 12 the export swapped day and month (19/07/2008 is correct as
2008-07-19, but 01/08/2008 became 2008-01-08). load_secom() repairs these stamps.
After the repair the stamps run from 2008-07-19 to 2008-10-17 and the rows of the
file are in time order (non-decreasing: some runs share a time stamp), which is checked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEV_FRACTION, RAW_CSV


@dataclass
class SecomData:
    """The SECOM data in time order."""

    frame: pd.DataFrame          # Time (repaired), sensor columns '0'..'589', Pass/Fail
    X: np.ndarray                # sensor matrix, NaN where missing
    y: np.ndarray                # 1 = fail, 0 = pass
    time: pd.Series
    sensor_names: list[str]
    n_repaired: int = 0          # time stamps whose day and month were swapped back

    @property
    def n_dev(self) -> int:
        return int(round(DEV_FRACTION * len(self.y)))

    def dev(self) -> tuple[np.ndarray, np.ndarray]:
        """Oldest 80 percent of the runs: used for every designed experiment."""
        return self.X[: self.n_dev], self.y[: self.n_dev]

    def holdout(self) -> tuple[np.ndarray, np.ndarray]:
        """Newest 20 percent of the runs: touched only for the final check."""
        return self.X[self.n_dev:], self.y[self.n_dev:]


def repair_time(parsed: pd.Series) -> tuple[pd.Series, int]:
    """Swap day and month back for every stamp whose parsed day of the month is 12 or less."""
    swapped = parsed.dt.day <= 12
    fixed = parsed.copy()
    fixed[swapped] = pd.to_datetime(dict(year=parsed[swapped].dt.year, month=parsed[swapped].dt.day,
                                         day=parsed[swapped].dt.month, hour=parsed[swapped].dt.hour,
                                         minute=parsed[swapped].dt.minute))
    return fixed, int(swapped.sum())


def load_secom(path=RAW_CSV) -> SecomData:
    frame = pd.read_csv(path)
    time, n_repaired = repair_time(pd.to_datetime(frame["Time"]))
    if not time.is_monotonic_increasing:
        raise ValueError("repaired time stamps are not in file order; check the raw file")
    frame["Time"] = time
    frame = frame.copy()  # consolidate the 592 column blocks that read_csv returns
    sensors = [c for c in frame.columns if c not in ("Time", "Pass/Fail")]
    X = frame[sensors].to_numpy(dtype=float)
    y = (frame["Pass/Fail"].to_numpy() == 1).astype(int)
    return SecomData(frame=frame, X=X, y=y, time=frame["Time"], sensor_names=sensors, n_repaired=n_repaired)
