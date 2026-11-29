"""Loading the raw SECOM file and splitting it in time."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DEV_FRACTION, RAW_CSV


@dataclass
class SecomData:
    """The SECOM data sorted by production time."""

    frame: pd.DataFrame          # Time, sensor columns '0'..'589', Pass/Fail
    X: np.ndarray                # sensor matrix, NaN where missing
    y: np.ndarray                # 1 = fail, 0 = pass
    time: pd.Series
    sensor_names: list[str]

    @property
    def n_dev(self) -> int:
        return int(round(DEV_FRACTION * len(self.y)))

    def dev(self) -> tuple[np.ndarray, np.ndarray]:
        """Oldest 80 percent of the runs: used for every designed experiment."""
        return self.X[: self.n_dev], self.y[: self.n_dev]

    def holdout(self) -> tuple[np.ndarray, np.ndarray]:
        """Newest 20 percent of the runs: touched once, for the final check."""
        return self.X[self.n_dev:], self.y[self.n_dev:]


def load_secom(path=RAW_CSV) -> SecomData:
    frame = pd.read_csv(path)
    frame["Time"] = pd.to_datetime(frame["Time"])
    # The file is not in time order. A stable sort keeps the original order of
    # the 33 runs that share a time stamp with another run.
    frame = frame.sort_values("Time", kind="mergesort").reset_index(drop=True)
    sensors = [c for c in frame.columns if c not in ("Time", "Pass/Fail")]
    X = frame[sensors].to_numpy(dtype=float)
    y = (frame["Pass/Fail"].to_numpy() == 1).astype(int)
    return SecomData(frame=frame, X=X, y=y, time=frame["Time"], sensor_names=sensors)
