# trackrl

"""Shared helpers for generation and analysis."""

from __future__ import annotations

import math
import argparse
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tqdm import tqdm


class ProgressReader:
    """File wrapper that advances a tqdm byte counter as dill reads."""

    def __init__(self, file_obj, progress: tqdm) -> None:
        self.file_obj = file_obj
        self.progress = progress

    def read(self, size: int = -1) -> bytes:
        data = self.file_obj.read(size)
        self.progress.update(len(data))
        return data

    def readline(self, size: int = -1) -> bytes:
        data = self.file_obj.readline(size)
        self.progress.update(len(data))
        return data

def to_jsonable(value):
    import numpy as np

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, type):
        return value.__name__
    return repr(value)

def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number

def finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

def finite_int(value: object) -> int | None:
    number = finite_float(value)
    if number is None:
        return None
    return int(number)

def row_int(row, field):
    try:
        return int(float(row.get(field) or 0))
    except (TypeError, ValueError):
        return 0

def percentage(count: int | float, total: int | float) -> float:
    return 100.0 * count / total if total else math.nan

def mean_stdev(vals):
    vals = [float(v) for v in vals]
    mean = sum(vals) / len(vals)
    stdev = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, stdev

def confidence_interval(values):
    avg = sum(values) / len(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    if len(values) > 1 and stdev > 0:
        import numpy as np
        import scipy.stats as st

        ci_low, ci_high = st.t.interval(confidence=0.95, df=len(values) - 1, loc=np.mean(values), scale=st.sem(values))
    else:
        ci_low = ci_high = avg
    return avg, stdev, ci_low, ci_high
