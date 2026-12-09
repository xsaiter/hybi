from __future__ import annotations

from typing import TypeAlias
import numpy as np

Matrix: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.float64]]
Vector: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]


def n_rows(m: Matrix) -> int:
    return m.shape[0]


def n_cols(m: Matrix) -> int:
    return m.shape[1]


def n_size(v: Vector) -> int:
    return v.shape[0]
