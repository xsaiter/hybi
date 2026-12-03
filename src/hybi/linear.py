from typing import TypeAlias
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix: TypeAlias = NDArray[np.float64]
Vector: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class PerceptronConvergenceResult:
    pass


@dataclass(frozen=True)
class TrainingSet:
    features: Matrix
    desired_response: Vector


class Perceptron:
    def __init__(self, eta: float = 1.0, max_epochs: int = 1000):
        self.eta = eta
        self.max_epochs = max_epochs
        pass

    def fit(self, trainingSet: TrainingSet):
        pass

    def predict(self):
        pass

    def verify_convergence(self) -> PerceptronConvergenceResult:
        pass
