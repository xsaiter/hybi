from __future__ import annotations
from dataclasses import dataclass

from typing import TypeAlias
import numpy as np

from hybi import lia as lia


@dataclass(frozen=True)
class PerceptronConvergenceResult:
    pass


@dataclass(frozen=True)
class TrainingSet:
    features: lia.Matrix
    desired_response: lia.Vector

    def is_valid(self) -> bool:
        _, m = self.features.shape
        nv = self.desired_response.shape
        return m == nv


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
