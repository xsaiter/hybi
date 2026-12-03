import numpy as np

from hybi.linear import Perceptron


def test_perceptron_init():
    model = Perceptron()
    assert model is not None
    assert hasattr(model, "fit")
