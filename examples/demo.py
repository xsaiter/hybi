import numpy as np
from hybi.linear import Perceptron


def main():
    model = Perceptron()
    model.fit()
    print("Ready:", model)


if __name__ == "__main__":
    main()
