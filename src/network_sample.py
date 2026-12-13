import numpy as np


def network(random, size, reversible):
    weights = random.uniform(.4, 1.6, size=(size, size)) / (size - 1)
    if reversible:
        weights = (weights + weights.T) / 2
    weights /= random.uniform(.8, 1.2, size=(size, 1))
    generator = weights - np.diag(weights.sum(axis=1))
    rates = np.geomspace(.45, 16., size) * random.uniform(.96, 1.04, size)
    permutation = random.permutation(size)
    return generator[permutation][:, permutation], rates[permutation]
