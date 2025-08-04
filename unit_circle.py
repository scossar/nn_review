import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

def generate_circle_data(n_samples=10, bounds=(-1.5, 1.5)):
    X = np.random.uniform(bounds[0], bounds[1], size=(n_samples, 2))
    distances_squared = np.sum(X**2, axis=1)
    y = (distances_squared <= 1).astype(int)

    return X, y

X, y = generate_circle_data()

X = X.T
y = y.reshape(1, -1)
print(X)
print(y)


