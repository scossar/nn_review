import numpy as np
import copy
import matplotlib.pyplot as plt

np.random.seed(42)

def load_planar_dataset():
    m = 400  # number of examples
    N = int(m/2)  # number of points per class
    D = 2  # dimensionality
    X = np.zeros((m, D))  # data matrix where each row is a single example
    # labels vector (0 for red, 1 for blue)
    Y = np.zeros((m, 1), dtype='uint8')
    a = 4  # maximum ray of the flower

    for j in range(2):
        ix = range(N*j, N*(j+1))
        t = np.linspace(j*3.12, (j+1)*3.12, N) + \
            np.random.randn(N)*0.2  # theta
        r = a*np.sin(4*t) + np.random.randn(N)*0.2  # radius
        X[ix] = np.c_[r*np.sin(t), r*np.cos(t)]
        Y[ix] = j

    X = X.T
    Y = Y.T

    return X, Y

X, Y = load_planar_dataset()

print(f"X.shape{X.shape}, Y.shape{Y.shape}")

# colors = np.array(["yellow" if y == 0 else "blue" for y in Y[0]])
# plt.scatter(X[0, :], X[1, :], c=colors, s=40, cmap=plt.cm.Spectral)
# plt.show()

def initialize_with_zeros(n_x):
    w = np.zeros((n_x, 1))
    b = 0.

    return w, b


def propagate(w, b, X, Y):
    m = X.shape[1]

    Z = np.dot(w.T, X) + b
    cost = (1 / (2*m)) * np.sum((Z - Y)**2)

    dw = (1 / m) * np.dot(X, (Z - Y).T)
    db = (1 / m) * np.sum(Z - Y)

    grads = {"dw": dw, "db": db}

    return grads, cost

def optimize(w, b, X, Y, num_iterations=100,
             learning_rate=0.001, print_cost=False):

    w = copy.deepcopy(w)
    b = copy.deepcopy(b)
    costs = []

    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)
        dw = grads["dw"]
        db = grads["db"]
        w = w - learning_rate * dw
        b = b - learning_rate * db

        if i % 100 == 0:
            costs.append(cost)
            if print_cost:
                print(f"Iteration: {i}, Cost: {cost}")

    params = {"w": w, "b": b}
    grads = {"dw": dw, "db": db}

    return params, grads, costs

def model(X, Y, num_iterations=1000, learning_rate=0.001, print_cost=False):
    w, b = initialize_with_zeros(X.shape[0])
    params, grads, costs = optimize(
        w, b, X, Y, num_iterations, learning_rate, print_cost
    )

    w = params["w"]
    b = params["b"]
    d = {
        "costs": costs,
        "w": w,
        "b": b
    }
    return d

data = model(X, Y, num_iterations=50000, learning_rate=0.001, print_cost=True)

w = data["w"][0][0]
b = data["b"]

print(f"w: {w}\nb:{b}")

