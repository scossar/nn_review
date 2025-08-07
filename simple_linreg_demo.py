# copied here for reference
import numpy as np
import copy

np.random.seed(23)

X = np.linspace(0, 10, 100).reshape(1, -1)
Y = 2*X + 3 + np.random.normal(0, 0.5, 100)
# Y = 2*X + 3

# X.shape (n_x, m), Y.shape (1, m)
print(f"X.shape: {X.shape}, Y.shape: {Y.shape}")

def initialize_with_zeros(dim):
    w = np.zeros((dim, 1))
    b = 0.
    return w, b

def propagate(w, b, X, Y):
    m = X.shape[1]

    Z = np.dot(w.T, X) + b

    cost = (1 / (2*m)) * np.sum((Z - Y) **2)
    dw = (1 / m) * np.dot(X, (Z - Y).T)
    db = (1 / m) * np.sum(Z - Y)

    grads = {"dw": dw, "db": db}

    return grads, cost

def optimize(w, b, X, Y, num_iterations=100,
             learning_rate=0.009, print_cost=False):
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
                print("Cost after iteration %i: %f" % (i, cost))

    params = {"w": w,
              "b": b}

    grads = {"dw": dw,
             "db": db}

    return params, grads, costs

def predict(w, b, X):
    # w = w.reshape(X.shape[0], 1)
    Z = np.dot(w.T, X) + b

    return Z

def model(X, Y, num_iterations=1000, learning_rate=0.01, print_cost=False):
    w, b = initialize_with_zeros(X.shape[0])
    params, grads, costs = optimize(
        w, b, X, Y, num_iterations, learning_rate, print_cost=print_cost
    )
    w = params["w"]
    b = params["b"]

    d = {
        "costs": costs,
        "w": w,
        "b": b
    }

    return d

data = model(X, Y, num_iterations=5000, learning_rate=0.01, print_cost=True)

w = data["w"][0][0]
b = data["b"]

print(f"w: {w}\nb: {b}")
