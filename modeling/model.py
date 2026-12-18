import numpy as np

def sigmoid(z):
    return 1/(1 + np.exp(-z))

def fit_logistic(X, y, lr=0.01, steps=1000):
    N, d = X.shape
    w = np.zeros(d)
    b = 0.0
    loss = []
    eps = 1e-12
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        err = p - y
        #Binary cross entropy
        loss.append(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
        #gradients
        dw = (X.T @ err)/N
        db = np.mean(err)
        #gradient descent
        w -= lr*dw
        b -= lr*db
    return w, b, loss

def predict_prob(X, w, b):
    return sigmoid(X @ w + b)

def predict(X, w, b, threshold=0.5):
    return (predict_prob(X, w, b) >= threshold).astype(int)

def predict_from_data(data):

    data = data.sort_values("Date").reset_index(drop=True)

    train = data.iloc[:-1].dropna(subset=["y"])
    X_train = train.drop(columns=["y", "Date"]).values
    y_train = train["y"].values
    the_day = data.iloc[-1:].drop(columns=["y", "Date"]).values

    #standardisation using training stats only
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1
    
    X_train = (X_train - mean) / std
    the_day = (the_day - mean) / std

    w, b, _ = fit_logistic(X_train, y_train)

    return predict_prob(the_day, w, b).tolist()


# data = data.sort_values("Date").reset_index(drop=True)
# chronological split
# cut = int(len(data) * 0.8)

# train = data.iloc[:cut]
# test = data.iloc[cut:]

# X_train = train.drop(columns=["y", "Date"]).values
# y_train = train["y"].values

# X_test = test.drop(columns=["y", "Date"]).values
# y_test  = test["y"].values

# standardisation using training stats only
# mean = X_train.mean(axis=0)
# std = X_train.std(axis=0)
# std[std == 0] = 1

# X_train = (X_train - mean) / std
# X_test = (X_test - mean) / std

# Train
# w, b, loss = fit_logistic(X_train, y_train)

# Test predictions
# pred = predict(X_test, w, b)

# Plot loss
# plt.plot(loss)
# plt.xlabel("Iteration")
# plt.ylabel("Binary Cross-Entropy Loss")
# plt.title("Training Loss")
# plt.show()
