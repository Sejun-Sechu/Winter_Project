import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression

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

def accuracy(y, pred):
    return np.mean(pred == y)

def confusion(y, pred):
    tp = np.sum((pred == 1) & (y == 1))
    tn = np.sum((pred == 0) & (y == 0))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    return tp, tn, fp, fn

def precision(y, pred):
    tp, tn, fp, fn = confusion(y,pred)
    prec =  tp/(tp+fp)
    return prec

def recall(y,pred):
    tp, tn, fp, fn = confusion(y,pred)
    recal = tp/(tp+fn)
    return recal

data = data.sort_values("Date").reset_index(drop=True)
#chronological split
cut = int(len(data) * 0.8)

train = data.iloc[:cut]
test = data.iloc[cut:]

X_train = train.drop(columns=["y", "Date"]).values
y_train = train["y"].values

X_test = test.drop(columns=["y", "Date"]).values
y_test  = test["y"].values

#standardisation using training stats only
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

#Train
w, b, loss = fit_logistic(X_train, y_train)

#Test predictions
pred = predict(X_test, w, b)

#Evaluation
print("Test accuracy:", accuracy(y_test, pred))
print("Test precision:", precision(y_test, pred))
print("Test recall:",recall(y_test, pred))

#Plot loss
plt.plot(loss)
plt.xlabel("Iteration")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training Loss")
plt.show()