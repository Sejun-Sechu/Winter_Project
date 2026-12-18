import numpy as np
from modeling.model import fit_logistic, predict

def data_for_test(data):
    
    data = data.sort_values("Date").reset_index(drop=True)
    
    # chronological split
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

    #Plot loss
    #plt.plot(loss)
    #plt.xlabel("Iteration")
    #plt.ylabel("Binary Cross-Entropy Loss")
    #plt.title("Training Loss")
    #plt.show()