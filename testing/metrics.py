import numpy as np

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
    return prec if (tp+fp) > 0 else 0.0

def recall(y,pred):
    tp, tn, fp, fn = confusion(y,pred)
    recal = tp/(tp+fn)
    return recal if (tp+fn) > 0 else 0.0   
