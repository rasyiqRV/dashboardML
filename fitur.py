import numpy as np

SKEW = ["pixels_areas", "x_perimeter", "y_perimeter", "sum_of_luminosity"]

def tambah_fitur(X):
    X = X.copy()
    X["lebar"] = X["x_maximum"] - X["x_minimum"]
    X["tinggi"] = X["y_maximum"] - X["y_minimum"]
    X[SKEW] = np.log1p(X[SKEW])
    return X
