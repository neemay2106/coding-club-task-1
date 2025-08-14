import numpy as np

class LinearRegressionModel:
    def __init__(self):
        self.theta = None #optimal weight

    def fit(self, X, y):
        X_t = np.hstack([np.ones((X.shape[0], 1)), X])#
        # adding bais parameter
        self.theta = np.linalg.pinv(X_t) @ y
        # theta through pseudo inverse
    def predict(self, X):
        X_t = np.hstack([np.ones((X.shape[0], 1)), X])
        return X_t @ self.theta # getting predicted values

    def score(self, X, y):
        y_pred = self.predict(X)
        mse = np.mean((y_pred - y)**2)
        return mse





