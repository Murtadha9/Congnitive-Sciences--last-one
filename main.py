import numpy as np
import matplotlib.pyplot as plt


#np.random.seed(0)

class DeltaPerceptron:
    def __init__(self, eta=0.1, bias=1, threshold=0):
        self.eta = eta
        self.bias = bias
        self.threshold = threshold
        self.W = np.random.rand(3) * 40 # w1, w2, w3

    def sign(self, x):
        return np.where(x >= 0, 1, -1)

    def train(self, X, Y, T, epochs=100):
        for _ in range(epochs):
            for i in range(len(T)):
                x_vec = np.array([X[i], Y[i], self.bias])
                I = np.dot(self.W, x_vec)
                y = self.sign(I - self.threshold)
                error = T[i] - y
                dW = self.eta * error * x_vec
                self.W += dW

    def predict(self, X, Y):
        outputs = []
        for i in range(len(X)):
            x_vec = np.array([X[i], Y[i], self.bias])
            I = np.dot(self.W, x_vec)
            outputs.append(self.sign(I - self.threshold))
        return np.array(outputs)




# slope and intercept
a = 4 * np.random.rand() - 2
b = 4 * np.random.rand() - 2

# line
X_range = np.array([-20, 20])
Y_line = a * X_range + b

# training data
L_tr = 10
X_tr = 40 * np.random.rand(L_tr) - 20
Y_tr = 40 * np.random.rand(L_tr) - 20

# target
T_tr = np.where(Y_tr >= a * X_tr + b, 1, -1)



model = DeltaPerceptron(eta=0.1)
model.train(X_tr, Y_tr, T_tr, epochs=100)
Y_pred = model.predict(X_tr, Y_tr)



plt.figure(figsize=(10,5))

# training plot
plt.subplot(121)
plt.plot(X_range, Y_line, 'g', linewidth=2)

plt.scatter(X_tr[Y_pred==1], Y_tr[Y_pred==1], c='b')
plt.scatter(X_tr[Y_pred==-1], Y_tr[Y_pred==-1], c='r')
plt.title("Training Set")

# test data
L_ts = 10
X_ts = 40 * np.random.rand(L_ts) - 20
Y_ts = 40 * np.random.rand(L_ts) - 20
Y_test = model.predict(X_ts, Y_ts)

plt.subplot(122)
plt.plot(X_range, Y_line, 'g', linewidth=2)
plt.scatter(X_ts[Y_test==1], Y_ts[Y_test==1], c='r')
plt.scatter(X_ts[Y_test==-1], Y_ts[Y_test==-1], c='b')
plt.title("Test Set")

plt.show()
