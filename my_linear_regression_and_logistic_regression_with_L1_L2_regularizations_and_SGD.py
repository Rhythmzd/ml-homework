import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from matplotlib.colors import ListedColormap


class MyOwnLinearRegression:
    def __init__(self, learning_rate=0.0001, n_iters=30000, regularization=None, reg_lambda=0.01, use_sgd=False):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.regularization = regularization  # 'l1', 'l2', 'l1_l2', or None
        self.reg_lambda = reg_lambda
        self.use_sgd = use_sgd
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # init parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        if self.use_sgd:
            # Stochastic Gradient Descent
            for epoch in range(self.n_iters):
                # Shuffle data for SGD
                indices = np.random.permutation(n_samples)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                
                epoch_loss = 0
                for i in range(n_samples):
                    # Single sample
                    xi = X_shuffled[i:i+1]
                    yi = y_shuffled[i:i+1]
                    
                    # approximate y with linear combination of weights and x, plus bias
                    y_predicted = np.dot(xi, self.weights) + self.bias

                    # compute gradients
                    dw = (1 / 1) * np.dot(xi.T, (y_predicted - yi))
                    db = (1 / 1) * np.sum(y_predicted - yi)
                    
                    # Add regularization
                    if self.regularization == 'l1':
                        dw += self.reg_lambda * np.sign(self.weights)
                    elif self.regularization == 'l2':
                        dw += 2 * self.reg_lambda * self.weights
                    elif self.regularization == 'l1_l2':
                        dw += self.reg_lambda * np.sign(self.weights) + 2 * self.reg_lambda * self.weights
                    
                    # update parameters
                    self.weights = self.weights - self.lr * dw.flatten()
                    self.bias = self.bias - self.lr * db
                    
                    # Calculate sample loss
                    sample_loss = (y_predicted - yi) ** 2
                    if self.regularization == 'l1':
                        sample_loss += self.reg_lambda * np.sum(np.abs(self.weights))
                    elif self.regularization == 'l2':
                        sample_loss += self.reg_lambda * np.sum(self.weights ** 2)
                    elif self.regularization == 'l1_l2':
                        sample_loss += self.reg_lambda * np.sum(np.abs(self.weights)) + self.reg_lambda * np.sum(self.weights ** 2)
                    
                    epoch_loss += sample_loss
                
                # Average loss for the epoch
                avg_loss = epoch_loss / n_samples
                self.loss_history.append(avg_loss)
                
                if epoch % 1000 == 0:
                    print(f"SGD Epoch {epoch}, Loss: {avg_loss:.4f}")
        else:
            # Batch Gradient Descent
            for epoch in range(self.n_iters):
                # approximate y with linear combination of weights and x, plus bias
                y_predicted = np.dot(X, self.weights) + self.bias

                # compute gradients
                dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
                db = (1 / n_samples) * np.sum(y_predicted - y)
                
                # Add regularization
                if self.regularization == 'l1':
                    dw += self.reg_lambda * np.sign(self.weights)
                elif self.regularization == 'l2':
                    dw += 2 * self.reg_lambda * self.weights
                elif self.regularization == 'l1_l2':
                    dw += self.reg_lambda * np.sign(self.weights) + 2 * self.reg_lambda * self.weights
                
                # update parameters
                self.weights = self.weights - self.lr * dw
                self.bias = self.bias - self.lr * db
                
                # Calculate loss
                loss = np.mean((y - y_predicted) ** 2)
                if self.regularization == 'l1':
                    loss += self.reg_lambda * np.sum(np.abs(self.weights))
                elif self.regularization == 'l2':
                    loss += self.reg_lambda * np.sum(self.weights ** 2)
                elif self.regularization == 'l1_l2':
                    loss += self.reg_lambda * np.sum(np.abs(self.weights)) + self.reg_lambda * np.sum(self.weights ** 2)
                
                self.loss_history.append(loss)
                
                if epoch % 1000 == 0:
                    print(f"BGD Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted


class LogisticRegressionGD:
    def __init__(self, learning_rate=0.001, n_iters=1000, regularization=None, reg_lambda=0.01, use_sgd=False):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.regularization = regularization  # 'l1', 'l2', 'l1_l2', or None
        self.reg_lambda = reg_lambda
        self.use_sgd = use_sgd
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # init parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        if self.use_sgd:
            # Stochastic Gradient Descent
            for epoch in range(self.n_iters):
                # Shuffle data for SGD
                indices = np.random.permutation(n_samples)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                
                epoch_loss = 0
                for i in range(n_samples):
                    # Single sample
                    xi = X_shuffled[i:i+1]
                    yi = y_shuffled[i:i+1]
                    
                    # approximate y with linear combination of weights and x, plus bias
                    linear_model = np.dot(xi, self.weights) + self.bias
                    # apply sigmoid function
                    y_predicted = self._sigmoid(linear_model)

                    # compute gradients
                    dw = (1 / 1) * np.dot(xi.T, (y_predicted - yi))
                    db = (1 / 1) * np.sum(y_predicted - yi)
                    
                    # Add regularization
                    if self.regularization == 'l1':
                        dw += self.reg_lambda * np.sign(self.weights)
                    elif self.regularization == 'l2':
                        dw += 2 * self.reg_lambda * self.weights
                    elif self.regularization == 'l1_l2':
                        dw += self.reg_lambda * np.sign(self.weights) + 2 * self.reg_lambda * self.weights
                    
                    # update parameters
                    self.weights -= self.lr * dw.flatten()
                    self.bias -= self.lr * db
                    
                    # Calculate sample loss
                    sample_loss = - (yi * np.log(y_predicted + 1e-15) + (1 - yi) * np.log(1 - y_predicted + 1e-15))
                    if self.regularization == 'l1':
                        sample_loss += self.reg_lambda * np.sum(np.abs(self.weights))
                    elif self.regularization == 'l2':
                        sample_loss += self.reg_lambda * np.sum(self.weights ** 2)
                    elif self.regularization == 'l1_l2':
                        sample_loss += self.reg_lambda * np.sum(np.abs(self.weights)) + self.reg_lambda * np.sum(self.weights ** 2)
                    
                    epoch_loss += sample_loss
                
                # Average loss for the epoch
                avg_loss = epoch_loss / n_samples
                self.loss_history.append(avg_loss)
                
                if epoch % 100 == 0:
                    print(f"SGD Epoch {epoch}, Loss: {avg_loss:.4f}")
        else:
            # Batch Gradient Descent
            for epoch in range(self.n_iters):
                # approximate y with linear combination of weights and x, plus bias
                linear_model = np.dot(X, self.weights) + self.bias
                # apply sigmoid function
                y_predicted = self._sigmoid(linear_model)

                # compute gradients
                dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
                db = (1 / n_samples) * np.sum(y_predicted - y)
                
                # Add regularization
                if self.regularization == 'l1':
                    dw += self.reg_lambda * np.sign(self.weights)
                elif self.regularization == 'l2':
                    dw += 2 * self.reg_lambda * self.weights
                elif self.regularization == 'l1_l2':
                    dw += self.reg_lambda * np.sign(self.weights) + 2 * self.reg_lambda * self.weights
                
                # update parameters
                self.weights -= self.lr * dw
                self.bias -= self.lr * db
                
                # Calculate loss
                loss = -np.mean(y * np.log(y_predicted + 1e-15) + (1 - y) * np.log(1 - y_predicted + 1e-15))
                if self.regularization == 'l1':
                    loss += self.reg_lambda * np.sum(np.abs(self.weights))
                elif self.regularization == 'l2':
                    loss += self.reg_lambda * np.sum(self.weights ** 2)
                elif self.regularization == 'l1_l2':
                    loss += self.reg_lambda * np.sum(np.abs(self.weights)) + self.reg_lambda * np.sum(self.weights ** 2)
                
                self.loss_history.append(loss)
                
                if epoch % 100 == 0:
                    print(f"BGD Epoch {epoch}, Loss: {loss:.4f}")

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
        return np.array(y_predicted_cls)

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))


def run_my_own_logistic_regression():
    # =========================
    # Load dataset
    # =========================

    data = pd.read_csv("Social_Network_Ads.csv")

    X_raw = data[["Age", "EstimatedSalary"]].values
    y = data["Purchased"].values

    # =========================
    # Feature Scaling
    # =========================

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # =========================
    # Train/Test Split
    # =========================

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=0
    )

    X_train_raw, X_test_raw, _, _ = train_test_split(
        X_raw, y, test_size=0.25, random_state=0
    )

    # =========================
    # Test different configurations
    # =========================
    
    print("=== Testing with Batch Gradient Descent ===")
    for reg in [None, 'l1', 'l2', 'l1_l2']:
        print(f"\n--- Testing with {reg} regularization ---")
        model = LogisticRegressionGD(learning_rate=0.01, n_iters=1000, regularization=reg, reg_lambda=0.01, use_sgd=False)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.4f}")
        
        # Visualization
        visualize_logistic_results(model, X_test, y_test, X_test_raw, scaler, f"BGD - {reg} regularization")

    print("\n=== Testing with Stochastic Gradient Descent ===")
    for reg in [None, 'l1', 'l2', 'l1_l2']:
        print(f"\n--- Testing with {reg} regularization ---")
        model = LogisticRegressionGD(learning_rate=0.01, n_iters=1000, regularization=reg, reg_lambda=0.01, use_sgd=True)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.4f}")
        
        # Visualization
        visualize_logistic_results(model, X_test, y_test, X_test_raw, scaler, f"SGD - {reg} regularization")


def visualize_logistic_results(model, X_test, y_test, X_test_raw, scaler, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    cmap = ListedColormap(("red", "green"))
    colors = ["red", "green"]

    # =========================================================
    # LEFT SUBPLOT : SCALED FEATURES
    # =========================================================

    ax = axes[0]

    X_set, y_set = X_test, y_test

    x_min, x_max = X_set[:, 0].min() - 1, X_set[:, 0].max() + 1
    y_min, y_max = X_set[:, 1].min() - 1, X_set[:, 1].max() + 1

    X1, X2 = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))

    grid = np.c_[X1.ravel(), X2.ravel()]
    Z = model.predict(grid).reshape(X1.shape)

    ax.contourf(X1, X2, Z, alpha=0.75, cmap=cmap)

    for i, label in enumerate(np.unique(y_set)):
        ax.scatter(
            X_set[y_set == label, 0],
            X_set[y_set == label, 1],
            color=colors[i],
            label=label,
        )

    ax.set_title(f"Scaled Features - {title}")
    ax.set_xlabel("Age (Standardized)")
    ax.set_ylabel("Estimated Salary (Standardized)")
    ax.legend()

    # =========================================================
    # RIGHT SUBPLOT : ORIGINAL FEATURES
    # =========================================================

    ax = axes[1]

    X_set, y_set = X_test_raw, y_test

    x_min, x_max = X_set[:, 0].min() - 5, X_set[:, 0].max() + 5
    y_min, y_max = X_set[:, 1].min() - 10000, X_set[:, 1].max() + 10000

    X1, X2 = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))

    grid_raw = np.c_[X1.ravel(), X2.ravel()]

    # transform before prediction
    grid_scaled = scaler.transform(grid_raw)

    Z = model.predict(grid_scaled).reshape(X1.shape)

    ax.contourf(X1, X2, Z, alpha=0.75, cmap=cmap)

    for i, label in enumerate(np.unique(y_set)):
        ax.scatter(
            X_set[y_set == label, 0],
            X_set[y_set == label, 1],
            color=colors[i],
            label=label,
        )

    ax.set_title(f"Original Features - {title}")
    ax.set_xlabel("Age")
    ax.set_ylabel("Estimated Salary")
    ax.legend()

    plt.tight_layout()
    plt.show()


def run_my_own_linear_regression():
    dataset = pd.read_csv("Salary_Data.csv")

    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    # =========================
    # Train/Test split
    # =========================

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 / 3, random_state=0
    )

    # =========================
    # Test different configurations
    # =========================
    
    print("=== Testing with Batch Gradient Descent ===")
    for reg in [None, 'l1', 'l2', 'l1_l2']:
        print(f"\n--- Testing with {reg} regularization ---")
        model = MyOwnLinearRegression(learning_rate=0.01, n_iters=30000, regularization=reg, reg_lambda=0.01, use_sgd=False)
        model.fit(X_train, y_train)
        
        # Calculate MSE
        y_pred = model.predict(X_test)
        mse = np.mean((y_test - y_pred) ** 2)
        print(f"Test MSE: {mse:.4f}")
        
        # Visualization
        visualize_linear_results(model, X_train, y_train, X_test, y_test, f"BGD - {reg} regularization")

    print("\n=== Testing with Stochastic Gradient Descent ===")
    for reg in [None, 'l1', 'l2', 'l1_l2']:
        print(f"\n--- Testing with {reg} regularization ---")
        model = MyOwnLinearRegression(learning_rate=0.01, n_iters=30000, regularization=reg, reg_lambda=0.01, use_sgd=True)
        model.fit(X_train, y_train)
        
        # Calculate MSE
        y_pred = model.predict(X_test)
        mse = np.mean((y_test - y_pred) ** 2)
        print(f"Test MSE: {mse:.4f}")
        
        # Visualization
        visualize_linear_results(model, X_train, y_train, X_test, y_test, f"SGD - {reg} regularization")


def visualize_linear_results(model, X_train, y_train, X_test, y_test, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # ====================================
    # LEFT : Training set
    # ====================================

    ax = axes[0]

    ax.scatter(X_train, y_train, color="red")

    # regression line
    X_line = np.linspace(X_train.min(), X_train.max(), 100).reshape(-1, 1)
    y_line = model.predict(X_line)

    ax.plot(X_line, y_line, color="blue")

    ax.set_title(f"Salary vs Experience (Training set) - {title}")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")

    # ====================================
    # RIGHT : Test set
    # ====================================

    ax = axes[1]

    ax.scatter(X_test, y_test, color="red")

    # same regression line
    ax.plot(X_line, y_line, color="blue")

    ax.set_title(f"Salary vs Experience (Test set) - {title}")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("=== Linear Regression with L1/L2 Regularization and SGD ===")
    run_my_own_linear_regression()
    
    print("\n=== Logistic Regression with L1/L2 Regularization and SGD ===")
    run_my_own_logistic_regression()
