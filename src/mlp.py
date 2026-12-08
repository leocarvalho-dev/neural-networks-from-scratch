import numpy as np


class MultilayerPerceptron:
    """Two-layer Multilayer Perceptron trained with gradient descent."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int = 1, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, output_dim))
        self.b2 = np.zeros((1, output_dim))

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self._sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self._sigmoid(self.z2)
        return self.a2

    @staticmethod
    def compute_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        eps = 1e-12
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
        return float(-np.mean(
            y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
        ))

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 5000, lr: float = 1.0) -> list[float]:
        m = X.shape[0]
        loss_history = []

        for _ in range(epochs):
            y_pred = self.forward(X)
            loss_history.append(self.compute_loss(y, y_pred))

            # Backpropagation (Binary Cross-Entropy + Sigmoid)
            dz2 = (y_pred - y) / m
            dW2 = self.a1.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)

            da1 = dz2 @ self.W2.T
            dz1 = da1 * (self.a1 * (1.0 - self.a1))
            dW1 = X.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)

            # Parameter update
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

        return loss_history

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.forward(X) >= threshold).astype(int)
