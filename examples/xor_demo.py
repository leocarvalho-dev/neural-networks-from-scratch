import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.mlp import MultilayerPerceptron


def main() -> None:
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    model = MultilayerPerceptron(input_dim=2, hidden_dim=4, output_dim=1, seed=42)
    history = model.fit(X, y, epochs=5000, lr=1.0)

    probs = model.forward(X)
    preds = model.predict(X)

    print(f"Final loss: {history[-1]:.6f}")
    for inputs, prob, pred in zip(X, probs, preds):
        print(f"Input: {inputs.astype(int)} -> Prob: {prob[0]:.4f} | Pred: {pred[0]}")


if __name__ == "__main__":
    main()
