"""
Candidate linear & probabilistic NLP classifiers and Platt probability calibrator
for benchmarking on the TruthLens validation dataset.
All implementations use pure Python standard library math for reproducible inference.
"""

import math
from typing import Dict, List, Any


def sigmoid(z: float) -> float:
    if z >= 0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


class MultinomialNBClassifier:
    """Multinomial Naive Bayes over TF-IDF weights (y=1 FAKE, y=0 REAL)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.feature_log_odds: List[float] = []
        self.log_prior_odds: float = 0.0

    def fit(self, vectors: List[Dict[int, float]], labels: List[int], n_features: int) -> "MultinomialNBClassifier":
        sum_real = [0.0] * n_features
        sum_fake = [0.0] * n_features
        total_real_weight = 0.0
        total_fake_weight = 0.0
        n_real = 0
        n_fake = 0

        for vec, y in zip(vectors, labels):
            if y == 1:
                n_fake += 1
                for idx, val in vec.items():
                    sum_fake[idx] += val
                    total_fake_weight += val
            else:
                n_real += 1
                for idx, val in vec.items():
                    sum_real[idx] += val
                    total_real_weight += val

        denom_fake = total_fake_weight + self.alpha * n_features
        denom_real = total_real_weight + self.alpha * n_features

        self.feature_log_odds = [
            math.log((sum_fake[i] + self.alpha) / denom_fake)
            - math.log((sum_real[i] + self.alpha) / denom_real)
            for i in range(n_features)
        ]
        self.log_prior_odds = math.log((n_fake + 1e-6) / (n_real + 1e-6))
        return self

    def decision_function(self, vec: Dict[int, float]) -> float:
        z = self.log_prior_odds
        for idx, val in vec.items():
            if idx < len(self.feature_log_odds):
                z += self.feature_log_odds[idx] * val
        return z

    def predict_proba_fake_raw(self, vec: Dict[int, float]) -> float:
        return sigmoid(self.decision_function(vec))

    def get_feature_weights(self) -> List[float]:
        return self.feature_log_odds

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "multinomial_nb",
            "alpha": self.alpha,
            "feature_log_odds": self.feature_log_odds,
            "log_prior_odds": self.log_prior_odds,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultinomialNBClassifier":
        obj = cls(alpha=float(data.get("alpha", 1.0)))
        obj.feature_log_odds = [float(x) for x in data["feature_log_odds"]]
        obj.log_prior_odds = float(data["log_prior_odds"])
        return obj


class LinearSVMClassifier:
    """L2-regularized Linear Support Vector Machine (smooth squared-hinge loss)."""

    def __init__(self, learning_rate: float = 0.5, l2_reg: float = 0.002, epochs: int = 1000, momentum: float = 0.8):
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.momentum = momentum
        self.weights: List[float] = []
        self.bias: float = 0.0

    def fit(self, vectors: List[Dict[int, float]], labels: List[int], n_features: int) -> "LinearSVMClassifier":
        self.weights = [0.0] * n_features
        self.bias = 0.0
        n_samples = len(vectors)
        if n_samples == 0:
            return self

        vel_w = [0.0] * n_features
        vel_b = 0.0
        inv_n = 1.0 / n_samples

        for _ in range(self.epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0

            for vec, y in zip(vectors, labels):
                target = 1.0 if y == 1 else -1.0
                margin = self.bias
                for idx, val in vec.items():
                    margin += self.weights[idx] * val
                hinge = 1.0 - target * margin
                if hinge > 0.0:
                    err = -2.0 * target * hinge
                    grad_b += err
                    for idx, val in vec.items():
                        grad_w[idx] += err * val

            g_b = grad_b * inv_n
            vel_b = self.momentum * vel_b - self.learning_rate * g_b
            self.bias += vel_b

            max_grad = abs(g_b)
            for idx in range(n_features):
                g_i = grad_w[idx] * inv_n + self.l2_reg * self.weights[idx]
                if abs(g_i) > max_grad:
                    max_grad = abs(g_i)
                vel_w[idx] = self.momentum * vel_w[idx] - self.learning_rate * g_i
                self.weights[idx] += vel_w[idx]

            if max_grad < 1e-5:
                break

        return self

    def decision_function(self, vec: Dict[int, float]) -> float:
        z = self.bias
        for idx, val in vec.items():
            if idx < len(self.weights):
                z += self.weights[idx] * val
        return z

    def predict_proba_fake_raw(self, vec: Dict[int, float]) -> float:
        return sigmoid(self.decision_function(vec))

    def get_feature_weights(self) -> List[float]:
        return self.weights

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "linear_svm",
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "epochs": self.epochs,
            "momentum": self.momentum,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LinearSVMClassifier":
        obj = cls(
            learning_rate=float(data.get("learning_rate", 0.5)),
            l2_reg=float(data.get("l2_reg", 0.002)),
            epochs=int(data.get("epochs", 1000)),
            momentum=float(data.get("momentum", 0.8)),
        )
        obj.weights = [float(x) for x in data["weights"]]
        obj.bias = float(data["bias"])
        return obj


class PlattCalibrator:
    """
    Fits a 1D logistic calibration mapping p_cal = sigmoid(scale * z + shift)
    on held-out validation decision scores z to ensure calibrated probabilities.
    """

    def __init__(self, scale: float = 1.0, shift: float = 0.0):
        self.scale = scale
        self.shift = shift

    def fit(self, logits: List[float], labels: List[int], l2_reg: float = 0.08) -> "PlattCalibrator":
        n = len(logits)
        if n == 0:
            return self

        n_pos = sum(1 for y in labels if y == 1)
        n_neg = n - n_pos
        t_pos = (n_pos + 1.0) / (n_pos + 2.0)
        t_neg = 1.0 / (n_neg + 2.0)

        a = 1.0
        b = 0.0
        lr = 0.2
        for _ in range(1500):
            grad_a = 0.0
            grad_b = 0.0
            for z, y in zip(logits, labels):
                target = t_pos if y == 1 else t_neg
                p = sigmoid(a * z + b)
                err = p - target
                grad_a += err * z
                grad_b += err
            ga = grad_a / n + l2_reg * (a - 1.0)
            gb = grad_b / n + l2_reg * b
            a = max(0.25, min(a - lr * ga, 2.0))
            b -= lr * gb
            if abs(ga) < 1e-6 and abs(gb) < 1e-6:
                break

        self.scale = a
        self.shift = b
        return self

    def calibrate_prob(self, z: float) -> float:
        return sigmoid(self.scale * z + self.shift)

    def to_dict(self) -> Dict[str, Any]:
        return {"scale": self.scale, "shift": self.shift}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlattCalibrator":
        return cls(
            scale=float(data.get("scale", 1.0)),
            shift=float(data.get("shift", 0.0)),
        )
