"""
TruthLens TF-IDF Vectorizer, L2-Regularized Logistic Regression Classifier,
and Three-Category Abstention Pipeline (REAL / FAKE / UNCERTAIN).
"""

import json
import math
from collections import Counter
from typing import Dict, List, Tuple, Any, Optional

from classifiers import (
    MultinomialNBClassifier,
    LinearSVMClassifier,
    PlattCalibrator,
    sigmoid,
)
from nlp import preprocess_document

LABEL_TO_INT = {"REAL": 0, "FAKE": 1}
INT_TO_LABEL = {0: "REAL", 1: "FAKE"}


def _format_signal_term(term: str) -> str:
    pretty_map = {
        "tok_pct_triple_digit": "percentage >= 100%",
        "tok_pct_decimal": "decimal percentage",
        "tok_pct_standard": "standard percentage",
        "tok_decimal": "decimal measurement",
        "tok_year": "calendar year",
        "tok_exclamation": "exclamation punctuation",
        "tok_allcaps_emphasis": "all-caps emphasis",
    }
    return pretty_map.get(term, term)


class TfidfVectorizer:
    def __init__(
        self,
        min_df: int = 2,
        max_df_ratio: float = 0.85,
        max_features: int = 4000,
        sublinear_tf: bool = True,
    ):
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []
        self.mean_idf: float = 1.0

    def fit(self, documents_ngrams: List[List[str]]) -> "TfidfVectorizer":
        n_docs = len(documents_ngrams)
        max_df = max(1, int(math.floor(self.max_df_ratio * n_docs)))
        df_counts: Counter = Counter()
        total_tf: Counter = Counter()

        for ngrams in documents_ngrams:
            unique_terms = set(ngrams)
            for term in unique_terms:
                df_counts[term] += 1
            for term in ngrams:
                total_tf[term] += 1

        eligible = [
            (term, df)
            for term, df in df_counts.items()
            if self.min_df <= df <= max_df
        ]
        eligible.sort(key=lambda item: (item[1], total_tf[item[0]], item[0]), reverse=True)
        selected = eligible[: self.max_features]

        self.vocab = {term: idx for idx, (term, _) in enumerate(selected)}
        self.idf = [
            math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for _, df in selected
        ]
        self.mean_idf = (sum(self.idf) / len(self.idf)) if self.idf else 1.0
        return self

    def transform_one(self, ngrams: List[str]) -> Dict[int, float]:
        counts = Counter(ngrams)
        vec: Dict[int, float] = {}
        norm_sq = 0.0
        oov_norm_sq = 0.0

        for term, tf in counts.items():
            tf_weight = (1.0 + math.log(tf)) if self.sublinear_tf else float(tf)
            idx = self.vocab.get(term)
            if idx is None:
                # Account for unigrams that are out-of-vocabulary so low-coverage texts
                # do not artificially concentrate 100% L2 norm onto 1-2 matched terms.
                if " " not in term:
                    oov_val = tf_weight * self.mean_idf
                    oov_norm_sq += oov_val * oov_val
                continue
            val = tf_weight * self.idf[idx]
            vec[idx] = val
            norm_sq += val * val

        total_norm_sq = norm_sq + 0.5 * oov_norm_sq
        if total_norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(total_norm_sq)
            for idx in vec:
                vec[idx] *= inv_norm

        return vec

    def transform(self, documents_ngrams: List[List[str]]) -> List[Dict[int, float]]:
        return [self.transform_one(ngrams) for ngrams in documents_ngrams]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_df": self.min_df,
            "max_df_ratio": self.max_df_ratio,
            "max_features": self.max_features,
            "sublinear_tf": self.sublinear_tf,
            "vocab": self.vocab,
            "idf": self.idf,
            "mean_idf": self.mean_idf,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TfidfVectorizer":
        obj = cls(
            min_df=int(data["min_df"]),
            max_df_ratio=float(data.get("max_df_ratio", 0.85)),
            max_features=int(data["max_features"]),
            sublinear_tf=bool(data["sublinear_tf"]),
        )
        obj.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        obj.idf = [float(x) for x in data["idf"]]
        obj.mean_idf = float(data.get("mean_idf", (sum(obj.idf) / len(obj.idf)) if obj.idf else 1.0))
        return obj


class LogisticRegressionClassifier:
    """Binary classifier where y=1 represents FAKE and y=0 represents REAL."""

    def __init__(
        self,
        learning_rate: float = 0.8,
        l2_reg: float = 0.001,
        epochs: int = 1200,
        momentum: float = 0.8,
        tol: float = 1e-5,
    ):
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.momentum = momentum
        self.tol = tol
        self.weights: List[float] = []
        self.bias: float = 0.0

    def fit(self, vectors: List[Dict[int, float]], labels: List[int], n_features: int) -> "LogisticRegressionClassifier":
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
                z = self.bias
                for idx, val in vec.items():
                    z += self.weights[idx] * val
                prob = sigmoid(z)
                err = prob - float(y)
                grad_b += err
                for idx, val in vec.items():
                    grad_w[idx] += err * val

            g_b = grad_b * inv_n
            max_grad = abs(g_b)

            vel_b = self.momentum * vel_b - self.learning_rate * g_b
            self.bias += vel_b

            for idx in range(n_features):
                g_i = grad_w[idx] * inv_n + self.l2_reg * self.weights[idx]
                abs_g = abs(g_i)
                if abs_g > max_grad:
                    max_grad = abs_g
                vel_w[idx] = self.momentum * vel_w[idx] - self.learning_rate * g_i
                self.weights[idx] += vel_w[idx]

            if max_grad < self.tol:
                break

        return self

    def decision_function(self, vec: Dict[int, float]) -> float:
        z = self.bias
        for idx, val in vec.items():
            if idx < len(self.weights):
                z += self.weights[idx] * val
        return z

    def predict_proba_fake(self, vec: Dict[int, float]) -> float:
        return sigmoid(self.decision_function(vec))

    def get_feature_weights(self) -> List[float]:
        return self.weights

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "logistic_regression",
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "epochs": self.epochs,
            "momentum": self.momentum,
            "tol": self.tol,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogisticRegressionClassifier":
        obj = cls(
            learning_rate=float(data["learning_rate"]),
            l2_reg=float(data["l2_reg"]),
            epochs=int(data["epochs"]),
            momentum=float(data.get("momentum", 0.8)),
            tol=float(data.get("tol", 1e-5)),
        )
        obj.weights = [float(w) for w in data["weights"]]
        obj.bias = float(data["bias"])
        return obj


def classifier_from_dict(data: Dict[str, Any]) -> Any:
    ctype = data.get("type", "logistic_regression")
    if ctype == "multinomial_nb":
        return MultinomialNBClassifier.from_dict(data)
    if ctype == "linear_svm":
        return LinearSVMClassifier.from_dict(data)
    return LogisticRegressionClassifier.from_dict(data)


class TruthLensPipeline:
    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        classifier: Any,
        metadata: Dict[str, Any],
        calibrator: Optional[PlattCalibrator] = None,
        abstention: Optional[Dict[str, Any]] = None,
    ):
        self.vectorizer = vectorizer
        self.classifier = classifier
        self.metadata = metadata
        self.calibrator = calibrator or PlattCalibrator(scale=1.0, shift=0.0)
        self.abstention = abstention or {
            "confidence_threshold": 0.65,
            "min_matched_features": 5,
            "min_coverage_ratio": 0.15,
        }
        self.inv_vocab: Dict[int, str] = {idx: term for term, idx in vectorizer.vocab.items()}

    def predict(self, raw_text: str) -> Dict[str, Any]:
        prep = preprocess_document(raw_text)
        vec = self.vectorizer.transform_one(prep["ngrams"])
        matched_features = len(vec)
        total_ngrams = len(prep["ngrams"])
        coverage_ratio = (matched_features / total_ngrams) if total_ngrams > 0 else 0.0

        # Raw model score z -> calibrated probability via Platt scaling fitted on validation split
        raw_z = self.classifier.decision_function(vec)
        p_fake = self.calibrator.calibrate_prob(raw_z)
        p_real = 1.0 - p_fake
        max_prob = max(p_fake, p_real)
        leaning_label = "FAKE" if p_fake >= 0.5 else "REAL"

        conf_threshold = float(self.abstention["confidence_threshold"])
        min_matched = int(self.abstention["min_matched_features"])
        min_cov_ratio = float(self.abstention.get("min_coverage_ratio", 0.0))

        reasons: List[str] = []
        if matched_features < min_matched:
            reasons.append("insufficient_vocabulary_coverage")
        if max_prob < conf_threshold:
            reasons.append("low_confidence_margin")
        if total_ngrams > 0 and coverage_ratio < min_cov_ratio and matched_features < (min_matched + 3):
            if "insufficient_vocabulary_coverage" not in reasons:
                reasons.append("insufficient_vocabulary_coverage")

        if reasons:
            final_label = "UNCERTAIN"
        else:
            final_label = leaning_label

        feature_weights = self.classifier.get_feature_weights()
        contributions: List[Tuple[str, float]] = []
        for idx, tfidf_val in vec.items():
            if idx < len(feature_weights):
                contrib = feature_weights[idx] * tfidf_val
                if abs(contrib) > 1e-6:
                    contributions.append((self.inv_vocab[idx], contrib))

        # Show top directional signals supporting the active leaning/prediction
        if leaning_label == "FAKE":
            directional = [c for c in contributions if c[1] > 0]
            directional.sort(key=lambda item: item[1], reverse=True)
        else:
            directional = [c for c in contributions if c[1] < 0]
            directional.sort(key=lambda item: item[1])

        top_signals = [
            {
                "term": _format_signal_term(term),
                "contribution": round(abs(score), 4),
                "direction": "FAKE" if score > 0 else "REAL",
            }
            for term, score in directional[:5]
        ]

        has_low_coverage = "insufficient_vocabulary_coverage" in reasons
        reported_confidence: Optional[float] = None if has_low_coverage else round(max_prob * 100.0, 2)

        return {
            "prediction": final_label,
            "leaning": leaning_label,
            "confidence": reported_confidence,
            "is_calibrated": not has_low_coverage,
            "probabilities": {
                "REAL": round(p_real * 100.0, 2),
                "FAKE": round(p_fake * 100.0, 2),
            },
            "uncertainty": {
                "is_uncertain": final_label == "UNCERTAIN",
                "reasons": reasons,
                "confidence_threshold_pct": round(conf_threshold * 100.0, 1),
                "min_matched_features": min_matched,
            },
            "preprocessing": {
                "raw_word_count": prep["raw_word_count"],
                "processed_token_count": prep["lexical_token_count"],
                "ngram_count": total_ngrams,
                "matched_vocabulary_features": matched_features,
                "vocabulary_coverage_pct": round(coverage_ratio * 100.0, 1),
            },
            "top_signals": top_signals,
            "model_info": {
                "algorithm": self.metadata.get("algorithm", "TF-IDF + Logistic Regression"),
                "vocabulary_size": len(self.vectorizer.vocab),
                "training_samples": self.metadata.get("training_samples", 0),
                "validation_samples": self.metadata.get("validation_samples", 0),
                "cv_accuracy": self.metadata.get("cv_accuracy"),
                "calibration_method": self.metadata.get("calibration_method", "Validation Platt Scaling"),
            },
        }

    def save(self, filepath: str) -> None:
        payload = {
            "metadata": self.metadata,
            "vectorizer": self.vectorizer.to_dict(),
            "classifier": self.classifier.to_dict(),
            "calibrator": self.calibrator.to_dict(),
            "abstention": self.abstention,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, filepath: str) -> "TruthLensPipeline":
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        vectorizer = TfidfVectorizer.from_dict(payload["vectorizer"])
        classifier = classifier_from_dict(payload["classifier"])
        calibrator = PlattCalibrator.from_dict(payload.get("calibrator", {}))
        abstention = payload.get("abstention")
        return cls(
            vectorizer=vectorizer,
            classifier=classifier,
            metadata=payload.get("metadata", {}),
            calibrator=calibrator,
            abstention=abstention,
        )
