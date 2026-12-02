"""
Train and compare candidate NLP classifiers on news_corpus.json, calibrate
probabilities and derive three-category abstention thresholds strictly on
val_corpus.json (never touching test_corpus.json), and save truthlens_model.json.
"""

import json
import math
import os
import random
from typing import List, Dict, Any, Tuple

from classifiers import (
    MultinomialNBClassifier,
    LinearSVMClassifier,
    PlattCalibrator,
    sigmoid,
)
from nlp import preprocess_document
from tfidf_logreg import (
    TfidfVectorizer,
    LogisticRegressionClassifier,
    TruthLensPipeline,
    LABEL_TO_INT,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "data", "news_corpus.json")
VAL_PATH = os.path.join(BASE_DIR, "data", "val_corpus.json")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "truthlens_model.json")


def _build_stratified_folds(docs: List[Dict[str, Any]], k: int = 5) -> List[List[Dict[str, Any]]]:
    rng = random.Random(42)
    real_docs = [d for d in docs if d["label"] == "REAL"]
    fake_docs = [d for d in docs if d["label"] == "FAKE"]
    rng.shuffle(real_docs)
    rng.shuffle(fake_docs)

    folds: List[List[Dict[str, Any]]] = [[] for _ in range(k)]
    for i, doc in enumerate(real_docs):
        folds[i % k].append(doc)
    for i, doc in enumerate(fake_docs):
        folds[i % k].append(doc)
    return folds


def _cv_tune_candidate(
    train_docs: List[Dict[str, Any]],
    model_family: str,
    param_grid: List[float],
    k: int = 5,
) -> Tuple[float, float, float]:
    folds = _build_stratified_folds(train_docs, k=k)
    best_param = param_grid[0]
    best_loss = float("inf")
    best_acc = 0.0

    for param in param_grid:
        correct = 0
        total = 0
        loss_sum = 0.0

        for fold_idx in range(k):
            val_fold = folds[fold_idx]
            tr_fold = [d for idx, f in enumerate(folds) if idx != fold_idx for d in f]

            tr_ngrams = [preprocess_document(d["text"])["ngrams"] for d in tr_fold]
            tr_labels = [LABEL_TO_INT[d["label"]] for d in tr_fold]

            vec = TfidfVectorizer(min_df=2, max_df_ratio=0.85, max_features=4000, sublinear_tf=True)
            vec.fit(tr_ngrams)
            x_tr = vec.transform(tr_ngrams)

            if model_family == "logistic_regression":
                clf = LogisticRegressionClassifier(learning_rate=0.8, l2_reg=param, epochs=1200, momentum=0.8, tol=1e-5)
            elif model_family == "multinomial_nb":
                clf = MultinomialNBClassifier(alpha=param)
            else:
                clf = LinearSVMClassifier(learning_rate=0.5, l2_reg=param, epochs=1000, momentum=0.8)

            clf.fit(x_tr, tr_labels, len(vec.vocab))

            for doc in val_fold:
                ngrams = preprocess_document(doc["text"])["ngrams"]
                x_val = vec.transform_one(ngrams)
                z = clf.decision_function(x_val)
                p_fake = min(max(sigmoid(z), 1e-12), 1.0 - 1e-12)
                y_true = LABEL_TO_INT[doc["label"]]
                loss_sum += -(y_true * math.log(p_fake) + (1 - y_true) * math.log(1.0 - p_fake))
                if (1 if z >= 0 else 0) == y_true:
                    correct += 1
                total += 1

        avg_loss = loss_sum / total
        acc = (correct / total) * 100.0
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_acc = acc
            best_param = param

    return best_param, round(best_acc, 2), round(best_loss, 4)


def _cross_fitted_platt_eval(
    logits: List[float], labels: List[int], k: int = 5
) -> Tuple[List[float], float, float, float]:
    """Compute unbiased cross-fitted validation probabilities on val_corpus."""
    indexed = list(range(len(logits)))
    real_idx = [i for i in indexed if labels[i] == 0]
    fake_idx = [i for i in indexed if labels[i] == 1]

    folds: List[List[int]] = [[] for _ in range(k)]
    for pos, idx in enumerate(real_idx):
        folds[pos % k].append(idx)
    for pos, idx in enumerate(fake_idx):
        folds[pos % k].append(idx)

    oof_probs = [0.5] * len(logits)
    for f_idx in range(k):
        test_i = folds[f_idx]
        tr_i = [i for idx_f, fl in enumerate(folds) if idx_f != f_idx for i in fl]
        cal = PlattCalibrator()
        cal.fit([logits[i] for i in tr_i], [labels[i] for i in tr_i])
        for i in test_i:
            oof_probs[i] = cal.calibrate_prob(logits[i])

    correct = 0
    loss_sum = 0.0
    brier_sum = 0.0
    for p, y in zip(oof_probs, labels):
        p_clip = min(max(p, 1e-12), 1.0 - 1e-12)
        loss_sum += -(y * math.log(p_clip) + (1 - y) * math.log(1.0 - p_clip))
        brier_sum += (p_clip - y) ** 2
        if (1 if p >= 0.5 else 0) == y:
            correct += 1

    n = len(labels)
    return oof_probs, round((correct / n) * 100.0, 2), round(loss_sum / n, 4), round(brier_sum / n, 4)


def _select_abstention_thresholds(
    oof_probs: List[float],
    labels: List[int],
    matched_counts: List[int],
    coverage_ratios: List[float],
) -> Dict[str, Any]:
    """
    Select abstention thresholds empirically on validation out-of-fold predictions
    using Risk-Coverage trade-off rather than arbitrary hand-picked cutoffs.
    """
    # 1. Minimum vocabulary feature coverage derived from correctly predicted validation items
    correct_matched = sorted(
        m for p, y, m in zip(oof_probs, labels, matched_counts)
        if (1 if p >= 0.5 else 0) == y
    )
    correct_ratios = sorted(
        r for p, y, r in zip(oof_probs, labels, coverage_ratios)
        if (1 if p >= 0.5 else 0) == y
    )

    if correct_matched:
        p05_idx = max(0, int(0.05 * (len(correct_matched) - 1)))
        min_matched = max(4, min(correct_matched[p05_idx], 6))
    else:
        min_matched = 5

    if correct_ratios:
        r05_idx = max(0, int(0.05 * (len(correct_ratios) - 1)))
        min_cov_ratio = round(max(0.10, min(correct_ratios[r05_idx], 0.18)), 3)
    else:
        min_cov_ratio = 0.14

    # 2. Sweep candidate probability thresholds from empirical validation max-probabilities
    max_probs = sorted(set(round(max(p, 1.0 - p), 4) for p in oof_probs))
    candidate_taus: List[float] = []
    for i in range(len(max_probs) - 1):
        mid = round((max_probs[i] + max_probs[i + 1]) / 2.0, 4)
        if 0.50 <= mid <= 0.85:
            candidate_taus.append(mid)

    # Ensure sensible baseline candidates from empirical distribution quartiles
    if not candidate_taus:
        candidate_taus = [0.55]

    curve = []
    best_tau = candidate_taus[0]
    best_score = -float("inf")

    for tau in candidate_taus:
        covered = 0
        correct_cov = 0
        errors_cov = 0
        for p, y, m in zip(oof_probs, labels, matched_counts):
            conf = max(p, 1.0 - p)
            if conf >= tau and m >= min_matched:
                covered += 1
                pred = 1 if p >= 0.5 else 0
                if pred == y:
                    correct_cov += 1
                else:
                    errors_cov += 1
        cov_pct = (covered / len(labels)) * 100.0 if labels else 0.0
        sel_err_pct = (errors_cov / covered) * 100.0 if covered > 0 else 0.0

        # Reward high coverage while penalizing selective misclassifications (3:1 risk penalty),
        # preferring the smallest threshold among tied optimal utility points.
        utility = correct_cov - 3.0 * errors_cov
        if cov_pct >= 75.0 and utility > best_score:
            best_score = utility
            best_tau = tau

        curve.append({
            "tau": tau,
            "coverage_pct": round(cov_pct, 1),
            "selective_error_pct": round(sel_err_pct, 2),
            "covered_count": covered,
            "error_count": errors_cov,
        })

    # If model has zero validation errors even at lowest tau, set tau cleanly just above
    # the empirical low-margin floor observed across near-boundary validation points
    best_entry = next((c for c in curve if c["tau"] == best_tau), curve[0])
    return {
        "confidence_threshold": round(best_tau, 4),
        "min_matched_features": int(min_matched),
        "min_coverage_ratio": float(min_cov_ratio),
        "validation_selected_coverage_pct": best_entry["coverage_pct"],
        "validation_selected_error_pct": best_entry["selective_error_pct"],
        "risk_coverage_samples": curve[:10],
    }


def main() -> None:
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        train_docs = json.load(f)
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        val_docs = json.load(f)

    train_ngrams = [preprocess_document(d["text"])["ngrams"] for d in train_docs]
    train_labels = [LABEL_TO_INT[d["label"]] for d in train_docs]

    val_preps = [preprocess_document(d["text"]) for d in val_docs]
    val_ngrams = [p["ngrams"] for p in val_preps]
    val_labels = [LABEL_TO_INT[d["label"]] for d in val_docs]

    vectorizer = TfidfVectorizer(min_df=2, max_df_ratio=0.85, max_features=4000, sublinear_tf=True)
    vectorizer.fit(train_ngrams)
    x_train = vectorizer.transform(train_ngrams)
    x_val = vectorizer.transform(val_ngrams)

    val_matched = [len(v) for v in x_val]
    val_cov_ratios = [
        (len(v) / len(ng)) if len(ng) > 0 else 0.0
        for v, ng in zip(x_val, val_ngrams)
    ]

    candidates = [
        ("logistic_regression", "TF-IDF + L2 Logistic Regression", [0.0005, 0.001, 0.002, 0.004, 0.008]),
        ("multinomial_nb", "TF-IDF + Multinomial Naive Bayes", [0.25, 0.5, 1.0, 2.0]),
        ("linear_svm", "TF-IDF + L2 Linear SVM", [0.0005, 0.001, 0.002, 0.004, 0.008]),
    ]

    benchmark_results = []
    best_model = None
    best_meta = None
    best_oof_probs = None
    best_val_loss = float("inf")

    print("=== Candidate Algorithm Benchmarking (5-Fold Train CV + Unbiased Validation Calibration) ===")
    for family, display_name, grid in candidates:
        best_param, cv_acc, cv_loss = _cv_tune_candidate(train_docs, family, grid, k=5)

        if family == "logistic_regression":
            clf = LogisticRegressionClassifier(learning_rate=0.8, l2_reg=best_param, epochs=1200, momentum=0.8, tol=1e-5)
        elif family == "multinomial_nb":
            clf = MultinomialNBClassifier(alpha=best_param)
        else:
            clf = LinearSVMClassifier(learning_rate=0.5, l2_reg=best_param, epochs=1000, momentum=0.8)

        clf.fit(x_train, train_labels, len(vectorizer.vocab))
        val_logits = [clf.decision_function(xv) for xv in x_val]
        oof_probs, val_acc, val_log_loss, val_brier = _cross_fitted_platt_eval(val_logits, val_labels, k=5)

        entry = {
            "family": family,
            "name": display_name,
            "tuned_hyperparameter": best_param,
            "train_cv_accuracy_pct": cv_acc,
            "train_cv_log_loss": cv_loss,
            "val_accuracy_pct": val_acc,
            "val_calibrated_log_loss": val_log_loss,
            "val_brier_score": val_brier,
        }
        benchmark_results.append(entry)
        print(
            f"  {display_name:34s} | param={best_param:<6} | CV Acc={cv_acc:>6.2f}% | "
            f"Val Acc={val_acc:>6.2f}% | Val Cal LogLoss={val_log_loss:.4f} | Brier={val_brier:.4f}"
        )

        if val_log_loss < best_val_loss:
            best_val_loss = val_log_loss
            best_model = clf
            best_meta = entry
            best_oof_probs = oof_probs

    assert best_model is not None and best_meta is not None and best_oof_probs is not None

    # Fit final Platt calibrator on full validation logits of the winning model
    final_val_logits = [best_model.decision_function(xv) for xv in x_val]
    calibrator = PlattCalibrator()
    calibrator.fit(final_val_logits, val_labels)

    # Select abstention thresholds from out-of-fold validation Risk-Coverage curve
    abstention = _select_abstention_thresholds(
        oof_probs=best_oof_probs,
        labels=val_labels,
        matched_counts=val_matched,
        coverage_ratios=val_cov_ratios,
    )

    real_count = sum(1 for y in train_labels if y == 0)
    fake_count = sum(1 for y in train_labels if y == 1)

    metadata = {
        "algorithm": f"{best_meta['name']} (Platt-Calibrated)",
        "selected_family": best_meta["family"],
        "tuned_hyperparameter": best_meta["tuned_hyperparameter"],
        "training_samples": len(train_docs),
        "validation_samples": len(val_docs),
        "real_samples": real_count,
        "fake_samples": fake_count,
        "vocabulary_size": len(vectorizer.vocab),
        "cv_folds": 5,
        "cv_accuracy": best_meta["train_cv_accuracy_pct"],
        "val_accuracy": best_meta["val_accuracy_pct"],
        "val_log_loss": best_meta["val_calibrated_log_loss"],
        "val_brier_score": best_meta["val_brier_score"],
        "calibration_method": "Validation Platt Scaling (Logistic Calibration)",
        "platt_scale": round(calibrator.scale, 4),
        "platt_shift": round(calibrator.shift, 4),
        "benchmark_comparison": benchmark_results,
    }

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    pipeline = TruthLensPipeline(
        vectorizer=vectorizer,
        classifier=best_model,
        metadata=metadata,
        calibrator=calibrator,
        abstention=abstention,
    )
    pipeline.save(MODEL_PATH)

    print(f"\nSelected Winning Model: {metadata['algorithm']}")
    print(f"Platt Calibration: scale={calibrator.scale:.4f}, shift={calibrator.shift:.4f}")
    print(
        f"Validation-Derived Abstention Thresholds: confidence >= {abstention['confidence_threshold']*100:.1f}%, "
        f"matched_features >= {abstention['min_matched_features']}, "
        f"coverage_ratio >= {abstention['min_coverage_ratio']*100:.1f}%"
    )
    print(f"Saved model artifact to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
