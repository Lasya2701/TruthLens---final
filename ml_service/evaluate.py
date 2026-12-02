"""
TruthLens Independent Test Evaluation & Three-Split Data Leakage Audit.
Evaluates the final trained, calibrated, 3-category pipeline strictly on the
independent test_corpus.json (untouched during training, calibration, and
threshold selection) and computes all required academic evaluation metrics.
"""

import json
import math
import os
import sys
from collections import Counter
from typing import Dict, List, Any, Set

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from nlp import preprocess_document
from tfidf_logreg import TruthLensPipeline, LABEL_TO_INT

TRAIN_PATH = os.path.join(BASE_DIR, "data", "news_corpus.json")
VAL_PATH = os.path.join(BASE_DIR, "data", "val_corpus.json")
TEST_PATH = os.path.join(BASE_DIR, "data", "test_corpus.json")
MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "truthlens_model.json")
REPORT_PATH = os.path.join(BASE_DIR, "artifacts", "evaluation_report.json")


def _token_shingles(text: str, k: int = 3) -> Set[str]:
    tokens = [t for t in preprocess_document(text)["tokens"] if not t.startswith("tok_")]
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def check_pair_leakage(docs_a: List[Dict[str, Any]], docs_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    clean_a = {preprocess_document(d["text"])["cleaned_text"] for d in docs_a}
    clean_b = {preprocess_document(d["text"])["cleaned_text"] for d in docs_b}
    exact = len(clean_a.intersection(clean_b))

    shingles_a = [_token_shingles(d["text"], k=3) for d in docs_a]
    max_jaccard = 0.0
    near_dups = 0

    for db in docs_b:
        sb = _token_shingles(db["text"], k=3)
        if not sb:
            continue
        for sa in shingles_a:
            if not sa:
                continue
            union = len(sa | sb)
            if union == 0:
                continue
            sim = len(sa & sb) / union
            if sim > max_jaccard:
                max_jaccard = sim
            if sim >= 0.45:
                near_dups += 1

    return {
        "exact_duplicates": exact,
        "near_duplicates_jaccard_ge_0_45": near_dups,
        "max_trigram_jaccard": round(max_jaccard, 4),
        "leakage_detected": exact > 0 or near_dups > 0,
    }


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den > 0 else 0.0


def evaluate_three_category(pipeline: TruthLensPipeline, test_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    # Rows: True REAL (0), True FAKE (1)
    # Cols: Pred REAL, Pred FAKE, Pred UNCERTAIN
    cm = {
        "REAL": {"REAL": 0, "FAKE": 0, "UNCERTAIN": 0},
        "FAKE": {"REAL": 0, "FAKE": 0, "UNCERTAIN": 0},
    }

    raw_correct = 0
    log_loss_sum = 0.0
    brier_sum = 0.0
    uncertain_examples: List[Dict[str, Any]] = []
    misclassified_examples: List[Dict[str, Any]] = []

    for doc in test_docs:
        true_label = doc["label"]
        y_true = LABEL_TO_INT[true_label]
        res = pipeline.predict(doc["text"])
        pred_label = res["prediction"]
        leaning = res["leaning"]

        p_fake = min(max(res["probabilities"]["FAKE"] / 100.0, 1e-12), 1.0 - 1e-12)
        log_loss_sum += -(y_true * math.log(p_fake) + (1 - y_true) * math.log(1.0 - p_fake))
        brier_sum += (p_fake - y_true) ** 2
        if leaning == true_label:
            raw_correct += 1

        cm[true_label][pred_label] += 1

        if pred_label == "UNCERTAIN":
            uncertain_examples.append({
                "true": true_label,
                "leaning": leaning,
                "confidence": res["confidence"],
                "reasons": res["uncertainty"]["reasons"],
                "matched_features": res["preprocessing"]["matched_vocabulary_features"],
                "text": doc["text"],
            })
        elif pred_label != true_label:
            misclassified_examples.append({
                "true": true_label,
                "pred": pred_label,
                "confidence": res["confidence"],
                "text": doc["text"],
            })

    total = len(test_docs)
    tn = cm["REAL"]["REAL"]
    fp = cm["REAL"]["FAKE"]
    real_uncertain = cm["REAL"]["UNCERTAIN"]
    fn = cm["FAKE"]["REAL"]
    tp = cm["FAKE"]["FAKE"]
    fake_uncertain = cm["FAKE"]["UNCERTAIN"]

    uncertain_count = real_uncertain + fake_uncertain
    covered_count = total - uncertain_count
    covered_correct = tn + tp
    covered_errors = fp + fn

    # Coverage & Selective Error Rate
    coverage_pct = _safe_div(covered_count, total) * 100.0
    selective_accuracy_pct = _safe_div(covered_correct, covered_count) * 100.0
    selective_error_rate_pct = _safe_div(covered_errors, covered_count) * 100.0
    overall_correct_pct = _safe_div(covered_correct, total) * 100.0
    raw_binary_accuracy_pct = _safe_div(raw_correct, total) * 100.0

    # Per-class Precision, Recall, F1 (Precision over predicted class; Recall over all true class samples)
    prec_real = _safe_div(tn, tn + fn) * 100.0
    rec_real_all = _safe_div(tn, tn + fp + real_uncertain) * 100.0
    rec_real_covered = _safe_div(tn, tn + fp) * 100.0
    f1_real = _safe_div(2 * prec_real * rec_real_all, prec_real + rec_real_all)

    prec_fake = _safe_div(tp, tp + fp) * 100.0
    rec_fake_all = _safe_div(tp, tp + fn + fake_uncertain) * 100.0
    rec_fake_covered = _safe_div(tp, tp + fn) * 100.0
    f1_fake = _safe_div(2 * prec_fake * rec_fake_all, prec_fake + rec_fake_all)

    # False Positive Rate (Real misclassified as Fake) & False Negative Rate (Fake misclassified as Real)
    fpr_all = _safe_div(fp, tn + fp + real_uncertain) * 100.0
    fpr_covered = _safe_div(fp, tn + fp) * 100.0
    fnr_all = _safe_div(fn, tp + fn + fake_uncertain) * 100.0
    fnr_covered = _safe_div(fn, tp + fn) * 100.0

    return {
        "test_samples": total,
        "confusion_matrix": cm,
        "accuracy_selective_covered_pct": round(selective_accuracy_pct, 2),
        "accuracy_overall_strict_pct": round(overall_correct_pct, 2),
        "raw_binary_accuracy_pct": round(raw_binary_accuracy_pct, 2),
        "per_class": {
            "REAL": {
                "precision_pct": round(prec_real, 2),
                "recall_overall_pct": round(rec_real_all, 2),
                "recall_covered_pct": round(rec_real_covered, 2),
                "f1_score_pct": round(f1_real, 2),
            },
            "FAKE": {
                "precision_pct": round(prec_fake, 2),
                "recall_overall_pct": round(rec_fake_all, 2),
                "recall_covered_pct": round(rec_fake_covered, 2),
                "f1_score_pct": round(f1_fake, 2),
            },
        },
        "false_positive_rate_overall_pct": round(fpr_all, 2),
        "false_positive_rate_covered_pct": round(fpr_covered, 2),
        "false_negative_rate_overall_pct": round(fnr_all, 2),
        "false_negative_rate_covered_pct": round(fnr_covered, 2),
        "uncertain_predictions": uncertain_count,
        "coverage_pct": round(coverage_pct, 2),
        "selective_error_rate_pct": round(selective_error_rate_pct, 2),
        "calibration": {
            "mean_log_loss": round(_safe_div(log_loss_sum, total), 4),
            "brier_score": round(_safe_div(brier_sum, total), 4),
        },
        "uncertain_examples": uncertain_examples,
        "misclassified_examples": misclassified_examples,
    }


def main() -> None:
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        train_docs = json.load(f)
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        val_docs = json.load(f)
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_docs = json.load(f)

    pipeline = TruthLensPipeline.load(MODEL_PATH)

    leakage = {
        "train_vs_val": check_pair_leakage(train_docs, val_docs),
        "train_vs_test": check_pair_leakage(train_docs, test_docs),
        "val_vs_test": check_pair_leakage(val_docs, test_docs),
    }

    eval_metrics = evaluate_three_category(pipeline, test_docs)

    report = {
        "class_balance": {
            "train": dict(Counter(d["label"] for d in train_docs)),
            "validation": dict(Counter(d["label"] for d in val_docs)),
            "test": dict(Counter(d["label"] for d in test_docs)),
        },
        "data_leakage_audit": leakage,
        "model_metadata": pipeline.metadata,
        "abstention_config": pipeline.abstention,
        "test_evaluation": eval_metrics,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Also embed verified independent test metrics summary into model metadata for /api/model-info
    pipeline.metadata["test_samples"] = eval_metrics["test_samples"]
    pipeline.metadata["test_selective_accuracy"] = eval_metrics["accuracy_selective_covered_pct"]
    pipeline.metadata["test_coverage"] = eval_metrics["coverage_pct"]
    pipeline.metadata["test_selective_error_rate"] = eval_metrics["selective_error_rate_pct"]
    pipeline.metadata["test_uncertain_count"] = eval_metrics["uncertain_predictions"]
    pipeline.save(MODEL_PATH)

    print("=== Class Balance ===")
    print(json.dumps(report["class_balance"]))
    print("\n=== Three-Split Data Leakage Audit ===")
    print(json.dumps(leakage, indent=2))
    print("\n=== Independent Test Evaluation (3-Category with Abstention) ===")
    cm = eval_metrics["confusion_matrix"]
    print(f"Confusion Matrix (Rows=True, Cols=Predicted):")
    print(f"  True REAL -> Pred REAL={cm['REAL']['REAL']}, Pred FAKE={cm['REAL']['FAKE']}, Pred UNCERTAIN={cm['REAL']['UNCERTAIN']}")
    print(f"  True FAKE -> Pred REAL={cm['FAKE']['REAL']}, Pred FAKE={cm['FAKE']['FAKE']}, Pred UNCERTAIN={cm['FAKE']['UNCERTAIN']}")
    print(f"Selective Accuracy (Covered):   {eval_metrics['accuracy_selective_covered_pct']}%")
    print(f"Strict Overall Accuracy:        {eval_metrics['accuracy_overall_strict_pct']}%")
    print(f"Coverage (REAL or FAKE):        {eval_metrics['coverage_pct']}% ({eval_metrics['test_samples'] - eval_metrics['uncertain_predictions']}/{eval_metrics['test_samples']})")
    print(f"Uncertain Predictions:          {eval_metrics['uncertain_predictions']}")
    print(f"Selective Error Rate:           {eval_metrics['selective_error_rate_pct']}%")
    print(f"False Positive Rate (Covered):  {eval_metrics['false_positive_rate_covered_pct']}% (Overall: {eval_metrics['false_positive_rate_overall_pct']}%)")
    print(f"False Negative Rate (Covered):  {eval_metrics['false_negative_rate_covered_pct']}% (Overall: {eval_metrics['false_negative_rate_overall_pct']}%)")
    print(f"REAL -> Precision: {eval_metrics['per_class']['REAL']['precision_pct']}%, Recall (overall): {eval_metrics['per_class']['REAL']['recall_overall_pct']}%, F1: {eval_metrics['per_class']['REAL']['f1_score_pct']}%")
    print(f"FAKE -> Precision: {eval_metrics['per_class']['FAKE']['precision_pct']}%, Recall (overall): {eval_metrics['per_class']['FAKE']['recall_overall_pct']}%, F1: {eval_metrics['per_class']['FAKE']['f1_score_pct']}%")
    print(f"Calibrated Log-Loss: {eval_metrics['calibration']['mean_log_loss']} | Brier Score: {eval_metrics['calibration']['brier_score']}")


if __name__ == "__main__":
    main()
