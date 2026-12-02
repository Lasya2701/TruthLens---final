export type PredictionLabel = 'REAL' | 'FAKE' | 'UNCERTAIN';

export type PageView = 'analyze' | 'history' | 'about';

export interface TopSignal {
  term: string;
  contribution: number;
  direction: 'REAL' | 'FAKE';
}

export interface PreprocessingStats {
  raw_word_count: number;
  processed_token_count: number;
  ngram_count: number;
  matched_vocabulary_features: number;
  vocabulary_coverage_pct?: number;
}

export interface UncertaintyInfo {
  is_uncertain: boolean;
  reasons: string[];
  confidence_threshold_pct: number;
  min_matched_features: number;
}

export interface ModelInfoSummary {
  algorithm: string;
  vocabulary_size: number;
  training_samples: number;
  validation_samples?: number;
  cv_accuracy?: number;
  calibration_method?: string;
}

export interface AnalysisResult {
  prediction: PredictionLabel;
  leaning?: 'REAL' | 'FAKE';
  confidence: number | null;
  is_calibrated?: boolean;
  probabilities: {
    REAL: number;
    FAKE: number;
  };
  uncertainty?: UncertaintyInfo;
  preprocessing: PreprocessingStats;
  top_signals: TopSignal[];
  model_info: ModelInfoSummary;
  explanation: string;
  disclaimer: string;
  analyzed_at: string;
}

export interface HistoryItem {
  id: string;
  excerpt: string;
  fullText: string;
  result: AnalysisResult;
  createdAt: string;
}

export interface BenchmarkEntry {
  family: string;
  name: string;
  tuned_hyperparameter: number;
  train_cv_accuracy_pct: number;
  train_cv_log_loss: number;
  val_accuracy_pct: number;
  val_calibrated_log_loss: number;
  val_brier_score: number;
}

export interface EvaluationReport {
  class_balance: {
    train: Record<string, number>;
    validation: Record<string, number>;
    test: Record<string, number>;
  };
  test_evaluation: {
    test_samples: number;
    confusion_matrix: {
      REAL: {REAL: number; FAKE: number; UNCERTAIN: number};
      FAKE: {REAL: number; FAKE: number; UNCERTAIN: number};
    };
    accuracy_selective_covered_pct: number;
    accuracy_overall_strict_pct: number;
    raw_binary_accuracy_pct: number;
    per_class: {
      REAL: {precision_pct: number; recall_overall_pct: number; recall_covered_pct: number; f1_score_pct: number};
      FAKE: {precision_pct: number; recall_overall_pct: number; recall_covered_pct: number; f1_score_pct: number};
    };
    false_positive_rate_overall_pct: number;
    false_positive_rate_covered_pct: number;
    false_negative_rate_overall_pct: number;
    false_negative_rate_covered_pct: number;
    uncertain_predictions: number;
    coverage_pct: number;
    selective_error_rate_pct: number;
    calibration: {
      mean_log_loss: number;
      brier_score: number;
    };
  };
}

export interface ModelMetadataResponse {
  model_loaded: boolean;
  metadata?: {
    algorithm: string;
    training_samples: number;
    validation_samples?: number;
    real_samples: number;
    fake_samples: number;
    vocabulary_size: number;
    cv_folds: number;
    cv_accuracy: number;
    val_accuracy?: number;
    val_log_loss?: number;
    val_brier_score?: number;
    calibration_method?: string;
    platt_scale?: number;
    platt_shift?: number;
    benchmark_comparison?: BenchmarkEntry[];
  };
  abstention?: {
    confidence_threshold: number;
    min_matched_features: number;
    min_coverage_ratio: number;
    validation_selected_coverage_pct?: number;
    validation_selected_error_pct?: number;
  };
  evaluation?: EvaluationReport | null;
  error?: string;
}
