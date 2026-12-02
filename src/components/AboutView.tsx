import {useEffect, useState} from 'react';
import type {ModelMetadataResponse} from '../types/analysis';
import {fetchModelInfo} from '../utils/api';

const PIPELINE_STEPS = [
  {
    step: '01. Text Cleaning',
    detail:
      'Normalizes Unicode, extracts structural cues (exclamation marks, all-caps emphasis), removes HTML/URLs/emails, expands contractions, and maps numeric claim patterns.',
  },
  {
    step: '02. Tokenization & Stopwords',
    detail:
      'Splits cleaned text into lexical tokens and filters out common English stopwords that carry minimal discriminative signal.',
  },
  {
    step: '03. Stemming & N-Grams',
    detail:
      'Normalizes inflected words to root stems and extracts both unigrams and bigrams to capture phrase-level context.',
  },
  {
    step: '04. OOV-Aware TF-IDF',
    detail:
      'Maps n-grams into a sparse sublinear TF-IDF vector normalized with an out-of-vocabulary penalty so sparse unfamiliar inputs do not over-concentrate weight.',
  },
  {
    step: '05. Calibration & Abstention',
    detail:
      'Scores the vector via L2 Logistic Regression, applies 5-fold cross-fitted Platt scaling, and routes low-confidence or low-coverage inputs to Uncertain / Needs Verification.',
  },
];

const TECH_STACK = [
  {layer: 'Frontend Interface', value: 'React 19, TypeScript, Tailwind CSS'},
  {layer: 'API Gateway', value: 'Node.js, Express REST API'},
  {layer: 'ML Inference Service', value: 'Python 3.11 REST Microservice'},
  {layer: 'NLP Preprocessing', value: 'Unicode, Numeric Tokens, Stemming, Bigrams'},
  {layer: 'Feature Extraction', value: 'OOV-Aware Sublinear TF-IDF Vectorizer'},
  {layer: 'Classifier & Calibration', value: 'L2 Logistic Regression + Platt Scaling'},
];

export function AboutView() {
  const [modelMeta, setModelMeta] = useState<ModelMetadataResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetchModelInfo().then((data) => {
      if (active) setModelMeta(data);
    });
    return () => {
      active = false;
    };
  }, []);

  const evalData = modelMeta?.evaluation?.test_evaluation;
  const cm = evalData?.confusion_matrix;
  const benchmarks = modelMeta?.metadata?.benchmark_comparison;

  return (
    <div className="mx-auto max-w-4xl space-y-10">
      {/* Header */}
      <header className="space-y-2.5 border-b border-slate-200 pb-6">
        <h1 className="font-display text-2xl font-bold tracking-tight text-[#0F1E3D] sm:text-3xl">
          TruthLens – AI-Powered Fake News Detection System
        </h1>
        <p className="max-w-3xl text-base leading-relaxed text-slate-600">
          An academic NLP and Machine Learning engineering project designed to evaluate textual
          patterns in news headlines and articles and assist readers with calibrated three-category
          preliminary classification.
        </p>
      </header>

      {/* Objective, Problem Statement, Proposed Solution */}
      <section className="grid grid-cols-1 gap-8 md:grid-cols-2">
        <div className="space-y-3">
          <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">Problem Statement</h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Digital publishing and social platforms enable unverified claims, fabricated headlines,
            and sensationalist misinformation to spread rapidly. Binary classifiers forced to guess
            on unfamiliar topics or borderline articles often produce overconfident errors.
          </p>
        </div>

        <div className="space-y-3">
          <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">Project Objective</h2>
          <p className="text-sm leading-relaxed text-slate-600">
            Build an accessible, transparent web application that applies natural language
            processing and supervised machine learning to classify submitted text as Likely Real
            News, Likely Fake News, or Uncertain / Needs Verification—returning calibrated
            confidence scores and feature-level explanations.
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-6 sm:p-7 space-y-3">
        <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">Proposed Solution</h2>
        <p className="text-sm leading-relaxed text-slate-600">
          TruthLens combines a React frontend with an Express API gateway and a dedicated Python NLP
          classification service trained and evaluated across three strictly disjoint splits
          (training, validation, and independent test). Candidate classifiers—L2 Logistic
          Regression, Multinomial Naive Bayes, and L2 Linear SVM—are benchmarked on validation
          log-loss and Brier score, and abstention thresholds are empirically derived on the
          validation split to guard against overconfident predictions on unfamiliar inputs.
        </p>
      </section>

      {/* NLP & Classification Pipeline */}
      <section className="space-y-4">
        <div>
          <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">
            NLP Preprocessing &amp; Classification Pipeline
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Training and inference execute the exact same deterministic five-stage pipeline.
          </p>
        </div>

        <div className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white">
          {PIPELINE_STEPS.map((item) => (
            <div key={item.step} className="grid grid-cols-1 gap-2 px-6 py-4 sm:grid-cols-12 sm:gap-6">
              <div className="font-display text-sm font-semibold text-[#0F1E3D] sm:col-span-4">
                {item.step}
              </div>
              <div className="text-sm leading-relaxed text-slate-600 sm:col-span-8">
                {item.detail}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Technologies Used & Live Trained Model Metadata */}
      <section className="grid grid-cols-1 gap-8 lg:grid-cols-2">
        <div className="space-y-3">
          <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">Technologies Used</h2>
          <dl className="divide-y divide-slate-200 rounded-xl border border-slate-200 bg-white text-sm">
            {TECH_STACK.map((row) => (
              <div
                key={row.layer}
                className="flex flex-col gap-0.5 px-5 py-3 sm:flex-row sm:items-center sm:justify-between"
              >
                <dt className="font-medium text-slate-700">{row.layer}</dt>
                <dd className="text-slate-600 sm:text-right">{row.value}</dd>
              </div>
            ))}
          </dl>
        </div>

        <div className="space-y-3">
          <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">
            Active Model Specification
          </h2>
          <div className="rounded-xl border border-slate-200 bg-white">
            {modelMeta === null ? (
              <p className="px-5 py-4 text-sm text-slate-500">Loading model metadata...</p>
            ) : modelMeta.model_loaded && modelMeta.metadata ? (
              <dl className="divide-y divide-slate-200 text-sm">
                <div className="flex items-center justify-between gap-4 px-5 py-3">
                  <dt className="text-slate-600">Selected Algorithm</dt>
                  <dd className="text-right font-medium text-slate-900">
                    {modelMeta.metadata.algorithm}
                  </dd>
                </div>
                <div className="flex items-center justify-between gap-4 px-5 py-3">
                  <dt className="text-slate-600">Disjoint Corpus Splits</dt>
                  <dd className="text-right font-mono tabular-nums text-slate-900">
                    {modelMeta.metadata.training_samples} Train /{' '}
                    {modelMeta.metadata.validation_samples ?? 0} Val /{' '}
                    {evalData?.test_samples ?? 0} Test
                  </dd>
                </div>
                <div className="flex items-center justify-between gap-4 px-5 py-3">
                  <dt className="text-slate-600">TF-IDF Vocabulary</dt>
                  <dd className="font-mono tabular-nums text-slate-900">
                    {modelMeta.metadata.vocabulary_size} features
                  </dd>
                </div>
                <div className="flex items-center justify-between gap-4 px-5 py-3">
                  <dt className="text-slate-600">
                    {modelMeta.metadata.cv_folds}-Fold Train CV / Val Accuracy
                  </dt>
                  <dd className="font-mono tabular-nums text-slate-900">
                    {modelMeta.metadata.cv_accuracy}% / {modelMeta.metadata.val_accuracy ?? '—'}%
                  </dd>
                </div>
                {modelMeta.abstention && (
                  <div className="flex items-center justify-between gap-4 px-5 py-3">
                    <dt className="text-slate-600">Abstention Thresholds</dt>
                    <dd className="text-right font-mono text-xs tabular-nums text-slate-900">
                      Conf &ge; {(modelMeta.abstention.confidence_threshold * 100).toFixed(1)}% ·
                      Feats &ge; {modelMeta.abstention.min_matched_features} · Cov &ge;{' '}
                      {(modelMeta.abstention.min_coverage_ratio * 100).toFixed(1)}%
                    </dd>
                  </div>
                )}
              </dl>
            ) : (
              <p className="px-5 py-4 text-sm text-red-700">
                {modelMeta.error || 'Model metadata is currently unavailable.'}
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Candidate Algorithm Benchmark Comparison */}
      {benchmarks && benchmarks.length > 0 && (
        <section className="space-y-3">
          <div>
            <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">
              Candidate Model Benchmark (Validation Split)
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Models are tuned via 5-fold cross-validation on training data and selected by
              calibrated validation Log-Loss and Brier Score.
            </p>
          </div>
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-semibold text-slate-600">
                    <th scope="col" className="px-5 py-3">Model Candidate</th>
                    <th scope="col" className="px-4 py-3 text-right whitespace-nowrap">Train CV Acc</th>
                    <th scope="col" className="px-4 py-3 text-right whitespace-nowrap">Val Acc</th>
                    <th scope="col" className="px-4 py-3 text-right whitespace-nowrap">Cal. Log-Loss</th>
                    <th scope="col" className="px-4 py-3 text-right whitespace-nowrap">Brier Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {benchmarks.map((entry) => (
                    <tr key={entry.family}>
                      <td className="px-5 py-3 font-medium text-slate-800">{entry.name}</td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {entry.train_cv_accuracy_pct.toFixed(2)}%
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {entry.val_accuracy_pct.toFixed(2)}%
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {entry.val_calibrated_log_loss.toFixed(4)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                        {entry.val_brier_score.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* Independent Test Evaluation & 2x3 Confusion Matrix */}
      {evalData && cm && (
        <section className="space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-[#0F1E3D]">
              Independent Test Evaluation ({evalData.test_samples} Held-Out Articles)
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Measured on the untouched test corpus using 3-category abstention.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">Selective Accuracy</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-emerald-700">
                {evalData.accuracy_selective_covered_pct.toFixed(2)}%
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">Strict Overall Accuracy</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#0F1E3D]">
                {evalData.accuracy_overall_strict_pct.toFixed(2)}%
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">Coverage / Uncertain</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#0F1E3D]">
                {evalData.coverage_pct.toFixed(1)}% ({evalData.uncertain_predictions})
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="text-xs text-slate-500">Selective Error Rate</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#0F1E3D]">
                {evalData.selective_error_rate_pct.toFixed(2)}%
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* 2x3 Confusion Matrix */}
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
              <div className="border-b border-slate-200 bg-slate-50/70 px-5 py-3 text-xs font-semibold text-slate-700">
                Test Confusion Matrix (Rows = Actual, Columns = Predicted)
              </div>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-sm">
                  <thead>
                    <tr className="border-b border-slate-100 text-xs text-slate-500">
                      <th scope="col" className="px-4 py-2.5 text-left font-medium">Actual \ Pred</th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">REAL</th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">FAKE</th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">UNCERTAIN</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    <tr>
                      <th scope="row" className="px-4 py-3 text-left font-sans text-xs font-semibold text-emerald-800">
                        True REAL
                      </th>
                      <td className="px-3 py-3 text-right font-semibold text-emerald-700">{cm.REAL.REAL}</td>
                      <td className="px-3 py-3 text-right text-slate-700">{cm.REAL.FAKE}</td>
                      <td className="px-3 py-3 text-right text-amber-700">{cm.REAL.UNCERTAIN}</td>
                    </tr>
                    <tr>
                      <th scope="row" className="px-4 py-3 text-left font-sans text-xs font-semibold text-red-800">
                        True FAKE
                      </th>
                      <td className="px-3 py-3 text-right text-slate-700">{cm.FAKE.REAL}</td>
                      <td className="px-3 py-3 text-right font-semibold text-red-700">{cm.FAKE.FAKE}</td>
                      <td className="px-3 py-3 text-right text-amber-700">{cm.FAKE.UNCERTAIN}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            {/* Per-Class & Error Metrics */}
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
              <div className="border-b border-slate-200 bg-slate-50/70 px-5 py-3 text-xs font-semibold text-slate-700">
                Per-Class &amp; Calibration Metrics
              </div>
              <dl className="divide-y divide-slate-100 text-sm">
                <div className="flex items-center justify-between px-5 py-2.5">
                  <dt className="text-slate-600">REAL (Prec / Recall / F1)</dt>
                  <dd className="font-mono text-xs tabular-nums text-slate-900">
                    {evalData.per_class.REAL.precision_pct.toFixed(1)}% /{' '}
                    {evalData.per_class.REAL.recall_overall_pct.toFixed(1)}% /{' '}
                    {evalData.per_class.REAL.f1_score_pct.toFixed(1)}%
                  </dd>
                </div>
                <div className="flex items-center justify-between px-5 py-2.5">
                  <dt className="text-slate-600">FAKE (Prec / Recall / F1)</dt>
                  <dd className="font-mono text-xs tabular-nums text-slate-900">
                    {evalData.per_class.FAKE.precision_pct.toFixed(1)}% /{' '}
                    {evalData.per_class.FAKE.recall_overall_pct.toFixed(1)}% /{' '}
                    {evalData.per_class.FAKE.f1_score_pct.toFixed(1)}%
                  </dd>
                </div>
                <div className="flex items-center justify-between px-5 py-2.5">
                  <dt className="text-slate-600">False Positive / Negative Rate</dt>
                  <dd className="font-mono text-xs tabular-nums text-slate-900">
                    {evalData.false_positive_rate_covered_pct.toFixed(2)}% /{' '}
                    {evalData.false_negative_rate_covered_pct.toFixed(2)}%
                  </dd>
                </div>
                <div className="flex items-center justify-between px-5 py-2.5">
                  <dt className="text-slate-600">Test Log-Loss / Brier Score</dt>
                  <dd className="font-mono text-xs tabular-nums text-slate-900">
                    {evalData.calibration.mean_log_loss.toFixed(4)} /{' '}
                    {evalData.calibration.brier_score.toFixed(4)}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
