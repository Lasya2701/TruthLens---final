import {AlertTriangle, ArrowLeft, CheckCircle2, HelpCircle, Info} from 'lucide-react';
import type {AnalysisResult} from '../types/analysis';

interface ResultCardProps {
  result: AnalysisResult;
  analyzedText: string;
  onAnalyzeAnother: () => void;
  actionLabel?: string;
}

const UNCERTAIN_RECOMMENDATION =
  'This article could not be reliably classified. Please verify the information using trustworthy sources.';

export function ResultCard({
  result,
  analyzedText,
  onAnalyzeAnother,
  actionLabel = 'Analyze Another Article',
}: ResultCardProps) {
  const pred = result.prediction;
  const isReal = pred === 'REAL';
  const isFake = pred === 'FAKE';
  const isUncertain = pred === 'UNCERTAIN';

  const formattedTime = new Date(result.analyzed_at).toLocaleString(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  });

  const bannerClasses = isReal
    ? 'border-emerald-200/80 bg-emerald-50/50'
    : isFake
      ? 'border-red-200/80 bg-red-50/50'
      : 'border-amber-200/80 bg-amber-50/60';

  const iconBoxClasses = isReal
    ? 'border-emerald-200 bg-emerald-100/80 text-emerald-700'
    : isFake
      ? 'border-red-200 bg-red-100/80 text-red-700'
      : 'border-amber-200 bg-amber-100/80 text-amber-700';

  const titleClasses = isReal
    ? 'text-emerald-900'
    : isFake
      ? 'text-red-900'
      : 'text-amber-900';

  const confidenceClasses = isReal
    ? 'text-emerald-800'
    : isFake
      ? 'text-red-800'
      : 'text-amber-800';

  const categoryTitle = isReal
    ? 'Likely Real News'
    : isFake
      ? 'Likely Fake News'
      : 'Uncertain / Needs Verification';

  const categoryCode = isReal
    ? 'LIKELY REAL NEWS'
    : isFake
      ? 'LIKELY FAKE NEWS'
      : 'UNCERTAIN / NEEDS VERIFICATION';

  const coveragePct =
    result.preprocessing.vocabulary_coverage_pct !== undefined
      ? result.preprocessing.vocabulary_coverage_pct
      : result.preprocessing.ngram_count > 0
        ? (result.preprocessing.matched_vocabulary_features / result.preprocessing.ngram_count) * 100
        : 0;

  return (
    <section
      aria-label="Analysis Result"
      className="rounded-xl border border-slate-200 bg-white overflow-hidden"
    >
      {/* Top verdict summary bar */}
      <div className={`border-b px-6 py-6 sm:px-8 ${bannerClasses}`}>
        <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-3.5">
            <div
              className={`mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border ${iconBoxClasses}`}
            >
              {isReal ? (
                <CheckCircle2 className="h-5 w-5" aria-hidden="true" />
              ) : isFake ? (
                <AlertTriangle className="h-5 w-5" aria-hidden="true" />
              ) : (
                <HelpCircle className="h-5 w-5" aria-hidden="true" />
              )}
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span className="font-medium text-slate-700">{categoryCode}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">{formattedTime}</span>
              </div>
              <h2 className={`mt-1 font-display text-2xl font-bold tracking-tight ${titleClasses}`}>
                {categoryTitle}
              </h2>
            </div>
          </div>

          {/* Model Confidence Score (only shown numerically when reliably calibrated) */}
          <div className="sm:text-right">
            <div className="text-xs font-medium text-slate-600">
              {result.is_calibrated === false
                ? 'Confidence Status'
                : isUncertain
                  ? 'Calibrated Score (Below Threshold)'
                  : 'Calibrated Model Confidence'}
            </div>
            {result.confidence !== null && result.confidence !== undefined ? (
              <div className={`mt-0.5 font-mono text-3xl font-semibold tabular-nums ${confidenceClasses}`}>
                {result.confidence.toFixed(1)}%
              </div>
            ) : (
              <div className="mt-1 font-display text-lg font-semibold text-amber-900">
                Not Assigned (Low Coverage)
              </div>
            )}
          </div>
        </div>

        {/* Probability Distribution Bar (only shown when coverage is sufficient for calibrated scoring) */}
        {result.is_calibrated !== false ? (
          <div className="mt-5">
            <div className="mb-1.5 flex items-center justify-between text-xs text-slate-600">
              <span>
                Real News Probability:{' '}
                <strong className="font-mono font-semibold tabular-nums text-slate-900">
                  {result.probabilities.REAL.toFixed(1)}%
                </strong>
              </span>
              <span>
                Fake News Probability:{' '}
                <strong className="font-mono font-semibold tabular-nums text-slate-900">
                  {result.probabilities.FAKE.toFixed(1)}%
                </strong>
              </span>
            </div>
            <div
              className="flex h-2 w-full overflow-hidden rounded-full bg-slate-200"
              role="img"
              aria-label={`Calibrated probability split: ${result.probabilities.REAL.toFixed(1)}% Real, ${result.probabilities.FAKE.toFixed(1)}% Fake`}
            >
              <div
                className="bg-emerald-600 transition-all duration-200"
                style={{width: `${result.probabilities.REAL}%`}}
              />
              <div
                className="bg-red-600 transition-all duration-200"
                style={{width: `${result.probabilities.FAKE}%`}}
              />
            </div>
          </div>
        ) : (
          <p className="mt-4 text-xs text-amber-900/90">
            Because fewer than {result.uncertainty?.min_matched_features ?? 4} vocabulary features
            matched this article ({result.preprocessing.matched_vocabulary_features} matched), no
            numerical probability is assigned.
          </p>
        )}
      </div>

      {/* Main explanation and details */}
      <div className="space-y-6 px-6 py-6 sm:px-8">
        {isUncertain && (
          <div className="flex items-start gap-3 rounded-lg border border-amber-200 bg-amber-50/70 p-4 text-sm text-amber-950">
            <HelpCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
            <p className="font-medium">{UNCERTAIN_RECOMMENDATION}</p>
          </div>
        )}

        <div>
          <h3 className="font-display text-sm font-semibold text-[#0F1E3D]">
            Classification Explanation
          </h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-700">{result.explanation}</p>
          {result.confidence !== null && result.confidence !== undefined && (
            <p className="mt-1.5 text-xs text-slate-500">
              Note: Confidence scores represent Platt-calibrated statistical agreement with patterns
              in the training and validation corpora—not independent factual verification.
            </p>
          )}
        </div>

        {/* NLP Preprocessing & Top Weighted Signals */}
        <div className="grid grid-cols-1 gap-6 border-t border-slate-100 pt-6 lg:grid-cols-2">
          <div>
            <h3 className="font-display text-sm font-semibold text-[#0F1E3D]">
              NLP Preprocessing Summary
            </h3>
            <dl className="mt-3 divide-y divide-slate-100 border-y border-slate-100 text-sm">
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-600">Cleaned Word Count</dt>
                <dd className="font-mono font-medium tabular-nums text-slate-900">
                  {result.preprocessing.raw_word_count}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-600">Filtered &amp; Stemmed Tokens</dt>
                <dd className="font-mono font-medium tabular-nums text-slate-900">
                  {result.preprocessing.processed_token_count}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-600">Extracted Unigrams &amp; Bigrams</dt>
                <dd className="font-mono font-medium tabular-nums text-slate-900">
                  {result.preprocessing.ngram_count}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-slate-600">Matched TF-IDF Features</dt>
                <dd className="font-mono font-medium tabular-nums text-slate-900">
                  {result.preprocessing.matched_vocabulary_features} ({coveragePct.toFixed(1)}%)
                </dd>
              </div>
            </dl>
          </div>

          <div>
            <h3 className="font-display text-sm font-semibold text-[#0F1E3D]">
              Top Model Feature Contributions
            </h3>
            {result.top_signals.length > 0 ? (
              <div className="mt-3 divide-y divide-slate-100 border-y border-slate-100 text-sm">
                {result.top_signals.map((sig) => (
                  <div key={sig.term} className="flex items-center justify-between py-2.5">
                    <span className="font-mono text-xs text-slate-800">{sig.term}</span>
                    <div className="flex items-center gap-3 text-xs">
                      <span
                        className={
                          sig.direction === 'REAL'
                            ? 'font-medium text-emerald-700'
                            : 'font-medium text-red-700'
                        }
                      >
                        {sig.direction === 'REAL' ? 'Signals Real' : 'Signals Fake'}
                      </span>
                      <span className="font-mono tabular-nums text-slate-500">
                        +{sig.contribution.toFixed(3)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="mt-3 text-sm text-slate-500">
                No overlapping vocabulary features were strong enough to highlight individually for
                this submission.
              </p>
            )}
          </div>
        </div>

        {/* Submitted text preview */}
        <div className="border-t border-slate-100 pt-5">
          <h3 className="font-display text-xs font-semibold text-slate-500">
            Submitted News Excerpt
          </h3>
          <p className="mt-2 line-clamp-4 text-sm leading-relaxed text-slate-600">
            {analyzedText}
          </p>
        </div>

        {/* Mandatory Disclaimer */}
        <div className="flex items-start gap-3 rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-600">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#0F1E3D]" aria-hidden="true" />
          <p>{result.disclaimer}</p>
        </div>

        {/* Bottom action */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-5">
          <div className="text-xs text-slate-500">
            Model: {result.model_info.algorithm}
          </div>
          <button
            type="button"
            onClick={onAnalyzeAnother}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0F1E3D] px-4 py-2.5 text-sm font-medium text-white transition-colors duration-150 hover:bg-[#172B54] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488] focus-visible:ring-offset-2 whitespace-nowrap shrink-0"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            {actionLabel}
          </button>
        </div>
      </div>
    </section>
  );
}
