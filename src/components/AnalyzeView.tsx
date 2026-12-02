import {AlertCircle, AlertTriangle, CheckCircle2, HelpCircle, Loader2, RotateCcw, SearchCheck} from 'lucide-react';
import {useId, useMemo, useState, type FormEvent} from 'react';
import type {AnalysisResult, HistoryItem} from '../types/analysis';
import {analyzeNewsText, ApiError} from '../utils/api';
import {ResultCard} from './ResultCard';

const MAX_CHARS = 15000;
const MIN_CHARS = 15;

interface AnalyzeViewProps {
  text: string;
  onTextChange: (value: string) => void;
  activeResult: AnalysisResult | null;
  analyzedText: string;
  history: HistoryItem[];
  onAnalysisComplete: (submittedText: string, result: AnalysisResult) => void;
  onResetResult: () => void;
  onViewHistory: () => void;
}

export function AnalyzeView({
  text,
  onTextChange,
  activeResult,
  analyzedText,
  history,
  onAnalysisComplete,
  onResetResult,
  onViewHistory,
}: AnalyzeViewProps) {
  const textareaId = useId();
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const trimmedLength = text.trim().length;
  const charCount = text.length;
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;
  const isOverLimit = charCount > MAX_CHARS;

  const summary = useMemo(() => {
    let real = 0;
    let fake = 0;
    let uncertain = 0;
    for (const item of history) {
      if (item.result.prediction === 'REAL') real += 1;
      else if (item.result.prediction === 'FAKE') fake += 1;
      else uncertain += 1;
    }
    const total = history.length;
    return {
      total,
      real,
      fake,
      uncertain,
      realPct: total > 0 ? (real / total) * 100 : 0,
      fakePct: total > 0 ? (fake / total) * 100 : 0,
      uncertainPct: total > 0 ? (uncertain / total) * 100 : 0,
    };
  }, [history]);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setErrorMessage(null);

    if (trimmedLength === 0) {
      setErrorMessage('Please paste a news headline or article text before analyzing.');
      return;
    }
    if (trimmedLength < MIN_CHARS) {
      setErrorMessage(
        `Please enter at least ${MIN_CHARS} characters so the NLP pipeline has sufficient text.`
      );
      return;
    }
    if (isOverLimit) {
      setErrorMessage(
        `Input exceeds the ${MAX_CHARS.toLocaleString()} character limit. Please shorten the article text.`
      );
      return;
    }

    setIsLoading(true);
    try {
      const result = await analyzeNewsText(text.trim());
      onAnalysisComplete(text.trim(), result);
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage('An unexpected error occurred while analyzing the article.');
      }
    } finally {
      setIsLoading(false);
    }
  }

  function handleClear() {
    onTextChange('');
    setErrorMessage(null);
    onResetResult();
  }

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      {/* Focused editorial intro */}
      <div className="space-y-2.5">
        <h1 className="font-display text-3xl font-bold tracking-tight text-[#0F1E3D] sm:text-4xl">
          Verify News Text with NLP &amp; Machine Learning
        </h1>
        <p className="max-w-2xl text-base leading-relaxed text-slate-600">
          TruthLens preprocesses news headlines and article text using natural language processing,
          extracts TF-IDF features, and classifies linguistic patterns into Likely Real News, Likely
          Fake News, or Uncertain / Needs Verification using a Platt-calibrated model.
        </p>
      </div>

      {/* Show ResultCard when an analysis result is active, or the Analyze News input workspace */}
      {activeResult ? (
        <ResultCard
          result={activeResult}
          analyzedText={analyzedText}
          onAnalyzeAnother={handleClear}
        />
      ) : (
        <>
          <section
            aria-labelledby="analyze-heading"
            className="rounded-xl border border-slate-200 bg-white p-6 sm:p-8"
          >
            <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
              <div>
                <h2
                  id="analyze-heading"
                  className="font-display text-lg font-semibold text-[#0F1E3D]"
                >
                  Analyze News
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Paste a news headline or complete article below to run 3-category classification.
                </p>
              </div>
            </div>

            <form onSubmit={handleSubmit} noValidate className="mt-5 space-y-4">
              <div>
                <label htmlFor={textareaId} className="sr-only">
                  News headline or article text
                </label>
                <textarea
                  id={textareaId}
                  rows={9}
                  value={text}
                  onChange={(e) => {
                    onTextChange(e.target.value);
                    if (errorMessage) setErrorMessage(null);
                  }}
                  disabled={isLoading}
                  placeholder="Paste a news headline or complete article text here..."
                  aria-invalid={Boolean(errorMessage || isOverLimit)}
                  className={`w-full resize-y rounded-lg border bg-slate-50/50 px-4 py-3.5 text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 transition-colors duration-150 focus:bg-white focus:outline-none focus:ring-2 ${
                    isOverLimit || errorMessage
                      ? 'border-red-300 focus:border-red-500 focus:ring-red-500/20'
                      : 'border-slate-200 focus:border-[#0D9488] focus:ring-[#0D9488]/20'
                  }`}
                />

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                  <div className="flex items-center gap-2 font-mono tabular-nums">
                    <span className={isOverLimit ? 'font-semibold text-red-600' : ''}>
                      {charCount.toLocaleString()} / {MAX_CHARS.toLocaleString()} characters
                    </span>
                    <span aria-hidden="true">·</span>
                    <span>
                      {wordCount.toLocaleString()} {wordCount === 1 ? 'word' : 'words'}
                    </span>
                  </div>
                  <span>Minimum {MIN_CHARS} characters required</span>
                </div>
              </div>

              {errorMessage && (
                <div
                  role="alert"
                  className="flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" aria-hidden="true" />
                  <span>{errorMessage}</span>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-end gap-3 pt-1">
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={isLoading || charCount === 0}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 transition-colors duration-150 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488] whitespace-nowrap shrink-0"
                >
                  <RotateCcw className="h-4 w-4" aria-hidden="true" />
                  Clear
                </button>

                <button
                  type="submit"
                  disabled={isLoading || isOverLimit}
                  className="inline-flex items-center gap-2 rounded-lg bg-[#0F1E3D] px-5 py-2.5 text-sm font-medium text-white transition-colors duration-150 hover:bg-[#172B54] disabled:cursor-not-allowed disabled:opacity-60 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488] focus-visible:ring-offset-2 whitespace-nowrap shrink-0"
                >
                  {isLoading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                      Analyzing Article...
                    </>
                  ) : (
                    <>
                      <SearchCheck className="h-4 w-4" aria-hidden="true" />
                      Analyze News
                    </>
                  )}
                </button>
              </div>
            </form>
          </section>

          {/* Compact Session Overview (only shown when user has saved analyses) */}
          {summary.total > 0 && (
            <section
              aria-labelledby="session-summary-heading"
              className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2
                  id="session-summary-heading"
                  className="font-display text-sm font-semibold text-[#0F1E3D]"
                >
                  Recorded Analyses Overview
                </h2>
                <button
                  type="button"
                  onClick={onViewHistory}
                  className="text-xs font-medium text-[#0D9488] hover:text-[#0F766E] transition-colors whitespace-nowrap shrink-0"
                >
                  View Full History &amp; Charts
                </button>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div>
                  <div className="text-xs text-slate-500">Total Analyzed</div>
                  <div className="mt-0.5 font-mono text-xl font-semibold tabular-nums text-[#0F1E3D]">
                    {summary.total}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Likely Real</div>
                  <div className="mt-0.5 font-mono text-xl font-semibold tabular-nums text-emerald-700">
                    {summary.real}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Likely Fake</div>
                  <div className="mt-0.5 font-mono text-xl font-semibold tabular-nums text-red-700">
                    {summary.fake}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Uncertain</div>
                  <div className="mt-0.5 font-mono text-xl font-semibold tabular-nums text-amber-700">
                    {summary.uncertain}
                  </div>
                </div>
              </div>

              <div
                className="mt-4 flex h-2 w-full overflow-hidden rounded-full bg-slate-100"
                role="img"
                aria-label={`Recorded distribution: ${summary.real} Likely Real, ${summary.fake} Likely Fake, ${summary.uncertain} Uncertain`}
              >
                {summary.real > 0 && (
                  <div className="bg-emerald-600" style={{width: `${summary.realPct}%`}} />
                )}
                {summary.fake > 0 && (
                  <div className="bg-red-600" style={{width: `${summary.fakePct}%`}} />
                )}
                {summary.uncertain > 0 && (
                  <div className="bg-amber-500" style={{width: `${summary.uncertainPct}%`}} />
                )}
              </div>
            </section>
          )}

          {/* Concise 3-Category Classification Reference */}
          <section
            aria-label="Classification Categories"
            className="grid grid-cols-1 gap-4 sm:grid-cols-3"
          >
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-emerald-800">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
                Likely Real News
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                Strong statistical alignment with measured, attribution-grounded reporting patterns
                above the calibrated confidence threshold.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-red-800">
                <AlertTriangle className="h-4 w-4 shrink-0 text-red-600" aria-hidden="true" />
                Likely Fake News
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                Strong alignment with sensationalist, pseudoscientific, or fabricated headline and
                body phrasing patterns.
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-amber-800">
                <HelpCircle className="h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
                Uncertain / Needs Verification
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                Triggered when calibrated confidence is borderline or vocabulary coverage is too low
                for a reliable prediction.
              </p>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
