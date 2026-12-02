import {AlertTriangle, CheckCircle2, FileText, HelpCircle, Search, Trash2} from 'lucide-react';
import {useMemo, useState} from 'react';
import type {HistoryItem, PredictionLabel} from '../types/analysis';
import {ResultCard} from './ResultCard';

type FilterType = 'ALL' | PredictionLabel;

interface HistoryViewProps {
  items: HistoryItem[];
  onDeleteItem: (id: string) => void;
  onClearAll: () => void;
  onGoToAnalyze: () => void;
}

export function HistoryView({
  items,
  onDeleteItem,
  onClearAll,
  onGoToAnalyze,
}: HistoryViewProps) {
  const [searchQuery, setSearchQuery] = useState('');
  const [filter, setFilter] = useState<FilterType>('ALL');
  const [confirmClear, setConfirmClear] = useState(false);
  const [selectedItem, setSelectedItem] = useState<HistoryItem | null>(null);

  const stats = useMemo(() => {
    let real = 0;
    let fake = 0;
    let uncertain = 0;
    let confSum = 0;
    let confCount = 0;

    for (const item of items) {
      if (item.result.prediction === 'REAL') real += 1;
      else if (item.result.prediction === 'FAKE') fake += 1;
      else uncertain += 1;

      if (typeof item.result.confidence === 'number') {
        confSum += item.result.confidence;
        confCount += 1;
      }
    }

    const total = items.length;
    return {
      total,
      real,
      fake,
      uncertain,
      realPct: total > 0 ? (real / total) * 100 : 0,
      fakePct: total > 0 ? (fake / total) * 100 : 0,
      uncertainPct: total > 0 ? (uncertain / total) * 100 : 0,
      avgConfidence: confCount > 0 ? confSum / confCount : null,
    };
  }, [items]);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return items.filter((item) => {
      if (filter !== 'ALL' && item.result.prediction !== filter) {
        return false;
      }
      if (!q) return true;
      return (
        item.excerpt.toLowerCase().includes(q) ||
        item.fullText.toLowerCase().includes(q)
      );
    });
  }, [items, searchQuery, filter]);

  if (selectedItem) {
    return (
      <div className="mx-auto max-w-4xl space-y-6">
        <div className="flex items-center justify-between">
          <h1 className="font-display text-2xl font-bold tracking-tight text-[#0F1E3D]">
            Saved Analysis Record
          </h1>
          <button
            type="button"
            onClick={() => setSelectedItem(null)}
            className="text-sm font-medium text-[#0D9488] hover:text-[#0F766E] transition-colors whitespace-nowrap shrink-0"
          >
            Back to History
          </button>
        </div>
        <ResultCard
          result={selectedItem.result}
          analyzedText={selectedItem.fullText}
          onAnalyzeAnother={() => setSelectedItem(null)}
          actionLabel="Back to History"
        />
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      {/* Header row */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight text-[#0F1E3D] sm:text-3xl">
            Analysis History &amp; Statistics
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Previously analyzed articles stored privately in your browser.{' '}
            <span className="font-mono tabular-nums text-slate-500">
              ({items.length} {items.length === 1 ? 'record' : 'records'})
            </span>
          </p>
        </div>

        {items.length > 0 && (
          <div className="flex items-center gap-2 shrink-0">
            {confirmClear ? (
              <div className="flex items-center gap-2">
                <span className="text-xs text-slate-600">Clear all records?</span>
                <button
                  type="button"
                  onClick={() => {
                    onClearAll();
                    setConfirmClear(false);
                  }}
                  className="rounded-lg bg-red-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-red-700 transition-colors whitespace-nowrap shrink-0"
                >
                  Confirm Clear
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClear(false)}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClear(true)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition-colors hover:border-red-200 hover:bg-red-50 hover:text-red-700 whitespace-nowrap shrink-0"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                Clear History
              </button>
            )}
          </div>
        )}
      </div>

      {/* Category Distribution Statistics & Chart (computed from actual recorded items) */}
      {items.length > 0 && (
        <section
          aria-label="Recorded Category Statistics"
          className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6 space-y-5"
        >
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3.5">
              <div className="text-xs font-medium text-slate-500">Likely Real News</div>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="font-mono text-2xl font-semibold tabular-nums text-emerald-700">
                  {stats.real}
                </span>
                <span className="font-mono text-xs tabular-nums text-slate-500">
                  {stats.realPct.toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3.5">
              <div className="text-xs font-medium text-slate-500">Likely Fake News</div>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="font-mono text-2xl font-semibold tabular-nums text-red-700">
                  {stats.fake}
                </span>
                <span className="font-mono text-xs tabular-nums text-slate-500">
                  {stats.fakePct.toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3.5">
              <div className="text-xs font-medium text-slate-500">Uncertain / Verify</div>
              <div className="mt-1 flex items-baseline justify-between gap-2">
                <span className="font-mono text-2xl font-semibold tabular-nums text-amber-700">
                  {stats.uncertain}
                </span>
                <span className="font-mono text-xs tabular-nums text-slate-500">
                  {stats.uncertainPct.toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-100 bg-slate-50/70 p-3.5">
              <div className="text-xs font-medium text-slate-500">Mean Calibrated Score</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#0F1E3D]">
                {stats.avgConfidence !== null ? `${stats.avgConfidence.toFixed(1)}%` : '—'}
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span className="font-medium text-[#0F1E3D]">Classification Distribution</span>
              <div className="flex flex-wrap items-center gap-4">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-emerald-600" aria-hidden="true" />
                  Likely Real ({stats.real})
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-red-600" aria-hidden="true" />
                  Likely Fake ({stats.fake})
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-amber-500" aria-hidden="true" />
                  Uncertain ({stats.uncertain})
                </span>
              </div>
            </div>
            <div
              className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100"
              role="img"
              aria-label={`Classification chart: ${stats.realPct.toFixed(1)}% Likely Real, ${stats.fakePct.toFixed(1)}% Likely Fake, ${stats.uncertainPct.toFixed(1)}% Uncertain`}
            >
              {stats.real > 0 && (
                <div
                  className="bg-emerald-600 transition-all duration-200"
                  style={{width: `${stats.realPct}%`}}
                />
              )}
              {stats.fake > 0 && (
                <div
                  className="bg-red-600 transition-all duration-200"
                  style={{width: `${stats.fakePct}%`}}
                />
              )}
              {stats.uncertain > 0 && (
                <div
                  className="bg-amber-500 transition-all duration-200"
                  style={{width: `${stats.uncertainPct}%`}}
                />
              )}
            </div>
          </div>
        </section>
      )}

      {/* Search and filter controls */}
      {items.length > 0 && (
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="relative flex-1 max-w-md">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search analyzed headlines or text..."
              aria-label="Search analysis history"
              className="w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#0D9488] focus:outline-none focus:ring-2 focus:ring-[#0D9488]/20"
            />
          </div>

          <div
            role="group"
            aria-label="Filter by prediction"
            className="inline-flex flex-wrap items-center gap-1 self-start rounded-lg bg-slate-100 p-1 sm:self-auto"
          >
            {(
              [
                {id: 'ALL', label: 'All'},
                {id: 'REAL', label: 'Real News'},
                {id: 'FAKE', label: 'Fake News'},
                {id: 'UNCERTAIN', label: 'Uncertain'},
              ] as const
            ).map((tab) => {
              const active = filter === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'bg-white text-[#0F1E3D] shadow-sm'
                      : 'text-slate-600 hover:text-[#0F1E3D]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Empty states or History Table */}
      {items.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white px-6 py-14 text-center">
          <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-500">
            <FileText className="h-5 w-5" aria-hidden="true" />
          </div>
          <h2 className="mt-4 font-display text-base font-semibold text-[#0F1E3D]">
            No Analyzed Articles Yet
          </h2>
          <p className="mx-auto mt-1.5 max-w-md text-sm text-slate-500">
            Articles you submit on the Analyze page are recorded here locally so you can review
            past predictions, calibrated confidence scores, and category statistics.
          </p>
          <button
            type="button"
            onClick={onGoToAnalyze}
            className="mt-5 inline-flex items-center rounded-lg bg-[#0F1E3D] px-4 py-2 text-sm font-medium text-white hover:bg-[#172B54] transition-colors whitespace-nowrap shrink-0"
          >
            Analyze First Article
          </button>
        </div>
      ) : filteredItems.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-700">
            No history records match your current search or filter.
          </p>
          <button
            type="button"
            onClick={() => {
              setSearchQuery('');
              setFilter('ALL');
            }}
            className="mt-3 text-sm font-medium text-[#0D9488] hover:text-[#0F766E] transition-colors"
          >
            Reset Filters
          </button>
        </div>
      ) : (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-semibold text-slate-600">
                  <th scope="col" className="px-5 py-3.5">
                    Article Excerpt
                  </th>
                  <th scope="col" className="px-4 py-3.5 whitespace-nowrap">
                    Prediction
                  </th>
                  <th scope="col" className="px-4 py-3.5 text-right whitespace-nowrap">
                    Confidence
                  </th>
                  <th scope="col" className="px-4 py-3.5 whitespace-nowrap">
                    Analyzed At
                  </th>
                  <th scope="col" className="px-4 py-3.5 text-right whitespace-nowrap">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredItems.map((item) => {
                  const pred = item.result.prediction;
                  const isReal = pred === 'REAL';
                  const isFake = pred === 'FAKE';
                  const formattedDate = new Date(item.createdAt).toLocaleString(undefined, {
                    dateStyle: 'medium',
                    timeStyle: 'short',
                  });

                  return (
                    <tr
                      key={item.id}
                      className="transition-colors hover:bg-slate-50/80"
                    >
                      <td className="max-w-md px-5 py-3.5">
                        <button
                          type="button"
                          onClick={() => setSelectedItem(item)}
                          className="text-left font-medium text-slate-800 hover:text-[#0D9488] transition-colors line-clamp-2"
                        >
                          {item.excerpt}
                        </button>
                      </td>
                      <td className="px-4 py-3.5 whitespace-nowrap">
                        <span
                          className={`inline-flex items-center gap-1.5 font-medium ${
                            isReal
                              ? 'text-emerald-700'
                              : isFake
                                ? 'text-red-700'
                                : 'text-amber-700'
                          }`}
                        >
                          {isReal ? (
                            <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                          ) : isFake ? (
                            <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
                          ) : (
                            <HelpCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
                          )}
                          {isReal
                            ? 'Likely Real News'
                            : isFake
                              ? 'Likely Fake News'
                              : 'Uncertain / Verify'}
                        </span>
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono tabular-nums text-slate-800 whitespace-nowrap">
                        {item.result.confidence !== null && item.result.confidence !== undefined
                          ? `${item.result.confidence.toFixed(1)}%`
                          : 'N/A'}
                      </td>
                      <td className="px-4 py-3.5 font-mono text-xs tabular-nums text-slate-500 whitespace-nowrap">
                        {formattedDate}
                      </td>
                      <td className="px-4 py-3.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-3">
                          <button
                            type="button"
                            onClick={() => setSelectedItem(item)}
                            className="text-xs font-medium text-[#0F1E3D] hover:text-[#0D9488] transition-colors"
                          >
                            View
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteItem(item.id)}
                            aria-label={`Delete history item: ${item.excerpt}`}
                            className="rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600 transition-colors"
                          >
                            <Trash2 className="h-4 w-4" aria-hidden="true" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
