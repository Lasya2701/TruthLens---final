import type {AnalysisResult, HistoryItem} from '../types/analysis';

const STORAGE_KEY = 'truthlens_analysis_history_v1';
const MAX_HISTORY_ITEMS = 100;

export function buildExcerpt(text: string, maxLength = 120): string {
  const normalized = text.replace(/\s+/g, ' ').trim();
  if (normalized.length <= maxLength) {
    return normalized;
  }
  return `${normalized.slice(0, maxLength - 1).trimEnd()}…`;
}

export function loadHistory(): HistoryItem[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is HistoryItem =>
        Boolean(
          item &&
            typeof item.id === 'string' &&
            typeof item.excerpt === 'string' &&
            typeof item.fullText === 'string' &&
            typeof item.createdAt === 'string' &&
            item.result &&
            (item.result.prediction === 'REAL' ||
              item.result.prediction === 'FAKE' ||
              item.result.prediction === 'UNCERTAIN')
        )
    );
  } catch {
    return [];
  }
}

export function saveHistory(items: HistoryItem[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(items.slice(0, MAX_HISTORY_ITEMS)));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

export function createHistoryEntry(text: string, result: AnalysisResult): HistoryItem {
  const id =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;

  return {
    id,
    excerpt: buildExcerpt(text),
    fullText: text.trim(),
    result,
    createdAt: result.analyzed_at || new Date().toISOString(),
  };
}
