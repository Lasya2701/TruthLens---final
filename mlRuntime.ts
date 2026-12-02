import fs from 'node:fs';
import path from 'node:path';

export interface TopSignal {
  term: string;
  contribution: number;
  direction: 'REAL' | 'FAKE';
}

export interface MlPredictResponse {
  prediction: 'REAL' | 'FAKE' | 'UNCERTAIN';
  leaning: 'REAL' | 'FAKE';
  confidence: number | null;
  is_calibrated: boolean;
  probabilities: {
    REAL: number;
    FAKE: number;
  };
  uncertainty: {
    is_uncertain: boolean;
    reasons: string[];
    confidence_threshold_pct: number;
    min_matched_features: number;
  };
  preprocessing: {
    raw_word_count: number;
    processed_token_count: number;
    ngram_count: number;
    matched_vocabulary_features: number;
    vocabulary_coverage_pct: number;
  };
  top_signals: TopSignal[];
  model_info: {
    algorithm: string;
    vocabulary_size: number;
    training_samples: number;
    validation_samples?: number;
    cv_accuracy?: number;
    calibration_method?: string;
  };
}

interface ModelArtifact {
  metadata: {
    algorithm?: string;
    training_samples?: number;
    validation_samples?: number;
    cv_accuracy?: number;
    calibration_method?: string;
    [key: string]: unknown;
  };
  vectorizer: {
    min_df: number;
    max_df_ratio?: number;
    max_features: number;
    sublinear_tf: boolean;
    vocab: Record<string, number>;
    idf: number[];
    mean_idf?: number;
  };
  classifier: {
    type?: string;
    weights?: number[];
    bias?: number;
    feature_log_odds?: number[];
    log_prior_odds?: number;
  };
  calibrator?: {
    scale?: number;
    shift?: number;
  };
  abstention?: {
    confidence_threshold: number;
    min_matched_features: number;
    min_coverage_ratio?: number;
    [key: string]: unknown;
  };
}

const ENGLISH_STOPWORDS = new Set([
  'a', 'an', 'the', 'and', 'or', 'but', 'if', 'while', 'with', 'of', 'at',
  'by', 'for', 'to', 'from', 'in', 'on', 'into', 'onto', 'upon', 'out', 'up',
  'down', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there',
  'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more',
  'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
  'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should',
  'now', 'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
  'had', 'having', 'do', 'does', 'did', 'doing', 'as', 'until', 'about', 'against',
  'between', 'through', 'during', 'before', 'after', 'above', 'below', 'off',
  'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
  'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her',
  'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs',
  'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those',
  'because', 'could', 'would', 'might', 'must', 'shall', 'also', 'may',
]);

const CONTRACTIONS: Array<[string, string]> = [
  ["don't", 'do not'],
  ["doesn't", 'does not'],
  ["didn't", 'did not'],
  ["won't", 'will not'],
  ["wouldn't", 'would not'],
  ["can't", 'cannot'],
  ["couldn't", 'could not'],
  ["shouldn't", 'should not'],
  ["isn't", 'is not'],
  ["aren't", 'are not'],
  ["wasn't", 'was not'],
  ["weren't", 'were not'],
  ["haven't", 'have not'],
  ["hasn't", 'has not'],
  ["hadn't", 'had not'],
  ["it's", 'it is'],
  ["that's", 'that is'],
  ["there's", 'there is'],
  ["they're", 'they are'],
  ["we're", 'we are'],
  ["you're", 'you are'],
  ["i'm", 'i am'],
];

const ACRONYM_WHITELIST = new Set([
  'NASA', 'NATO', 'USSR', 'WHO', 'FDA', 'CDC', 'USDA',
  'NOAA', 'FEMA', 'IEEE', 'HTTP', 'HTML', 'SARS', 'AIDS',
]);

const PRETTY_SIGNAL_MAP: Record<string, string> = {
  tok_pct_triple_digit: 'percentage >= 100%',
  tok_pct_decimal: 'decimal percentage',
  tok_pct_standard: 'standard percentage',
  tok_decimal: 'decimal measurement',
  tok_year: 'calendar year',
  tok_exclamation: 'exclamation punctuation',
  tok_allcaps_emphasis: 'all-caps emphasis',
};

function sigmoid(z: number): number {
  if (z >= 0) {
    return 1.0 / (1.0 + Math.exp(-z));
  }
  const expPos = Math.exp(z);
  return expPos / (1.0 + expPos);
}

function roundTo(val: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(val * factor) / factor;
}

function simpleStem(rawWord: string): string {
  let word = rawWord;
  if (word.startsWith('__') || word.length <= 3) {
    return word;
  }

  if (word.endsWith('ies') && word.length > 4) {
    word = word.slice(0, -3) + 'y';
  } else if (word.endsWith('ied') && word.length > 4) {
    word = word.slice(0, -3) + 'y';
  } else if (word.endsWith('sses') && word.length > 5) {
    word = word.slice(0, -2);
  } else if (
    word.endsWith('s') &&
    !word.endsWith('ss') &&
    !word.endsWith('us') &&
    !word.endsWith('is') &&
    word.length > 3
  ) {
    word = word.slice(0, -1);
  }

  for (const suffix of ['ational', 'tional', 'ization', 'fulness', 'ousness', 'iveness']) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 3) {
      const base = word.slice(0, -suffix.length);
      return base + (suffix === 'ational' || suffix === 'ization' ? 'ate' : '');
    }
  }

  for (const suffix of ['ment', 'ness', 'able', 'ible', 'ance', 'ence', 'ally', 'ing', 'ed', 'ly']) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 3) {
      let stem = word.slice(0, -suffix.length);
      if (
        stem.length >= 3 &&
        stem[stem.length - 1] === stem[stem.length - 2] &&
        stem[stem.length - 1] !== 'l' &&
        stem[stem.length - 1] !== 's' &&
        stem[stem.length - 1] !== 'z'
      ) {
        stem = stem.slice(0, -1);
      }
      return stem;
    }
  }

  for (const suffix of ['er', 'or']) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 5) {
      let stem = word.slice(0, -suffix.length);
      if (
        stem.length >= 3 &&
        stem[stem.length - 1] === stem[stem.length - 2] &&
        stem[stem.length - 1] !== 'l' &&
        stem[stem.length - 1] !== 's' &&
        stem[stem.length - 1] !== 'z'
      ) {
        stem = stem.slice(0, -1);
      }
      return stem;
    }
  }

  return word;
}

function cleanText(rawText: string): string {
  const normalized = rawText
    .replace(/\u2019/g, "'")
    .replace(/\u2018/g, "'")
    .replace(/\u201c/g, '"')
    .replace(/\u201d/g, '"')
    .replace(/\u2014/g, ' ')
    .replace(/\u2013/g, ' ');

  const exclamCount = (normalized.match(/!/g) || []).length;
  const allcapsMatches = normalized.match(/\b[A-Z]{4,}\b/g) || [];
  const allcapsWords = allcapsMatches.filter((w) => !ACRONYM_WHITELIST.has(w));

  let text = normalized.toLowerCase();
  text = text.replace(/<[^>]+>/g, ' ');
  text = text.replace(/https?:\/\/\S+|www\.\S+/gi, ' ');
  text = text.replace(/\b[\w.+-]+@[\w-]+\.[\w.-]+\b/g, ' ');

  for (const [contraction, expansion] of CONTRACTIONS) {
    if (text.includes(contraction)) {
      text = text.split(contraction).join(expansion);
    }
  }

  text = text.replace(/\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent\b)/gi, (_m, numStr: string) => {
    const cleanNum = numStr.replace(/,/g, '');
    const val = Number(cleanNum);
    if (!Number.isFinite(val)) return ' percent ';
    if (val >= 100.0) return ' tok_pct_triple_digit percent ';
    if (cleanNum.includes('.')) return ' tok_pct_decimal percent ';
    return ' tok_pct_standard percent ';
  });

  text = text.replace(/\b\d+\.\d+\b/g, ' tok_decimal ');
  text = text.replace(/\b(19\d{2}|20[0-3]\d)\b/g, ' tok_year ');
  text = text.replace(/[^a-z_\s]/g, ' ');

  if (exclamCount >= 1) {
    text += ' tok_exclamation';
  }
  if (allcapsWords.length >= 2) {
    text += ' tok_allcaps_emphasis';
  }

  return text.replace(/\s+/g, ' ').trim();
}

function tokenize(cleaned: string): string[] {
  if (!cleaned) return [];
  const rawTokens = cleaned.split(' ');
  const tokens: string[] = [];
  for (const tok of rawTokens) {
    if (!tok) continue;
    if (tok.startsWith('tok_')) {
      tokens.push(tok);
      continue;
    }
    if (tok.length < 2) continue;
    if (ENGLISH_STOPWORDS.has(tok)) continue;
    const processed = simpleStem(tok);
    if (processed.length >= 2) {
      tokens.push(processed);
    }
  }
  return tokens;
}

function extractNgrams(tokens: string[]): string[] {
  const lexicalTokens = tokens.filter((t) => !t.startsWith('tok_'));
  const styleTokens = tokens.filter((t) => t.startsWith('tok_'));
  const features = [...lexicalTokens, ...styleTokens];
  for (let i = 0; i < lexicalTokens.length - 1; i += 1) {
    features.push(`${lexicalTokens[i]} ${lexicalTokens[i + 1]}`);
  }
  return features;
}

function preprocessDocument(rawText: string): {
  rawWordCount: number;
  lexicalTokenCount: number;
  ngrams: string[];
} {
  const cleaned = cleanText(rawText);
  const rawWordCount = cleaned
    ? cleaned.split(' ').filter((w) => w && !w.startsWith('tok_')).length
    : 0;
  const tokens = tokenize(cleaned);
  const ngrams = extractNgrams(tokens);
  const lexicalTokenCount = tokens.filter((t) => !t.startsWith('tok_')).length;
  return {rawWordCount, lexicalTokenCount, ngrams};
}

export class TruthLensRuntime {
  artifact: ModelArtifact;
  vocab: Map<string, number>;
  invVocab: Map<number, string>;
  idf: number[];
  meanIdf: number;
  sublinearTf: boolean;
  weights: number[];
  bias: number;
  plattScale: number;
  plattShift: number;
  confThreshold: number;
  minMatched: number;
  minCovRatio: number;
  evaluationReport: Record<string, unknown> | null;

  constructor(artifact: ModelArtifact, evaluationReport: Record<string, unknown> | null) {
    this.artifact = artifact;
    this.evaluationReport = evaluationReport;

    this.vocab = new Map<string, number>();
    this.invVocab = new Map<number, string>();
    for (const [term, idx] of Object.entries(artifact.vectorizer.vocab)) {
      this.vocab.set(term, idx);
      this.invVocab.set(idx, term);
    }

    this.idf = artifact.vectorizer.idf;
    this.meanIdf =
      typeof artifact.vectorizer.mean_idf === 'number'
        ? artifact.vectorizer.mean_idf
        : this.idf.length > 0
          ? this.idf.reduce((a, b) => a + b, 0) / this.idf.length
          : 1.0;
    this.sublinearTf = Boolean(artifact.vectorizer.sublinear_tf);

    const ctype = artifact.classifier.type || 'logistic_regression';
    if (ctype === 'multinomial_nb') {
      this.weights = artifact.classifier.feature_log_odds || [];
      this.bias = artifact.classifier.log_prior_odds || 0;
    } else {
      this.weights = artifact.classifier.weights || [];
      this.bias = artifact.classifier.bias || 0;
    }

    this.plattScale = artifact.calibrator?.scale ?? 1.0;
    this.plattShift = artifact.calibrator?.shift ?? 0.0;
    this.confThreshold = artifact.abstention?.confidence_threshold ?? 0.65;
    this.minMatched = artifact.abstention?.min_matched_features ?? 5;
    this.minCovRatio = artifact.abstention?.min_coverage_ratio ?? 0.15;
  }

  public static loadFromDisk(baseDir = process.cwd()): TruthLensRuntime {
    const modelPath = path.resolve(baseDir, 'ml_service', 'artifacts', 'truthlens_model.json');
    if (!fs.existsSync(modelPath)) {
      throw new Error(`Trained model artifact not found at ${modelPath}`);
    }
    const artifact = JSON.parse(fs.readFileSync(modelPath, 'utf-8')) as ModelArtifact;

    const reportPath = path.resolve(baseDir, 'ml_service', 'artifacts', 'evaluation_report.json');
    let evaluationReport: Record<string, unknown> | null = null;
    if (fs.existsSync(reportPath)) {
      evaluationReport = JSON.parse(fs.readFileSync(reportPath, 'utf-8')) as Record<string, unknown>;
    }
    return new TruthLensRuntime(artifact, evaluationReport);
  }

  public getModelInfoPayload(): Record<string, unknown> {
    return {
      model_loaded: true,
      metadata: this.artifact.metadata,
      abstention: this.artifact.abstention ?? {
        confidence_threshold: this.confThreshold,
        min_matched_features: this.minMatched,
        min_coverage_ratio: this.minCovRatio,
      },
      evaluation: this.evaluationReport,
    };
  }

  public predict(rawText: string): MlPredictResponse {
    const prep = preprocessDocument(rawText);
    const counts = new Map<string, number>();
    for (const term of prep.ngrams) {
      counts.set(term, (counts.get(term) ?? 0) + 1);
    }

    const vec = new Map<number, number>();
    let normSq = 0.0;
    let oovNormSq = 0.0;

    for (const [term, tf] of counts.entries()) {
      const tfWeight = this.sublinearTf ? 1.0 + Math.log(tf) : tf;
      const idx = this.vocab.get(term);
      if (idx === undefined) {
        if (!term.includes(' ')) {
          const oovVal = tfWeight * this.meanIdf;
          oovNormSq += oovVal * oovVal;
        }
        continue;
      }
      const val = tfWeight * this.idf[idx];
      vec.set(idx, val);
      normSq += val * val;
    }

    const totalNormSq = normSq + 0.5 * oovNormSq;
    if (totalNormSq > 0.0) {
      const invNorm = 1.0 / Math.sqrt(totalNormSq);
      for (const [idx, val] of vec.entries()) {
        vec.set(idx, val * invNorm);
      }
    }

    const matchedFeatures = vec.size;
    const totalNgrams = prep.ngrams.length;
    const coverageRatio = totalNgrams > 0 ? matchedFeatures / totalNgrams : 0.0;

    let rawZ = this.bias;
    for (const [idx, val] of vec.entries()) {
      if (idx < this.weights.length) {
        rawZ += this.weights[idx] * val;
      }
    }

    const pFake = sigmoid(this.plattScale * rawZ + this.plattShift);
    const pReal = 1.0 - pFake;
    const maxProb = Math.max(pFake, pReal);
    const leaningLabel: 'REAL' | 'FAKE' = pFake >= 0.5 ? 'FAKE' : 'REAL';

    const reasons: string[] = [];
    if (matchedFeatures < this.minMatched) {
      reasons.push('insufficient_vocabulary_coverage');
    }
    if (maxProb < this.confThreshold) {
      reasons.push('low_confidence_margin');
    }
    if (
      totalNgrams > 0 &&
      coverageRatio < this.minCovRatio &&
      matchedFeatures < this.minMatched + 3
    ) {
      if (!reasons.includes('insufficient_vocabulary_coverage')) {
        reasons.push('insufficient_vocabulary_coverage');
      }
    }

    const finalLabel: 'REAL' | 'FAKE' | 'UNCERTAIN' =
      reasons.length > 0 ? 'UNCERTAIN' : leaningLabel;

    const contributions: Array<[string, number]> = [];
    for (const [idx, tfidfVal] of vec.entries()) {
      if (idx < this.weights.length) {
        const contrib = this.weights[idx] * tfidfVal;
        if (Math.abs(contrib) > 1e-6) {
          const term = this.invVocab.get(idx);
          if (term) {
            contributions.push([term, contrib]);
          }
        }
      }
    }

    const directional =
      leaningLabel === 'FAKE'
        ? contributions.filter((c) => c[1] > 0).sort((a, b) => b[1] - a[1])
        : contributions.filter((c) => c[1] < 0).sort((a, b) => a[1] - b[1]);

    const topSignals: TopSignal[] = directional.slice(0, 5).map(([term, score]) => ({
      term: PRETTY_SIGNAL_MAP[term] ?? term,
      contribution: roundTo(Math.abs(score), 4),
      direction: score > 0 ? 'FAKE' : 'REAL',
    }));

    const hasLowCoverage = reasons.includes('insufficient_vocabulary_coverage');
    const reportedConfidence: number | null = hasLowCoverage ? null : roundTo(maxProb * 100.0, 2);

    return {
      prediction: finalLabel,
      leaning: leaningLabel,
      confidence: reportedConfidence,
      is_calibrated: !hasLowCoverage,
      probabilities: {
        REAL: roundTo(pReal * 100.0, 2),
        FAKE: roundTo(pFake * 100.0, 2),
      },
      uncertainty: {
        is_uncertain: finalLabel === 'UNCERTAIN',
        reasons,
        confidence_threshold_pct: roundTo(this.confThreshold * 100.0, 1),
        min_matched_features: this.minMatched,
      },
      preprocessing: {
        raw_word_count: prep.rawWordCount,
        processed_token_count: prep.lexicalTokenCount,
        ngram_count: totalNgrams,
        matched_vocabulary_features: matchedFeatures,
        vocabulary_coverage_pct: roundTo(coverageRatio * 100.0, 1),
      },
      top_signals: topSignals,
      model_info: {
        algorithm: this.artifact.metadata.algorithm ?? 'TF-IDF + Logistic Regression',
        vocabulary_size: this.vocab.size,
        training_samples: Number(this.artifact.metadata.training_samples ?? 0),
        validation_samples: Number(this.artifact.metadata.validation_samples ?? 0),
        cv_accuracy:
          typeof this.artifact.metadata.cv_accuracy === 'number'
            ? this.artifact.metadata.cv_accuracy
            : undefined,
        calibration_method:
          this.artifact.metadata.calibration_method ?? 'Validation Platt Scaling',
      },
    };
  }
}
