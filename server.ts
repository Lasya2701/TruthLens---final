import fs from 'node:fs';
import path from 'node:path';
import express, {type Request, type Response} from 'express';
import {TruthLensRuntime, type MlPredictResponse} from './mlRuntime.ts';

const PORT = Number(process.env.PORT) || 3000;
const MAX_TEXT_LENGTH = 15000;
const MIN_TEXT_LENGTH = 15;

const DISCLAIMER =
  'TruthLens provides AI-based preliminary news classification. It does not independently verify factual claims. Always consult trustworthy sources before accepting or sharing information.';

const UNCERTAIN_RECOMMENDATION =
  'This article could not be reliably classified. Please verify the information using trustworthy sources.';

let mlRuntime: TruthLensRuntime | null = null;
let mlLoadError: string | null = null;

function getMlRuntime(): TruthLensRuntime {
  if (mlRuntime) {
    return mlRuntime;
  }
  mlRuntime = TruthLensRuntime.loadFromDisk(process.cwd());
  mlLoadError = null;
  return mlRuntime;
}

function buildGroundedExplanation(mlData: MlPredictResponse): string {
  const {prediction, confidence, preprocessing, top_signals, uncertainty} = mlData;
  const matched = preprocessing.matched_vocabulary_features;
  const tokens = preprocessing.processed_token_count;

  const termsText =
    top_signals.length > 0
      ? ` Top weighted features in the text include ${top_signals
          .slice(0, 4)
          .map((s) => `"${s.term}"`)
          .join(', ')}.`
      : '';

  if (prediction === 'UNCERTAIN') {
    const lowCoverage = uncertainty.reasons.includes('insufficient_vocabulary_coverage');
    const lowMargin = uncertainty.reasons.includes('low_confidence_margin');

    if (lowCoverage && lowMargin) {
      return (
        `After NLP preprocessing (${tokens} processed tokens, ${matched} of ${preprocessing.ngram_count} n-grams matched), ` +
        `the article both fell below the minimum vocabulary coverage (${uncertainty.min_matched_features} features) and produced a low calibrated margin. ` +
        `${UNCERTAIN_RECOMMENDATION}`
      );
    }
    if (lowCoverage) {
      return (
        `After NLP preprocessing (${tokens} processed tokens), only ${matched} n-grams matched the trained TF-IDF vocabulary ` +
        `(below the validation-derived minimum of ${uncertainty.min_matched_features} features). Because most phrasing falls outside the model's trained domain, ` +
        `${UNCERTAIN_RECOMMENDATION}`
      );
    }
    return (
      `After NLP preprocessing (${tokens} processed tokens, ${matched} matched TF-IDF features), ` +
      `the calibrated model probability (${confidence !== null ? confidence.toFixed(1) : 'N/A'}%) fell below the validation-derived threshold (${uncertainty.confidence_threshold_pct.toFixed(1)}%). ` +
      `${UNCERTAIN_RECOMMENDATION}${termsText}`
    );
  }

  const confText = confidence !== null ? `${confidence.toFixed(1)}%` : 'calibrated';
  if (prediction === 'REAL') {
    return (
      `After NLP preprocessing (${tokens} processed tokens, ${matched} matched TF-IDF features), ` +
      `the Platt-calibrated Logistic Regression model assigned a ${confText} score to LIKELY REAL NEWS based on measured, attribution-oriented linguistic patterns.${termsText}`
    );
  }

  return (
    `After NLP preprocessing (${tokens} processed tokens, ${matched} matched TF-IDF features), ` +
    `the Platt-calibrated Logistic Regression model assigned a ${confText} score to LIKELY FAKE NEWS based on sensationalist or unverified linguistic patterns.${termsText}`
  );
}

async function createApp() {
  try {
    getMlRuntime();
  } catch (err) {
    mlLoadError = err instanceof Error ? err.message : 'Failed to load trained ML artifact.';
    console.error('[TruthLens ML] Startup load error:', mlLoadError);
  }

  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({limit: '64kb'}));

  app.get('/api/health', (_req: Request, res: Response) => {
    try {
      const runtime = getMlRuntime();
      const info = runtime.getModelInfoPayload();
      const meta = info.metadata as {vocabulary_size?: number} | undefined;
      res.status(200).json({
        status: 'ok',
        ml_service: {
          status: 'ok',
          model_loaded: true,
          vocabulary_size: meta?.vocabulary_size ?? 0,
          runtime: 'node-native',
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : mlLoadError || 'ML model unavailable';
      res.status(503).json({
        status: 'unavailable',
        error: msg,
      });
    }
  });

  app.get('/api/model-info', (_req: Request, res: Response) => {
    try {
      const runtime = getMlRuntime();
      res.status(200).json(runtime.getModelInfoPayload());
    } catch (err) {
      const msg = err instanceof Error ? err.message : mlLoadError || 'Model artifact not loaded.';
      res.status(503).json({
        model_loaded: false,
        error: msg,
      });
    }
  });

  app.post('/api/analyze', (req: Request, res: Response) => {
    const body = req.body as {headline?: unknown; text?: unknown} | undefined;
    if (!body || typeof body !== 'object') {
      res.status(400).json({error: 'Invalid JSON request body.'});
      return;
    }

    const rawHeadline = typeof body.headline === 'string' ? body.headline.trim() : '';
    const rawText = typeof body.text === 'string' ? body.text.trim() : '';

    if (!rawText && !rawHeadline) {
      res.status(400).json({error: 'Please enter a news headline or article text to analyze.'});
      return;
    }

    const combinedText =
      rawHeadline && rawText && rawText !== rawHeadline
        ? `${rawHeadline}. ${rawText}`
        : rawText || rawHeadline;

    if (combinedText.length < MIN_TEXT_LENGTH) {
      res.status(400).json({
        error: `Please enter at least ${MIN_TEXT_LENGTH} characters so the NLP model has enough context to analyze.`,
      });
      return;
    }

    if (combinedText.length > MAX_TEXT_LENGTH) {
      res.status(413).json({
        error: `Submitted text exceeds the maximum limit of ${MAX_TEXT_LENGTH.toLocaleString()} characters.`,
      });
      return;
    }

    try {
      const runtime = getMlRuntime();
      const mlPayload = runtime.predict(combinedText);

      if (mlPayload.preprocessing.processed_token_count < 2) {
        res.status(400).json({
          error:
            'Input contains too few meaningful words after stopword filtering. Please provide a complete headline or article excerpt.',
        });
        return;
      }

      res.status(200).json({
        ...mlPayload,
        explanation: buildGroundedExplanation(mlPayload),
        disclaimer: DISCLAIMER,
        analyzed_at: new Date().toISOString(),
      });
    } catch (err) {
      console.error('Error running ML inference:', err);
      res.status(503).json({
        error: 'The ML classification model could not be loaded. Please try again shortly.',
      });
    }
  });

  const distDir = path.resolve(process.cwd(), 'dist');
  const hasBuiltDist = fs.existsSync(path.join(distDir, 'index.html'));
  const isProd =
    process.env.NODE_ENV === 'production' ||
    (process.env.npm_lifecycle_event === 'start' && hasBuiltDist);

  if (isProd && hasBuiltDist) {
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`TruthLens server running on http://0.0.0.0:${PORT}`);
  });

  const shutdown = () => {
    server.close();
    process.exit(0);
  };

  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

createApp().catch((err) => {
  console.error('Failed to start TruthLens server:', err);
  process.exit(1);
});
