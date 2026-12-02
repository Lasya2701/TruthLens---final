import type {AnalysisResult, ModelMetadataResponse} from '../types/analysis';

export class ApiError extends Error {
  status: number;

  constructor(message: string, status = 500) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export async function analyzeNewsText(text: string): Promise<AnalysisResult> {
  let response: Response;
  try {
    response = await fetch('/api/analyze', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({text}),
    });
  } catch {
    throw new ApiError(
      'Unable to reach the TruthLens analysis server. Please check your connection and try again.',
      503
    );
  }

  let data: (AnalysisResult & {error?: string}) | null = null;
  try {
    data = (await response.json()) as AnalysisResult & {error?: string};
  } catch {
    throw new ApiError('Received an unexpected response format from the server.', response.status);
  }

  if (!response.ok) {
    throw new ApiError(
      data?.error || 'Failed to analyze the submitted news text.',
      response.status
    );
  }

  return data;
}

export async function fetchModelInfo(): Promise<ModelMetadataResponse> {
  try {
    const response = await fetch('/api/model-info');
    const data = (await response.json()) as ModelMetadataResponse;
    if (!response.ok) {
      return {
        model_loaded: false,
        error: data?.error || 'Model metadata unavailable.',
      };
    }
    return data;
  } catch {
    return {
      model_loaded: false,
      error: 'Unable to reach the ML backend for model metadata.',
    };
  }
}
