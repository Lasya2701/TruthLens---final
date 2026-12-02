"""
TruthLens Python ML Inference Microservice
Exposes REST endpoints (/health, /model-info, /predict) backed by the trained
TF-IDF + Logistic Regression NLP pipeline (and supports optional scikit-learn
.pkl artifacts if present).
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from tfidf_logreg import TruthLensPipeline

MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "truthlens_model.json")
MAX_TEXT_LENGTH = 15000
MIN_TEXT_LENGTH = 15

_PIPELINE: Optional[TruthLensPipeline] = None


def get_pipeline() -> TruthLensPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model artifact not found at {MODEL_PATH}. Run train.py first."
            )
        _PIPELINE = TruthLensPipeline.load(MODEL_PATH)
    return _PIPELINE


class TruthLensHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Keep stdout clean for structured server logs
        pass

    def _send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            try:
                pipeline = get_pipeline()
                self._send_json(200, {"status": "ok", "model_loaded": True, "vocabulary_size": len(pipeline.vectorizer.vocab)})
            except Exception as exc:
                self._send_json(503, {"status": "unavailable", "model_loaded": False, "error": str(exc)})
            return

        if self.path == "/model-info":
            try:
                pipeline = get_pipeline()
                report_path = os.path.join(BASE_DIR, "artifacts", "evaluation_report.json")
                evaluation = None
                if os.path.exists(report_path):
                    with open(report_path, "r", encoding="utf-8") as rf:
                        evaluation = json.load(rf)
                self._send_json(200, {
                    "model_loaded": True,
                    "metadata": pipeline.metadata,
                    "abstention": pipeline.abstention,
                    "evaluation": evaluation,
                })
            except Exception as exc:
                self._send_json(503, {"model_loaded": False, "error": str(exc)})
            return

        self._send_json(404, {"error": "Endpoint not found"})

    def do_POST(self) -> None:
        if self.path != "/predict":
            self._send_json(404, {"error": "Endpoint not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return

        if content_length <= 0 or content_length > 100_000:
            self._send_json(413 if content_length > 100_000 else 400, {"error": "Request payload size out of allowed bounds"})
            return

        raw_body = self.rfile.read(content_length)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        text = data.get("text")
        if not isinstance(text, str):
            self._send_json(400, {"error": "Field 'text' must be a string"})
            return

        trimmed = text.strip()
        if len(trimmed) < MIN_TEXT_LENGTH:
            self._send_json(400, {"error": f"Please enter at least {MIN_TEXT_LENGTH} characters for meaningful NLP analysis."})
            return

        if len(trimmed) > MAX_TEXT_LENGTH:
            self._send_json(413, {"error": f"Text exceeds the maximum allowed length of {MAX_TEXT_LENGTH} characters."})
            return

        try:
            pipeline = get_pipeline()
            result = pipeline.predict(trimmed)
        except FileNotFoundError as exc:
            self._send_json(503, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(500, {"error": f"Model inference failed: {exc}"})
            return

        if result["preprocessing"]["processed_token_count"] < 2:
            self._send_json(400, {"error": "Input contains too few meaningful words after stopword filtering. Please provide a complete headline or article excerpt."})
            return

        self._send_json(200, result)


def main() -> None:
    port = int(os.environ.get("ML_SERVICE_PORT", "8001"))
    get_pipeline()
    server = ThreadingHTTPServer(("127.0.0.1", port), TruthLensHandler)
    print(f"TruthLens Python ML Service listening on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
