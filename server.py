"""
server.py
─────────
Flask backend for the Career AI Tech Fair app.

Serves the web app and handles feedback collection.

USAGE:
  pip install -r requirements.txt
  python server.py

Then open: http://localhost:5000

ROUTES:
  GET  /                              → web app (HTML)
  GET  /data/onet-careers.json        → 900-career KNN database
  GET  /data/processed/career_labels.json  → career labels (after training)
  GET  /models/career-model/<file>    → TF.js model files (after training)
  POST /api/feedback                  → save quiz session + career selections
  GET  /api/feedback/export           → download all collected feedback as JSON
  GET  /api/status                    → server status (model readiness, session count)
"""

import json
import os
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

# ─── Paths ───
BASE_DIR       = Path(__file__).parent
HTML_FILE      = BASE_DIR / 'strengths-career-finder-v2.html'
DATA_DIR       = BASE_DIR / 'data'
MODELS_DIR     = BASE_DIR / 'models'
FEEDBACK_FILE  = DATA_DIR / 'feedback.jsonl'
ONET_FILE      = DATA_DIR / 'onet-careers.json'
LABELS_FILE    = DATA_DIR / 'processed' / 'career_labels.json'
TFJS_MODEL_DIR = MODELS_DIR / 'career-model'

app = Flask(__name__)

# Thread lock so concurrent requests don't corrupt the feedback file
feedback_lock = threading.Lock()


# ──────────────────────────────────────────
# Static / App routes
# ──────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main web app."""
    return send_file(str(HTML_FILE))


@app.route('/data/onet-careers.json')
def onet_careers():
    """Serve the 900-career O*NET KNN database."""
    if not ONET_FILE.exists():
        return jsonify({'error': 'onet-careers.json not found. Run build_career_embeddings.py'}), 404
    return send_file(str(ONET_FILE), mimetype='application/json')


@app.route('/data/processed/career_labels.json')
def career_labels():
    """Serve career labels for the TF.js model (available after training)."""
    if not LABELS_FILE.exists():
        return jsonify({'error': 'career_labels.json not found. Run preprocess.py then train.py'}), 404
    return send_file(str(LABELS_FILE), mimetype='application/json')


@app.route('/models/career-model/<path:filename>')
def tfjs_model(filename):
    """Serve TF.js model files (available after training + export)."""
    if not TFJS_MODEL_DIR.exists():
        return jsonify({'error': 'Model not found. Run train.py then export_tfjs.py'}), 404
    return send_from_directory(str(TFJS_MODEL_DIR), filename)


# ──────────────────────────────────────────
# Feedback API
# ──────────────────────────────────────────

@app.route('/api/feedback', methods=['POST'])
def save_feedback():
    """
    Receive a quiz session with career selections and append to feedback.jsonl.

    Expected JSON body:
    {
        "version": "2.0",
        "timestamp": "...",
        "normalizedScores": { "R": 0.5, "I": 0.8, ... },
        "rawScores":        { "R": 3, "I": 5, ... },
        "riasecCode":       "ISE",
        "answers":          [...],
        "selectedCareers":  ["Data Scientist", "Software Developer"],
        "knnResults":       ["Data Scientist", ...],
        "modelUsed":        "knn"
    }
    """
    data = request.get_json(silent=True)

    if not data:
        return jsonify({'error': 'Invalid JSON body'}), 400

    # Basic validation
    required = ['normalizedScores', 'selectedCareers']
    for field in required:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400

    if not isinstance(data['selectedCareers'], list) or len(data['selectedCareers']) == 0:
        return jsonify({'error': 'selectedCareers must be a non-empty array'}), 400

    # Inject server-side timestamp if missing
    if 'timestamp' not in data:
        data['timestamp'] = datetime.utcnow().isoformat() + 'Z'

    # Append to JSONL file (one JSON object per line)
    DATA_DIR.mkdir(exist_ok=True)
    with feedback_lock:
        with open(FEEDBACK_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data) + '\n')

    # Count total sessions for response
    session_count = _count_feedback_sessions()

    return jsonify({
        'ok': True,
        'message': 'Feedback saved.',
        'totalSessions': session_count
    }), 201


@app.route('/api/feedback/export')
def export_feedback():
    """Download all collected feedback sessions as a single JSON array."""
    if not FEEDBACK_FILE.exists():
        return jsonify([]), 200

    sessions = _load_feedback_sessions()
    filename = f'career-feedback-{datetime.utcnow().strftime("%Y%m%d-%H%M%S")}.json'

    response = app.response_class(
        response=json.dumps(sessions, indent=2),
        status=200,
        mimetype='application/json'
    )
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    return response


@app.route('/api/status')
def status():
    """Return server status: model readiness, session count, O*NET data availability."""
    session_count = _count_feedback_sessions()
    onet_ready    = ONET_FILE.exists()
    model_ready   = (TFJS_MODEL_DIR / 'model.json').exists()
    labels_ready  = LABELS_FILE.exists()

    onet_size = 0
    if onet_ready:
        with open(ONET_FILE, 'r', encoding='utf-8') as f:
            onet_size = len(json.load(f))

    return jsonify({
        'onetDatabase': {
            'ready': onet_ready,
            'careers': onet_size
        },
        'neuralNetwork': {
            'ready': model_ready,
            'labelsReady': labels_ready
        },
        'feedback': {
            'sessions': session_count,
            'file': str(FEEDBACK_FILE) if FEEDBACK_FILE.exists() else None
        }
    })


# ──────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────

def _load_feedback_sessions():
    if not FEEDBACK_FILE.exists():
        return []
    sessions = []
    with open(FEEDBACK_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    sessions.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return sessions


def _count_feedback_sessions():
    if not FEEDBACK_FILE.exists():
        return 0
    count = 0
    with open(FEEDBACK_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                count += 1
    return count


# ──────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 55)
    print("  Career AI Tech Fair — Development Server")
    print("=" * 55)
    print(f"  App:          http://localhost:5000")
    print(f"  Status API:   http://localhost:5000/api/status")
    print(f"  O*NET data:   {'READY (%d careers)' % (len(json.load(open(ONET_FILE))) if ONET_FILE.exists() else 0) if ONET_FILE.exists() else 'MISSING — run build_career_embeddings.py'}")
    print(f"  TF.js model:  {'READY' if (TFJS_MODEL_DIR / 'model.json').exists() else 'not yet trained'}")
    print(f"  Feedback:     {_count_feedback_sessions()} sessions collected")
    print("=" * 55)
    app.run(debug=True, port=5000)
