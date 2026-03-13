"""
preprocess.py
─────────────
Transforms collected feedback JSONL/JSON into numpy arrays
ready for TensorFlow training.

USAGE:
  python preprocess.py data/feedback.jsonl

OUTPUT:
  data/processed/X_train.npy     — training inputs  (N, 6)
  data/processed/y_train.npy     — training labels   (N, num_classes)
  data/processed/X_val.npy       — validation inputs
  data/processed/y_val.npy       — validation labels
  data/processed/career_labels.json — ordered list of career names
"""

import json
import sys
import os
import numpy as np
from collections import Counter
from pathlib import Path

# ─── CONFIG ───
OUTPUT_DIR = 'data/processed'
MIN_CAREER_COUNT = 10   # Careers with fewer samples are dropped
VALIDATION_SPLIT = 0.15 # 15% of data held out for validation
TYPE_ORDER = ['R', 'I', 'A', 'S', 'E', 'C']
RANDOM_SEED = 42


def load_sessions(filepath):
    """Load from either JSONL or JSON array format."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    if content.startswith('['):
        return json.loads(content)
    else:
        return [json.loads(line) for line in content.split('\n') if line.strip()]


def main(filepath):
    np.random.seed(RANDOM_SEED)

    # ─── Step 1: Load ───
    print(f"Loading from: {filepath}")
    sessions = load_sessions(filepath)
    sessions_with_fb = [s for s in sessions if s.get('selectedCareers')]
    print(f"  Total sessions: {len(sessions)}")
    print(f"  With feedback:  {len(sessions_with_fb)}")

    if len(sessions_with_fb) < 100:
        print("WARNING: Very few feedback sessions. Model quality will be poor.")

    # ─── Step 2: Count careers ───
    career_counts = Counter()
    for s in sessions_with_fb:
        for career in s['selectedCareers']:
            career_counts[career] += 1

    # Filter rare careers
    valid_careers = sorted([
        career for career, count in career_counts.items()
        if count >= MIN_CAREER_COUNT
    ])

    dropped = len(career_counts) - len(valid_careers)
    print(f"\n  Valid careers (≥{MIN_CAREER_COUNT} samples): {len(valid_careers)}")
    if dropped > 0:
        print(f"  Dropped (too rare): {dropped}")
        dropped_names = [c for c in career_counts if c not in valid_careers]
        for name in dropped_names:
            print(f"    - {name} ({career_counts[name]} samples)")

    if len(valid_careers) < 2:
        print("ERROR: Need at least 2 valid career classes. Collect more data.")
        sys.exit(1)

    career_to_idx = {career: i for i, career in enumerate(valid_careers)}
    num_classes = len(valid_careers)

    # ─── Step 3: Build arrays ───
    # One training sample per (session, selected_career) pair
    X_list = []
    y_list = []

    for session in sessions_with_fb:
        norm = session.get('normalizedScores', {})
        if not norm:
            continue

        input_vec = [norm.get(t, 0) for t in TYPE_ORDER]

        for career in session['selectedCareers']:
            if career not in career_to_idx:
                continue

            # One-hot encode the label
            one_hot = [0.0] * num_classes
            one_hot[career_to_idx[career]] = 1.0

            X_list.append(input_vec)
            y_list.append(one_hot)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    print(f"\n  Total training samples: {len(X)}")
    print(f"  Input shape:  {X.shape}")    # (N, 6)
    print(f"  Label shape:  {y.shape}")    # (N, num_classes)

    # ─── Step 4: Shuffle and split ───
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    split_idx = int(len(X) * (1 - VALIDATION_SPLIT))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # ─── Step 5: Save ───
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(OUTPUT_DIR, 'X_val.npy'), X_val)
    np.save(os.path.join(OUTPUT_DIR, 'y_val.npy'), y_val)

    with open(os.path.join(OUTPUT_DIR, 'career_labels.json'), 'w') as f:
        json.dump(valid_careers, f, indent=2)

    # ─── Summary ───
    print(f"\n{'='*50}")
    print(f"SAVED to {OUTPUT_DIR}/")
    print(f"{'='*50}")
    print(f"  Training set:   {len(X_train)} samples")
    print(f"  Validation set: {len(X_val)} samples")
    print(f"  Career classes: {num_classes}")
    print(f"  Random baseline accuracy: {1/num_classes:.1%}")
    print(f"\nClass distribution (training set):")
    train_counts = y_train.sum(axis=0)
    for i, career in enumerate(valid_careers):
        count = int(train_counts[i])
        pct = count / len(y_train) * 100
        bar = '█' * int(pct)
        print(f"  {career:<30s} {count:>5} ({pct:>5.1f}%) {bar}")

    print(f"\nNext step: python train.py")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <path-to-feedback-file>")
        sys.exit(1)
    main(sys.argv[1])
