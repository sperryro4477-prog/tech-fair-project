"""
audit_data.py
─────────────
Checks if your collected feedback data meets the quality
thresholds needed to train the TensorFlow.js model.

Run this before moving to Phase 3 training.

USAGE:
  python audit_data.py data/feedback.jsonl

  Or if you exported from localStorage as a JSON array:
  python audit_data.py data/feedback-export.json
"""

import json
import sys
from collections import Counter
from pathlib import Path


def load_sessions(filepath):
    """Load from either JSONL or JSON array format."""
    path = Path(filepath)
    sessions = []

    with open(path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # Try JSON array first
    if content.startswith('['):
        sessions = json.loads(content)
    else:
        # JSONL format: one JSON object per line
        for line in content.split('\n'):
            line = line.strip()
            if line:
                sessions.append(json.loads(line))

    return sessions


def audit(filepath):
    print(f"Loading data from: {filepath}")
    sessions = load_sessions(filepath)
    print(f"Total sessions loaded: {len(sessions)}\n")

    if len(sessions) == 0:
        print("ERROR: No sessions found. Make sure the file is not empty.")
        return

    # ─── Count sessions WITH feedback (selectedCareers) ───
    sessions_with_feedback = [s for s in sessions if s.get('selectedCareers')]
    print(f"Sessions with career feedback: {len(sessions_with_feedback)} / {len(sessions)} "
          f"({len(sessions_with_feedback)/len(sessions)*100:.0f}%)\n")

    if len(sessions_with_feedback) == 0:
        print("ERROR: No sessions have 'selectedCareers' feedback.")
        print("Users need to click on careers they liked and submit feedback.")
        return

    # ─── Career distribution ───
    career_counts = Counter()
    for s in sessions_with_feedback:
        for career in s['selectedCareers']:
            career_counts[career] += 1

    print(f"Unique careers selected: {len(career_counts)}")
    print(f"\nCareer distribution:")
    print(f"{'Career':<35} {'Count':>6} {'%':>7}  Bar")
    print("-" * 65)
    for career, count in career_counts.most_common():
        pct = count / len(sessions_with_feedback) * 100
        bar = '█' * int(pct / 2)
        flag = ' ⚠ >30%' if pct > 30 else ''
        print(f"  {career:<33} {count:>5} ({pct:>5.1f}%) {bar}{flag}")

    # ─── RIASEC type coverage ───
    type_counts = Counter()
    for s in sessions_with_feedback:
        norm = s.get('normalizedScores', {})
        if norm:
            dominant = max(norm, key=norm.get)
            type_counts[dominant] += 1

    print(f"\nDominant RIASEC type distribution:")
    for t in 'RIASEC':
        count = type_counts.get(t, 0)
        bar = '█' * (count // 2)
        flag = ' ⚠ <50' if count < 50 else ''
        print(f"  {t}: {count:>5} sessions {bar}{flag}")

    # ─── Quality checks ───
    print(f"\n{'='*50}")
    print("QUALITY CHECKS")
    print(f"{'='*50}")

    issues = []
    passed = []

    # Check 1: Total count
    if len(sessions_with_feedback) >= 500:
        passed.append(f"✓ {len(sessions_with_feedback)} sessions with feedback (need 500+)")
    else:
        issues.append(f"✗ Only {len(sessions_with_feedback)} sessions with feedback — need 500+")
        remaining = 500 - len(sessions_with_feedback)
        issues.append(f"  → Need ~{remaining} more sessions before training")

    # Check 2: Career diversity
    if len(career_counts) >= 15:
        passed.append(f"✓ {len(career_counts)} unique careers selected (need 15+)")
    else:
        issues.append(f"✗ Only {len(career_counts)} unique careers — need 15+")

    # Check 3: Min samples per career
    min_per_career = 10
    rare_careers = [c for c, n in career_counts.items() if n < min_per_career]
    if len(rare_careers) == 0:
        passed.append(f"✓ All careers have {min_per_career}+ samples")
    else:
        issues.append(f"✗ {len(rare_careers)} careers have <{min_per_career} samples (will be dropped in training)")

    # Check 4: No dominant career
    for career, count in career_counts.items():
        pct = count / len(sessions_with_feedback) * 100
        if pct > 30:
            issues.append(f"✗ '{career}' is {pct:.0f}% of all labels — too dominant (>30%)")

    # Check 5: RIASEC coverage
    for t in 'RIASEC':
        if type_counts.get(t, 0) < 50:
            issues.append(f"✗ RIASEC type '{t}' has only {type_counts.get(t, 0)} sessions (need 50+)")

    if not any('RIASEC' in i for i in issues):
        passed.append(f"✓ All RIASEC types have 50+ sessions")

    # Print results
    for p in passed:
        print(f"  {p}")
    for i in issues:
        print(f"  {i}")

    if not issues:
        print(f"\n🎉 Data looks READY for training! Run preprocess.py next.")
    else:
        print(f"\n⚠ {len(issues)} issue(s) found. Keep collecting data.")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python audit_data.py <path-to-feedback-file>")
        print("  Accepts .jsonl (one JSON per line) or .json (array)")
        sys.exit(1)

    audit(sys.argv[1])
