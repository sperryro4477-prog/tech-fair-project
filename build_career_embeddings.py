"""
build_career_embeddings.py
──────────────────────────
Transforms raw O*NET interest data into a JSON file
your web app can load for KNN career matching.

PREREQUISITES:
  1. Download "Interests" (Interests.txt) from https://www.onetcenter.org/database.html#individual-files
  2. Download "Occupation Data" (Occupation Data.txt) from the same page
  3. Place both files in the same directory as this script

USAGE:
  python build_career_embeddings.py

OUTPUT:
  onet-careers.json — ready to load in your app
"""

import csv
import json
import os
import sys

# ─── CONFIG ───
INTERESTS_FILE = "Interests.txt"
OCCUPATIONS_FILE = "Occupation Data.txt"
OUTPUT_FILE = "onet-careers.json"
MIN_TOTAL_SCORE = 10  # Filter occupations with very flat/low profiles

RIASEC_MAP = {
    'Realistic': 'R',
    'Investigative': 'I',
    'Artistic': 'A',
    'Social': 'S',
    'Enterprising': 'E',
    'Conventional': 'C'
}


def main():
    # ─── Verify files exist ───
    for f in [INTERESTS_FILE, OCCUPATIONS_FILE]:
        if not os.path.exists(f):
            print(f"ERROR: '{f}' not found in current directory.")
            print(f"Download it from https://www.onetcenter.org/database.html#individual-files")
            sys.exit(1)

    # ─── Step 1: Load occupation titles ───
    print(f"Loading occupation titles from {OCCUPATIONS_FILE}...")
    titles = {}
    with open(OCCUPATIONS_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            code = row['O*NET-SOC Code'].strip()
            title = row['Title'].strip()
            titles[code] = title

    print(f"  Found {len(titles)} occupations")

    # ─── Step 2: Load RIASEC interest scores ───
    print(f"Loading interest scores from {INTERESTS_FILE}...")
    raw_scores = {}

    with open(INTERESTS_FILE, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            # Only use "OI" scale (Occupational Interests), not "IH" (Interest High-Point)
            if row['Scale ID'].strip() != 'OI':
                continue

            code = row['O*NET-SOC Code'].strip()
            element = row['Element Name'].strip()
            value = float(row['Data Value'].strip())

            if element not in RIASEC_MAP:
                continue

            letter = RIASEC_MAP[element]

            if code not in raw_scores:
                raw_scores[code] = {}
            raw_scores[code][letter] = value

    print(f"  Found interest data for {len(raw_scores)} occupations")

    # ─── Step 3: Normalize and build output ───
    print("Building career embeddings...")
    careers = []
    skipped_incomplete = 0
    skipped_no_title = 0
    skipped_low_score = 0

    for code, dimension_scores in raw_scores.items():
        # Must have all 6 RIASEC dimensions
        if len(dimension_scores) != 6:
            skipped_incomplete += 1
            continue

        # Must have a title
        if code not in titles:
            skipped_no_title += 1
            continue

        # Normalize from O*NET 1-7 scale to 0-1
        normalized = {}
        for letter in ['R', 'I', 'A', 'S', 'E', 'C']:
            normalized[letter] = round((dimension_scores[letter] - 1) / 6, 3)

        # Filter very flat profiles
        total = sum(normalized.values())
        if total < MIN_TOTAL_SCORE / 6:
            skipped_low_score += 1
            continue

        careers.append({
            'code': code,
            'title': titles[code],
            'vector': [
                normalized['R'],
                normalized['I'],
                normalized['A'],
                normalized['S'],
                normalized['E'],
                normalized['C']
            ]
        })

    # ─── Step 4: Sort and write ───
    careers.sort(key=lambda c: c['title'])

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(careers, f, indent=2)

    # ─── Summary ───
    print(f"\n{'='*50}")
    print(f"SUCCESS: Wrote {len(careers)} careers to {OUTPUT_FILE}")
    print(f"{'='*50}")
    print(f"  Skipped (incomplete data):  {skipped_incomplete}")
    print(f"  Skipped (no title):         {skipped_no_title}")
    print(f"  Skipped (low score):        {skipped_low_score}")

    # Show sample
    print(f"\nSample entries:")
    for career in careers[:3]:
        print(f"  {career['title']:30s} {career['vector']}")


if __name__ == '__main__':
    main()
