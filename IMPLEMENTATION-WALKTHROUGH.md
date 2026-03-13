# Complete Implementation Walkthrough
## KNN → Data Collection → TensorFlow.js Neural Network

This guide walks through every step of implementing the recommended three-phase ML pipeline into the Strengths & Career Finder web app. Each section includes the exact code you'll write, where it goes, and why it works.

---

# TABLE OF CONTENTS

1. [Phase 1: KNN with O\*NET Data](#phase-1)
   - 1.1 What is O\*NET and why it matters
   - 1.2 Getting the O\*NET interest data
   - 1.3 Building your career embeddings file
   - 1.4 The KNN algorithm — how it works conceptually
   - 1.5 Writing the KNN engine
   - 1.6 Integrating into the app
   - 1.7 Full code: what changes in the HTML file

2. [Phase 2: Data Collection Pipeline](#phase-2)
   - 2.1 What data you need and why
   - 2.2 Enhancing the export payload
   - 2.3 Adding user feedback (the critical missing piece)
   - 2.4 Server-side collection endpoint
   - 2.5 Aggregating JSON files into a training dataset
   - 2.6 Data quality checklist

3. [Phase 3: TensorFlow.js Neural Network](#phase-3)
   - 3.1 When you're ready (the 500-session threshold)
   - 3.2 Preprocessing your collected data
   - 3.3 Model architecture — what and why
   - 3.4 Training script (Python)
   - 3.5 Exporting to TensorFlow.js format
   - 3.6 Loading the model in your app
   - 3.7 Running inference and displaying results
   - 3.8 A/B testing KNN vs. the neural net

---

<a name="phase-1"></a>
# PHASE 1: KNN WITH O\*NET DATA

## 1.1 What is O\*NET and Why It Matters

O\*NET (the Occupational Information Network) is a free database maintained by the U.S. Department of Labor. It contains detailed profiles for over 900 occupations, and — crucially for your app — each occupation already has **RIASEC interest scores** rated on a 1–7 scale.

This is a perfect match for your quiz. Your quiz produces a 6-number RIASEC vector for each user. O\*NET has a 6-number RIASEC vector for each career. The KNN algorithm simply finds the careers whose vectors are closest to the user's vector.

This means you get real, research-backed career matching from day one with **zero training data**.

## 1.2 Getting the O\*NET Interest Data

**Step 1: Download the database**

Go to: https://www.onetcenter.org/database.html#individual-files

Download the file called **"Interest"** (`Interests.xlsx` or `Interests.txt`). It's a tab-delimited text file.

**Step 2: Understand the file structure**

Each row in the file looks like this:

```
O*NET-SOC Code | Element ID  | Element Name | Scale ID | Data Value | ...
11-1011.00     | 1.B.1.a     | Realistic    | OI       | 2.33       | ...
11-1011.00     | 1.B.1.b     | Investigative| OI       | 3.67       | ...
```

The columns you care about:
- `O*NET-SOC Code` — the occupation identifier (e.g., "11-1011.00" = Chief Executives)
- `Element Name` — which RIASEC dimension (Realistic, Investigative, Artistic, Social, Enterprising, Conventional)
- `Scale ID` — use rows where this is `"OI"` (Occupational Interests). Ignore `"IH"` (Interest High-Point).
- `Data Value` — the score, on a 1–7 scale

**Step 3: Get the occupation titles**

Download the **"Occupation Data"** file (`Occupation Data.txt`) from the same page. This maps the SOC codes to human-readable job titles:

```
O*NET-SOC Code | Title              | Description
11-1011.00     | Chief Executives   | Determine and formulate policies and...
```

## 1.3 Building Your Career Embeddings File

You need to transform the raw O\*NET data into a JSON file your app can load. Here's a Python script that does this:

```python
# build_career_embeddings.py
# Run this once to generate the JSON file your app will use.

import csv
import json

# ─── CONFIG ───
INTERESTS_FILE = "Interests.txt"       # Downloaded from O*NET
OCCUPATIONS_FILE = "Occupation Data.txt" # Downloaded from O*NET
OUTPUT_FILE = "onet-careers.json"
MIN_TOTAL_SCORE = 10  # Filter out occupations with very flat profiles

# ─── Step 1: Load occupation titles ───
titles = {}
with open(OCCUPATIONS_FILE, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        code = row['O*NET-SOC Code'].strip()
        title = row['Title'].strip()
        titles[code] = title

# ─── Step 2: Load RIASEC scores ───
# We'll collect all 6 scores for each occupation
raw_scores = {}  # { code: { R: val, I: val, ... } }

riasec_map = {
    'Realistic': 'R',
    'Investigative': 'I',
    'Artistic': 'A',
    'Social': 'S',
    'Enterprising': 'E',
    'Conventional': 'C'
}

with open(INTERESTS_FILE, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        # Only use "OI" scale (Occupational Interests)
        if row['Scale ID'].strip() != 'OI':
            continue

        code = row['O*NET-SOC Code'].strip()
        element = row['Element Name'].strip()
        value = float(row['Data Value'].strip())

        if element not in riasec_map:
            continue

        letter = riasec_map[element]

        if code not in raw_scores:
            raw_scores[code] = {}
        raw_scores[code][letter] = value

# ─── Step 3: Normalize to 0–1 scale and build output ───
# O*NET scores are 1–7. Normalize: (value - 1) / 6
careers = []
for code, scores in raw_scores.items():
    # Must have all 6 dimensions
    if len(scores) != 6:
        continue

    # Must have a title
    if code not in titles:
        continue

    # Normalize each score from 1-7 range to 0-1
    normalized = {}
    for letter in ['R', 'I', 'A', 'S', 'E', 'C']:
        normalized[letter] = round((scores[letter] - 1) / 6, 3)

    # Filter out very flat profiles (not distinctive enough to match)
    total = sum(normalized.values())
    if total < MIN_TOTAL_SCORE / 6:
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

# ─── Step 4: Write output ───
careers.sort(key=lambda c: c['title'])

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(careers, f, indent=2)

print(f"Wrote {len(careers)} careers to {OUTPUT_FILE}")
```

**Run it:**
```bash
pip install csv json  # (these are built-in, no install needed)
python build_career_embeddings.py
```

**What you get:** A file called `onet-careers.json` that looks like this:

```json
[
  {
    "code": "15-1252.00",
    "title": "Software Developers",
    "vector": [0.183, 0.778, 0.217, 0.333, 0.45, 0.517]
  },
  {
    "code": "27-1024.00",
    "title": "Graphic Designers",
    "vector": [0.233, 0.35, 0.883, 0.35, 0.45, 0.283]
  }
]
```

Each `vector` is `[R, I, A, S, E, C]` normalized to 0–1, matching the exact format your quiz produces.

> **If you don't want to run the script right away**, you can start with a hand-crafted subset. I've included a starter set of ~50 careers in the implementation code below, with realistic RIASEC vectors based on O\*NET research.

## 1.4 The KNN Algorithm — How It Works Conceptually

KNN (K-Nearest Neighbors) is one of the simplest ML algorithms. Here's the idea:

```
Your user answers the quiz → produces a vector like [0.5, 0.83, 0.17, 0.33, 0.67, 0.0]

Every career in the O*NET database has its own vector:
  Software Developer → [0.18, 0.78, 0.22, 0.33, 0.45, 0.52]
  Graphic Designer   → [0.23, 0.35, 0.88, 0.35, 0.45, 0.28]
  Nurse              → [0.40, 0.52, 0.13, 0.87, 0.22, 0.30]
  ...900 more

KNN computes the "distance" between the user and EVERY career.
Then it returns the K closest ones.
```

**The distance formula** is Euclidean distance — the straight-line distance between two points in 6-dimensional space:

```
distance = √( (R₁-R₂)² + (I₁-I₂)² + (A₁-A₂)² + (S₁-S₂)² + (E₁-E₂)² + (C₁-C₂)² )
```

A distance of 0 means perfect match. A larger distance means less similar.

**Why K=5?** You return the 5 nearest careers. This avoids the fragility of showing just 1 result (which could be a fluke) while keeping the list focused. You'll display these as ranked suggestions.

**One enhancement — weighted distance:** Not all RIASEC dimensions may matter equally. If a user scores very high on one dimension and near zero on others, that dominant dimension should matter more. We handle this with an optional weighting step explained in the code.

## 1.5 Writing the KNN Engine

Here is the complete, production-ready KNN module. This replaces the commented-out scaffold in your current app:

```javascript
/* ══════════════════════════════════════
   KNN CAREER MATCHING ENGINE
══════════════════════════════════════ */

const CareerMatcher = (() => {

    // ── Career database (loaded from O*NET or hardcoded) ──
    // Each entry: { title: string, vector: [R, I, A, S, E, C] }
    // All values 0–1 normalized
    let careerDatabase = [];

    // ── Type order must match your quiz ──
    const TYPE_ORDER = ['R', 'I', 'A', 'S', 'E', 'C'];

    /**
     * Load career data. Call this once at app startup.
     *
     * Option A — from a JSON file:
     *   await CareerMatcher.loadFromURL('/data/onet-careers.json');
     *
     * Option B — from an inline array:
     *   CareerMatcher.loadFromArray([ { title: "...", vector: [...] }, ... ]);
     */
    async function loadFromURL(url) {
        try {
            const response = await fetch(url);
            const data = await response.json();
            careerDatabase = data.map(entry => ({
                title: entry.title,
                code: entry.code || '',
                vector: entry.vector
            }));
            console.log(`CareerMatcher: loaded ${careerDatabase.length} careers`);
        } catch (err) {
            console.error('CareerMatcher: failed to load career data', err);
        }
    }

    function loadFromArray(data) {
        careerDatabase = data.map(entry => ({
            title: entry.title,
            code: entry.code || '',
            vector: entry.vector
        }));
    }

    /**
     * Euclidean distance between two 6D vectors
     */
    function euclideanDistance(a, b) {
        let sum = 0;
        for (let i = 0; i < a.length; i++) {
            sum += (a[i] - b[i]) ** 2;
        }
        return Math.sqrt(sum);
    }

    /**
     * Weighted Euclidean distance.
     * Weights amplify dimensions where the user scored highest,
     * making dominant interests matter more in matching.
     */
    function weightedDistance(userVec, careerVec) {
        // Compute weights: dimensions with higher user scores get more weight
        const maxVal = Math.max(...userVec, 0.01); // avoid division by zero
        const weights = userVec.map(v => 0.5 + (v / maxVal) * 0.5);
        // This creates weights from 0.5 (lowest dimension) to 1.0 (highest)
        // So no dimension is completely ignored, but strong ones matter more

        let sum = 0;
        for (let i = 0; i < userVec.length; i++) {
            sum += weights[i] * ((userVec[i] - careerVec[i]) ** 2);
        }
        return Math.sqrt(sum);
    }

    /**
     * Core KNN function.
     * Takes normalized user scores, returns top K career matches.
     *
     * @param {Object} normalizedScores - { R: 0.83, I: 0.5, ... }
     * @param {number} k - how many results to return (default 8)
     * @param {boolean} useWeighting - use weighted distance (default true)
     * @returns {Array} - [{ title, distance, similarity, vector }, ...]
     */
    function predict(normalizedScores, k = 8, useWeighting = true) {
        if (careerDatabase.length === 0) {
            console.warn('CareerMatcher: no career data loaded');
            return [];
        }

        // Convert user scores object to array in TYPE_ORDER
        const userVec = TYPE_ORDER.map(t => normalizedScores[t] || 0);

        // Calculate distance from user to every career
        const distanceFn = useWeighting ? weightedDistance : euclideanDistance;

        const results = careerDatabase.map(career => {
            const dist = distanceFn(userVec, career.vector);
            return {
                title: career.title,
                code: career.code,
                distance: dist,
                // Similarity: convert distance to a 0–100% score
                // Max possible distance in 6D unit space is √6 ≈ 2.449
                similarity: Math.max(0, Math.round((1 - dist / 2.449) * 100)),
                vector: career.vector
            };
        });

        // Sort by distance (ascending = closest first)
        results.sort((a, b) => a.distance - b.distance);

        // Return top K
        return results.slice(0, k);
    }

    /**
     * Get the dominant RIASEC type for a career (for color coding)
     */
    function getDominantType(vector) {
        let maxIdx = 0;
        for (let i = 1; i < vector.length; i++) {
            if (vector[i] > vector[maxIdx]) maxIdx = i;
        }
        return TYPE_ORDER[maxIdx];
    }

    // ── Public API ──
    return {
        loadFromURL,
        loadFromArray,
        predict,
        getDominantType,
        get isLoaded() { return careerDatabase.length > 0; }
    };

})();
```

## 1.6 How `predict()` Works Step by Step

Let's trace through a real example to make sure you understand every step.

**User finishes the quiz with these raw scores:**
```
R: 2, I: 5, A: 1, S: 2, E: 4, C: 0
```

**Step 1 — Normalize (already done by your `normalizeScores` function):**
```
R: 0.33, I: 0.83, A: 0.17, S: 0.33, E: 0.67, C: 0.00
```
Each score is divided by 6 (the max possible per type: 3 questions × 2 points).

**Step 2 — Convert to array in `[R, I, A, S, E, C]` order:**
```javascript
userVec = [0.33, 0.83, 0.17, 0.33, 0.67, 0.00]
```

**Step 3 — Compute weighted distance to every career.** Take "Software Developer" with vector `[0.18, 0.78, 0.22, 0.33, 0.45, 0.52]`:

First, compute weights (based on user's scores — stronger dimensions get more weight):
```
maxVal = 0.83 (the I score)
weights = [
  0.5 + (0.33/0.83)*0.5 = 0.699,   // R
  0.5 + (0.83/0.83)*0.5 = 1.000,   // I  ← user's strongest, gets full weight
  0.5 + (0.17/0.83)*0.5 = 0.602,   // A
  0.5 + (0.33/0.83)*0.5 = 0.699,   // S
  0.5 + (0.67/0.83)*0.5 = 0.904,   // E  ← second strongest, nearly full weight
  0.5 + (0.00/0.83)*0.5 = 0.500    // C  ← user doesn't care, low weight
]
```

Then compute weighted squared differences:
```
0.699 × (0.33 - 0.18)² = 0.699 × 0.0225 = 0.0157
1.000 × (0.83 - 0.78)² = 1.000 × 0.0025 = 0.0025  ← very close on I!
0.602 × (0.17 - 0.22)² = 0.602 × 0.0025 = 0.0015
0.699 × (0.33 - 0.33)² = 0.699 × 0.0000 = 0.0000  ← identical on S
0.904 × (0.67 - 0.45)² = 0.904 × 0.0484 = 0.0437  ← biggest gap
0.500 × (0.00 - 0.52)² = 0.500 × 0.2704 = 0.1352  ← gap, but low weight

Sum = 0.1986
Distance = √0.1986 = 0.446
```

**Step 4 — Repeat for all 900+ careers, sort by distance, return top 8.**

The career with the **smallest** distance is the best match.

**Step 5 — Convert distance to similarity percentage** for display:
```
similarity = max(0, round((1 - 0.446 / 2.449) * 100)) = 82%
```

## 1.7 Integrating Into the App — Full Code Changes

Here's exactly what changes in your `strengths-career-finder.html` file. I'll mark each change location.

### Change 1: Add the starter career dataset

Place this right after the `RIASEC` object definition (after line ~346 in the current file). This is a starter dataset of 50 careers with realistic O\*NET-based vectors. Replace this with the full O\*NET export once you run the Python script.

```javascript
/* ══════════════════════════════════════
   CAREER DATABASE (O*NET-sourced RIASEC vectors)
   Vector order: [R, I, A, S, E, C]
   Values: 0–1 normalized from O*NET 1–7 scale
   Replace this with your full onet-careers.json when ready.
══════════════════════════════════════ */

const CAREER_DATABASE = [
    // ── Realistic-dominant ──
    { title: "Electrician",              vector: [0.87, 0.42, 0.12, 0.28, 0.30, 0.43] },
    { title: "Automotive Mechanic",      vector: [0.92, 0.38, 0.08, 0.22, 0.25, 0.35] },
    { title: "Carpenter",                vector: [0.88, 0.28, 0.22, 0.25, 0.32, 0.38] },
    { title: "Chef",                     vector: [0.72, 0.25, 0.55, 0.42, 0.48, 0.30] },
    { title: "Civil Engineer",           vector: [0.73, 0.72, 0.15, 0.30, 0.45, 0.58] },
    { title: "Pilot",                    vector: [0.80, 0.55, 0.08, 0.18, 0.42, 0.60] },
    { title: "Forester",                 vector: [0.82, 0.58, 0.10, 0.35, 0.25, 0.40] },
    { title: "Surveyor",                 vector: [0.78, 0.60, 0.07, 0.18, 0.30, 0.65] },

    // ── Investigative-dominant ──
    { title: "Software Developer",       vector: [0.18, 0.78, 0.22, 0.33, 0.45, 0.52] },
    { title: "Data Scientist",           vector: [0.15, 0.88, 0.18, 0.28, 0.40, 0.62] },
    { title: "Physician",               vector: [0.35, 0.85, 0.10, 0.65, 0.38, 0.45] },
    { title: "Research Scientist",       vector: [0.22, 0.92, 0.15, 0.25, 0.28, 0.42] },
    { title: "Pharmacist",              vector: [0.28, 0.78, 0.07, 0.55, 0.38, 0.68] },
    { title: "Forensic Analyst",        vector: [0.35, 0.82, 0.12, 0.30, 0.28, 0.58] },
    { title: "Professor",               vector: [0.15, 0.82, 0.32, 0.68, 0.42, 0.35] },
    { title: "Economist",               vector: [0.10, 0.80, 0.12, 0.30, 0.52, 0.65] },
    { title: "Biomedical Engineer",      vector: [0.55, 0.85, 0.15, 0.32, 0.35, 0.48] },

    // ── Artistic-dominant ──
    { title: "Graphic Designer",         vector: [0.23, 0.35, 0.88, 0.30, 0.42, 0.28] },
    { title: "Writer / Author",          vector: [0.08, 0.45, 0.90, 0.35, 0.32, 0.20] },
    { title: "Musician",                 vector: [0.15, 0.25, 0.92, 0.32, 0.35, 0.12] },
    { title: "UX Designer",             vector: [0.20, 0.52, 0.82, 0.48, 0.45, 0.38] },
    { title: "Architect",               vector: [0.55, 0.58, 0.80, 0.22, 0.42, 0.45] },
    { title: "Photographer",            vector: [0.30, 0.28, 0.85, 0.25, 0.40, 0.18] },
    { title: "Film Director",           vector: [0.18, 0.30, 0.88, 0.38, 0.62, 0.22] },
    { title: "Interior Designer",       vector: [0.35, 0.28, 0.83, 0.42, 0.52, 0.35] },
    { title: "Art Director",            vector: [0.12, 0.30, 0.85, 0.32, 0.60, 0.30] },

    // ── Social-dominant ──
    { title: "Teacher (K-12)",           vector: [0.18, 0.35, 0.28, 0.88, 0.38, 0.42] },
    { title: "School Counselor",         vector: [0.10, 0.42, 0.22, 0.90, 0.35, 0.38] },
    { title: "Registered Nurse",         vector: [0.40, 0.52, 0.10, 0.85, 0.28, 0.45] },
    { title: "Social Worker",            vector: [0.12, 0.35, 0.18, 0.92, 0.32, 0.35] },
    { title: "HR Manager",              vector: [0.10, 0.32, 0.15, 0.78, 0.65, 0.55] },
    { title: "Therapist",               vector: [0.08, 0.52, 0.22, 0.90, 0.25, 0.28] },
    { title: "Speech Pathologist",      vector: [0.15, 0.58, 0.18, 0.85, 0.22, 0.42] },
    { title: "Community Organizer",     vector: [0.18, 0.22, 0.20, 0.82, 0.58, 0.30] },

    // ── Enterprising-dominant ──
    { title: "Sales Director",           vector: [0.12, 0.22, 0.15, 0.48, 0.88, 0.42] },
    { title: "Lawyer",                   vector: [0.08, 0.58, 0.18, 0.42, 0.82, 0.52] },
    { title: "Project Manager",          vector: [0.22, 0.40, 0.12, 0.45, 0.78, 0.62] },
    { title: "Entrepreneur",             vector: [0.30, 0.42, 0.28, 0.35, 0.90, 0.35] },
    { title: "Political Strategist",     vector: [0.05, 0.42, 0.18, 0.52, 0.85, 0.42] },
    { title: "Marketing Director",       vector: [0.10, 0.35, 0.45, 0.40, 0.85, 0.42] },
    { title: "Real Estate Agent",        vector: [0.18, 0.15, 0.12, 0.52, 0.82, 0.45] },
    { title: "Recruiter",               vector: [0.08, 0.22, 0.10, 0.65, 0.78, 0.48] },

    // ── Conventional-dominant ──
    { title: "Accountant",               vector: [0.12, 0.42, 0.07, 0.22, 0.38, 0.88] },
    { title: "Financial Analyst",        vector: [0.10, 0.62, 0.08, 0.22, 0.52, 0.82] },
    { title: "Data Analyst",             vector: [0.12, 0.68, 0.10, 0.25, 0.35, 0.80] },
    { title: "Librarian",               vector: [0.12, 0.48, 0.28, 0.52, 0.18, 0.72] },
    { title: "Technical Writer",         vector: [0.15, 0.52, 0.42, 0.28, 0.25, 0.75] },
    { title: "Actuary",                 vector: [0.08, 0.72, 0.05, 0.15, 0.38, 0.85] },
    { title: "Compliance Officer",       vector: [0.10, 0.42, 0.05, 0.35, 0.42, 0.82] },
    { title: "Bookkeeper",              vector: [0.15, 0.28, 0.05, 0.22, 0.25, 0.88] },

    // ── Hybrid / Cross-type careers ──
    { title: "Industrial Designer",      vector: [0.62, 0.50, 0.72, 0.22, 0.42, 0.35] },
    { title: "Robotics Engineer",        vector: [0.75, 0.82, 0.18, 0.18, 0.35, 0.48] },
    { title: "Video Game Designer",      vector: [0.28, 0.52, 0.78, 0.25, 0.48, 0.32] },
    { title: "Veterinarian",             vector: [0.62, 0.72, 0.10, 0.65, 0.28, 0.42] },
    { title: "Physical Therapist",       vector: [0.55, 0.55, 0.10, 0.82, 0.28, 0.38] },
    { title: "Environmental Scientist",  vector: [0.58, 0.78, 0.15, 0.42, 0.28, 0.42] }
];
```

### Change 2: Add the CareerMatcher module

Place the full `CareerMatcher` module from section 1.5 right after the `CAREER_DATABASE` array.

Then initialize it right after the module definition:

```javascript
// Initialize with the starter dataset
CareerMatcher.loadFromArray(CAREER_DATABASE);

// Later, when you have the full O*NET file hosted on your server:
// CareerMatcher.loadFromURL('/data/onet-careers.json');
```

### Change 3: Replace `getMLPrediction()`

Replace the existing placeholder function:

```javascript
function getMLPrediction(normalizedScores) {
    if (!CareerMatcher.isLoaded) return null;

    const matches = CareerMatcher.predict(normalizedScores, 8, true);
    if (matches.length === 0) return null;

    return matches;  // Return the full array, not a string
}
```

### Change 4: Update `showResults()` to display KNN matches

Find the "ML Prediction" section in the `showResults()` function (around line 592) and replace it with:

```javascript
<!-- KNN Career Matches -->
${mlPrediction && mlPrediction.length > 0 ? `
    <div class="mb-8 p-5 rounded-lg" style="background: rgba(46,204,113,0.05); border: 1px solid rgba(46,204,113,0.2);">
        <div class="flex items-center gap-2 mb-4">
            <span class="ml-badge">ML-Enhanced</span>
            <h3 class="display-font text-lg" style="color: var(--green);">
                Personalized Career Matches
            </h3>
        </div>
        <p class="text-xs mb-4" style="color: var(--text-secondary);">
            Matched against ${CareerMatcher.isLoaded ? 'O*NET occupational data' : 'career database'}
            using your unique RIASEC profile.
        </p>
        <div class="space-y-3">
            ${mlPrediction.map((match, i) => {
                const dominantType = CareerMatcher.getDominantType(match.vector);
                const typeColor = RIASEC[dominantType].color;
                return `
                    <div class="flex items-center gap-3 p-3 rounded-lg"
                         style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06);">
                        <div class="flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center text-sm font-bold"
                             style="background: ${typeColor}22; color: ${typeColor}; border: 1px solid ${typeColor}44;">
                            ${i + 1}
                        </div>
                        <div class="flex-grow">
                            <div class="font-semibold text-sm" style="color: var(--text-primary);">
                                ${match.title}
                            </div>
                            <div class="text-xs" style="color: var(--text-secondary);">
                                ${RIASEC[dominantType].name} · ${match.similarity}% match
                            </div>
                        </div>
                        <div class="flex-shrink-0">
                            <div class="text-xs font-bold px-2 py-1 rounded"
                                 style="background: ${typeColor}15; color: ${typeColor};">
                                ${match.similarity}%
                            </div>
                        </div>
                    </div>
                `;
            }).join('')}
        </div>
    </div>
` : ''}
```

That's all for Phase 1. At this point, every user who completes the quiz will see their **top 8 career matches** ranked by similarity to real O\*NET occupational data, with match percentages.

---

<a name="phase-2"></a>
# PHASE 2: DATA COLLECTION PIPELINE

## 2.1 What Data You Need and Why

Your current export button saves the user's raw scores, normalized scores, and answer log. This is a good start, but to train a neural network, you need **labeled data** — meaning you need to know what career the user actually ended up in or found most relevant.

The data you need for each training sample:
```
Input:  [R, I, A, S, E, C] normalized scores  (you already have this)
Label:  Which career(s) the user said resonated most  (you need to add this)
```

Without labels, you can't do supervised learning. The KNN doesn't need labels because it uses the O\*NET vectors as ground truth. But the neural net learns from actual user behavior.

## 2.2 Adding User Feedback (The Critical Missing Piece)

After showing the KNN results, add a feedback step where users can mark which careers resonated. This generates your training labels.

Add this HTML to the results page, right after the KNN matches section:

```javascript
// Add to the KNN results section, after the career list
<div class="mt-4 pt-4" style="border-top: 1px solid rgba(255,255,255,0.06);">
    <p class="text-xs mb-3" style="color: var(--text-secondary);">
        Help us improve — which of these careers interest you most?
        <span style="color: var(--gold);">(Pick up to 3)</span>
    </p>
    <div id="feedback-buttons" class="flex flex-wrap gap-2">
        ${mlPrediction.map((match, i) => `
            <button class="feedback-btn text-xs px-3 py-1.5 rounded-full cursor-pointer transition-all"
                    data-career="${match.title}"
                    data-index="${i}"
                    style="background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
                           color: var(--text-secondary);">
                ${match.title}
            </button>
        `).join('')}
    </div>
    <button id="submit-feedback-btn" class="mt-3 text-xs px-4 py-1.5 rounded-full cursor-pointer"
            style="background: var(--green); color: white; border: none; display: none;">
        Save Feedback
    </button>
</div>
```

Then add this JavaScript to wire up the feedback buttons:

```javascript
// Add after the results HTML is inserted into the DOM

function initFeedbackButtons() {
    const feedbackBtns = document.querySelectorAll('.feedback-btn');
    const submitBtn = document.getElementById('submit-feedback-btn');
    const selectedCareers = new Set();

    feedbackBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const career = btn.dataset.career;

            if (selectedCareers.has(career)) {
                // Deselect
                selectedCareers.delete(career);
                btn.style.background = 'rgba(255,255,255,0.05)';
                btn.style.borderColor = 'rgba(255,255,255,0.1)';
                btn.style.color = 'var(--text-secondary)';
            } else if (selectedCareers.size < 3) {
                // Select
                selectedCareers.add(career);
                btn.style.background = 'rgba(46,204,113,0.15)';
                btn.style.borderColor = 'rgba(46,204,113,0.4)';
                btn.style.color = 'var(--green)';
            }

            // Show/hide submit button
            submitBtn.style.display = selectedCareers.size > 0 ? 'inline-block' : 'none';
        });
    });

    submitBtn.addEventListener('click', () => {
        // Save feedback to the answer log
        const feedback = {
            selectedCareers: Array.from(selectedCareers),
            normalizedScores: normalizeScores(scores),
            rawScores: { ...scores },
            answers: answerLog,
            timestamp: new Date().toISOString()
        };

        // Store locally
        saveFeedback(feedback);

        // Visual confirmation
        submitBtn.textContent = '✓ Saved — Thank you!';
        submitBtn.style.background = 'rgba(46,204,113,0.3)';
        submitBtn.disabled = true;
    });
}
```

## 2.3 Storing Collected Data

For a client-side-only app, you have two practical storage strategies:

### Option A: localStorage (for prototyping)

```javascript
function saveFeedback(feedback) {
    const key = 'career-quiz-feedback';
    const existing = JSON.parse(localStorage.getItem(key) || '[]');
    existing.push(feedback);
    localStorage.setItem(key, JSON.stringify(existing));
    console.log(`Saved feedback. Total sessions: ${existing.length}`);
}

function exportAllFeedback() {
    const key = 'career-quiz-feedback';
    const data = JSON.parse(localStorage.getItem(key) || '[]');
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `career-feedback-all-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
}
```

### Option B: Server endpoint (for production)

If you have a backend (Node.js, Python Flask, etc.), POST the feedback:

```javascript
async function saveFeedback(feedback) {
    try {
        await fetch('/api/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(feedback)
        });
    } catch (err) {
        // Fallback to localStorage if server is unreachable
        const existing = JSON.parse(localStorage.getItem('career-quiz-feedback') || '[]');
        existing.push(feedback);
        localStorage.setItem('career-quiz-feedback', JSON.stringify(existing));
    }
}
```

Minimal Express.js server endpoint:

```javascript
// server.js
const express = require('express');
const fs = require('fs');
const app = express();

app.use(express.json());
app.use(express.static('public'));  // Serve your HTML from /public

app.post('/api/feedback', (req, res) => {
    const entry = {
        ...req.body,
        receivedAt: new Date().toISOString()
    };

    // Append to a JSONL (JSON Lines) file — one JSON object per line
    fs.appendFileSync(
        'data/feedback.jsonl',
        JSON.stringify(entry) + '\n'
    );

    res.json({ status: 'ok' });
});

app.listen(3000, () => console.log('Running on http://localhost:3000'));
```

## 2.4 What a Single Training Sample Looks Like

Each feedback submission produces one training sample:

```json
{
    "normalizedScores": { "R": 0.33, "I": 0.83, "A": 0.17, "S": 0.33, "E": 0.67, "C": 0.0 },
    "selectedCareers": ["Software Developer", "Data Scientist"],
    "rawScores": { "R": 2, "I": 5, "A": 1, "S": 2, "E": 4, "C": 0 },
    "answers": [
        { "questionIndex": 7, "type": "I", "score": 2, "timestamp": 1708905600000 },
        { "questionIndex": 1, "type": "I", "score": 2, "timestamp": 1708905602000 }
    ],
    "timestamp": "2026-02-23T15:00:00.000Z"
}
```

**The input features** (what the model will learn from): the `normalizedScores` — a 6-element vector.

**The label** (what the model will predict): the `selectedCareers` array.

## 2.5 Data Quality Checklist

Before moving to Phase 3, verify your dataset meets these criteria:

| Check | Threshold | Why |
|-------|-----------|-----|
| Total sessions with feedback | ≥ 500 | Minimum for reliable training |
| Unique career labels selected | ≥ 15 | Need diversity in outputs |
| Sessions per career label | ≥ 10 each | Avoid class imbalance |
| All 6 RIASEC types represented | Each type is dominant in ≥ 50 sessions | Model must see all patterns |
| No single career > 30% of labels | Check distribution | Prevent majority-class bias |

Run this Python script to audit your data:

```python
# audit_data.py
import json
from collections import Counter

# Load all feedback
sessions = []
with open('data/feedback.jsonl', 'r') as f:
    for line in f:
        if line.strip():
            sessions.append(json.loads(line))

print(f"Total sessions: {len(sessions)}")

# Count career selections
career_counts = Counter()
for s in sessions:
    for career in s.get('selectedCareers', []):
        career_counts[career] += 1

print(f"\nUnique careers selected: {len(career_counts)}")
print("\nCareer distribution:")
for career, count in career_counts.most_common():
    pct = count / len(sessions) * 100
    bar = '█' * int(pct)
    print(f"  {career:30s} {count:4d} ({pct:5.1f}%) {bar}")

# Check RIASEC type coverage
type_counts = Counter()
for s in sessions:
    scores = s['normalizedScores']
    dominant = max(scores, key=scores.get)
    type_counts[dominant] += 1

print("\nDominant RIASEC type distribution:")
for t in 'RIASEC':
    count = type_counts.get(t, 0)
    print(f"  {t}: {count} sessions")

# Warnings
issues = []
if len(sessions) < 500:
    issues.append(f"Only {len(sessions)} sessions — need 500+")
if len(career_counts) < 15:
    issues.append(f"Only {len(career_counts)} unique careers — need 15+")
for career, count in career_counts.items():
    if count / len(sessions) > 0.3:
        issues.append(f"'{career}' is {count/len(sessions)*100:.0f}% of labels — too dominant")

if issues:
    print("\n⚠ ISSUES:")
    for issue in issues:
        print(f"  - {issue}")
else:
    print("\n✓ Data looks ready for training!")
```

---

<a name="phase-3"></a>
# PHASE 3: TENSORFLOW.JS NEURAL NETWORK

## 3.1 When You're Ready

You've passed the data quality audit above. You have 500+ labeled sessions, 15+ career types, and reasonable distribution. Now you'll train a model that learns patterns the KNN can't — like the fact that users with high I + high E tend to prefer "Product Manager" over either "Scientist" or "Sales Director."

## 3.2 Preprocessing Your Collected Data

This Python script transforms your raw feedback JSONL into tensors ready for training:

```python
# preprocess.py
import json
import numpy as np
from collections import Counter

# ─── CONFIG ───
INPUT_FILE = 'data/feedback.jsonl'
OUTPUT_DIR = 'data/processed/'
MIN_CAREER_COUNT = 10  # Careers with fewer samples are dropped
TYPE_ORDER = ['R', 'I', 'A', 'S', 'E', 'C']

# ─── Step 1: Load raw data ───
sessions = []
with open(INPUT_FILE, 'r') as f:
    for line in f:
        if line.strip():
            sessions.append(json.loads(line))

print(f"Loaded {len(sessions)} sessions")

# ─── Step 2: Count careers and filter rare ones ───
career_counts = Counter()
for s in sessions:
    for career in s.get('selectedCareers', []):
        career_counts[career] += 1

# Keep only careers with enough samples
valid_careers = sorted([
    career for career, count in career_counts.items()
    if count >= MIN_CAREER_COUNT
])

print(f"Keeping {len(valid_careers)} careers (dropped {len(career_counts) - len(valid_careers)} rare ones)")

# Create career → index mapping
career_to_idx = {career: i for i, career in enumerate(valid_careers)}
num_classes = len(valid_careers)

# ─── Step 3: Build training arrays ───
# Each session may have 1-3 selected careers.
# We create one training sample per selected career.
# Input: 6D normalized RIASEC vector
# Label: one-hot encoded career index

X_list = []  # inputs
y_list = []  # labels

for session in sessions:
    scores = session['normalizedScores']
    input_vec = [scores.get(t, 0) for t in TYPE_ORDER]

    for career in session.get('selectedCareers', []):
        if career not in career_to_idx:
            continue  # Skip rare careers

        label_idx = career_to_idx[career]

        # One-hot encode
        one_hot = [0] * num_classes
        one_hot[label_idx] = 1

        X_list.append(input_vec)
        y_list.append(one_hot)

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.float32)

print(f"Training samples: {len(X)}")
print(f"Input shape: {X.shape}")   # (N, 6)
print(f"Label shape: {y.shape}")   # (N, num_classes)

# ─── Step 4: Shuffle and split ───
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

split = int(len(X) * 0.85)
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# ─── Step 5: Save ───
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.save(f'{OUTPUT_DIR}/X_train.npy', X_train)
np.save(f'{OUTPUT_DIR}/y_train.npy', y_train)
np.save(f'{OUTPUT_DIR}/X_val.npy', X_val)
np.save(f'{OUTPUT_DIR}/y_val.npy', y_val)

# Save career labels (needed for inference)
with open(f'{OUTPUT_DIR}/career_labels.json', 'w') as f:
    json.dump(valid_careers, f, indent=2)

print(f"\nSaved to {OUTPUT_DIR}")
print(f"  Training:   {len(X_train)} samples")
print(f"  Validation: {len(X_val)} samples")
print(f"  Classes:    {num_classes}")
```

## 3.3 Model Architecture — What and Why

```
Input Layer:     6 neurons (one per RIASEC dimension)
    ↓
Dense Layer 1:   64 neurons, ReLU activation, BatchNorm, 20% Dropout
    ↓
Dense Layer 2:   32 neurons, ReLU activation, 20% Dropout
    ↓
Output Layer:    N neurons (one per career class), Softmax activation
```

**Why this specific design:**

- **Input = 6:** Your quiz produces exactly 6 features. No more, no less.
- **Hidden layers (64 → 32):** This is deliberately small. With only 6 input features and ~500-2000 samples, a larger model would overfit immediately. Two layers give the model enough capacity to learn non-linear interactions (like "high I AND high E together predicts Product Manager") without memorizing the training set.
- **BatchNormalization:** Stabilizes training by normalizing activations. Especially helpful with small datasets.
- **Dropout (20%):** Randomly turns off 20% of neurons during training. Forces the model to not rely on any single neuron, which prevents overfitting. 20% is mild — appropriate for a small model.
- **Softmax output:** Produces a probability distribution over all career classes. The career with the highest probability is the prediction.
- **Loss = categorical crossentropy:** The standard loss function for multi-class classification. It measures how far the predicted probability distribution is from the true label.

## 3.4 Training Script (Python with TensorFlow/Keras)

```python
# train.py
import numpy as np
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ─── Load preprocessed data ───
X_train = np.load('data/processed/X_train.npy')
y_train = np.load('data/processed/y_train.npy')
X_val = np.load('data/processed/X_val.npy')
y_val = np.load('data/processed/y_val.npy')

with open('data/processed/career_labels.json', 'r') as f:
    career_labels = json.load(f)

num_classes = len(career_labels)
print(f"Training on {len(X_train)} samples, {num_classes} classes")

# ─── Build model ───
model = keras.Sequential([
    layers.Input(shape=(6,)),
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─── Train ───
# Use early stopping: stop if validation loss doesn't improve for 10 epochs
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True  # Roll back to the best epoch
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,            # Max epochs — early stopping will cut this short
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# ─── Evaluate ───
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print(f"\nFinal validation accuracy: {val_acc:.1%}")
print(f"Final validation loss: {val_loss:.4f}")

# ─── Save Keras model ───
model.save('models/career_classifier.keras')
print("Saved Keras model to models/career_classifier.keras")

# ─── Check: what accuracy would random guessing give? ───
random_baseline = 1 / num_classes
print(f"Random baseline: {random_baseline:.1%}")
print(f"Model is {val_acc / random_baseline:.1f}x better than random")
```

**Expected results with ~500 sessions and ~20 career classes:**
- Random baseline: ~5%
- Model accuracy: ~25-40% (this is good! With 20 classes from only 6 features, this means the model has learned real patterns)
- Top-3 accuracy (correct career in top 3 predictions): ~55-70%

## 3.5 Exporting to TensorFlow.js Format

```python
# export_tfjs.py
import tensorflowjs as tfjs
from tensorflow import keras

# Load the trained Keras model
model = keras.models.load_model('models/career_classifier.keras')

# Export to TensorFlow.js layers format
tfjs.converters.save_keras_model(
    model,
    'public/models/career-model'  # Output directory
)

print("Exported to public/models/career-model/")
print("Files created:")
print("  model.json     — model topology + weight manifest")
print("  group1-shard1of1.bin  — binary weights")
```

**Install the converter first:**
```bash
pip install tensorflowjs
```

This creates two files in `public/models/career-model/`:
- `model.json` — the model architecture and a pointer to the weights
- `group1-shard1of1.bin` — the actual trained weight values (binary, ~10KB)

## 3.6 Loading the Model in Your App

Replace the `getMLPrediction()` function in your HTML file:

```javascript
/* ══════════════════════════════════════
   TENSORFLOW.JS MODEL
══════════════════════════════════════ */

let tfModel = null;
let careerLabels = [];
let modelReady = false;

async function loadTFModel() {
    try {
        // Load the model exported from Python
        tfModel = await tf.loadLayersModel('/models/career-model/model.json');

        // Load the career labels (same order as training)
        const resp = await fetch('/data/processed/career_labels.json');
        careerLabels = await resp.json();

        modelReady = true;
        console.log(`TF model loaded: ${careerLabels.length} career classes`);
    } catch (err) {
        console.warn('TF model not available, falling back to KNN:', err.message);
        modelReady = false;
    }
}

function getTFPrediction(normalizedScores) {
    if (!modelReady) return null;

    // Build input tensor: shape [1, 6]
    const inputArray = TYPE_ORDER.map(t => normalizedScores[t] || 0);
    const inputTensor = tf.tensor2d([inputArray]);

    // Run inference
    const outputTensor = tfModel.predict(inputTensor);
    const probabilities = outputTensor.dataSync(); // Float32Array of length num_classes

    // Clean up tensors to prevent memory leak
    inputTensor.dispose();
    outputTensor.dispose();

    // Build results: pair each career with its probability
    const results = careerLabels.map((career, i) => ({
        title: career,
        probability: probabilities[i],
        confidence: Math.round(probabilities[i] * 100)
    }));

    // Sort by probability descending
    results.sort((a, b) => b.probability - a.probability);

    // Return top 8
    return results.slice(0, 8);
}
```

## 3.7 Updating `getMLPrediction()` for the Hybrid Approach

Now your app has two prediction engines: KNN and the neural net. Here's how to combine them:

```javascript
function getMLPrediction(normalizedScores) {
    const results = {
        knn: null,
        neural: null,
        combined: null
    };

    // ── KNN predictions (always available) ──
    if (CareerMatcher.isLoaded) {
        results.knn = CareerMatcher.predict(normalizedScores, 8, true);
    }

    // ── Neural net predictions (available after Phase 3) ──
    if (modelReady) {
        results.neural = getTFPrediction(normalizedScores);
    }

    // ── Combined ranking ──
    // If both are available, create a blended ranking.
    // The neural net gets 60% weight (it learned from real users),
    // KNN gets 40% weight (it's based on established research).
    if (results.knn && results.neural) {
        const scoreMap = {};

        // Add KNN scores (normalize similarity to 0-1)
        results.knn.forEach((match, rank) => {
            const title = match.title;
            if (!scoreMap[title]) scoreMap[title] = { title, knnScore: 0, nnScore: 0 };
            scoreMap[title].knnScore = match.similarity / 100;
            scoreMap[title].knnRank = rank;
            scoreMap[title].vector = match.vector;
        });

        // Add neural net scores
        results.neural.forEach((match, rank) => {
            const title = match.title;
            if (!scoreMap[title]) scoreMap[title] = { title, knnScore: 0, nnScore: 0 };
            scoreMap[title].nnScore = match.probability;
            scoreMap[title].nnRank = rank;
        });

        // Blend: 60% neural net, 40% KNN
        const combined = Object.values(scoreMap).map(entry => ({
            ...entry,
            blendedScore: (entry.nnScore * 0.6) + (entry.knnScore * 0.4),
            source: entry.knnScore > 0 && entry.nnScore > 0 ? 'both'
                  : entry.nnScore > 0 ? 'neural' : 'knn'
        }));

        combined.sort((a, b) => b.blendedScore - a.blendedScore);
        results.combined = combined.slice(0, 8);
    }

    // Return the best available result set
    return results.combined || results.knn || results.neural || null;
}
```

## 3.8 Updating the Results Display for the Neural Net

When the neural net is active, update the badge and description:

```javascript
// In the results HTML template, update the ML section header:
<div class="flex items-center gap-2 mb-4">
    <span class="ml-badge">${modelReady ? 'AI Model' : 'KNN Match'}</span>
    <h3 class="display-font text-lg" style="color: var(--green);">
        ${modelReady
            ? `Personalized Predictions (trained on ${TRAINING_SIZE}+ users)`
            : 'Career Matches from O*NET Data'}
    </h3>
</div>
```

## 3.9 A/B Testing KNN vs. Neural Net

Once the neural net is deployed, you want to know if it's actually better. Add this simple A/B framework:

```javascript
// At app init, randomly assign this session to a group
const abGroup = Math.random() < 0.5 ? 'knn' : 'neural';

// In getMLPrediction, force the assigned method:
function getMLPrediction(normalizedScores) {
    if (abGroup === 'knn' || !modelReady) {
        // KNN only
        return CareerMatcher.predict(normalizedScores, 8, true);
    } else {
        // Neural net only
        return getTFPrediction(normalizedScores);
    }
}

// In the feedback submission, record which method was used:
function saveFeedback(feedback) {
    feedback.abGroup = abGroup;
    feedback.modelUsed = modelReady && abGroup === 'neural' ? 'neural' : 'knn';
    // ... rest of save logic
}
```

Then analyze which group gets more feedback clicks (higher engagement = better recommendations):

```python
# analyze_ab.py
import json
from collections import defaultdict

groups = defaultdict(lambda: {'total': 0, 'with_feedback': 0, 'careers_selected': 0})

with open('data/feedback.jsonl', 'r') as f:
    for line in f:
        entry = json.loads(line)
        group = entry.get('modelUsed', 'knn')
        groups[group]['total'] += 1
        if entry.get('selectedCareers'):
            groups[group]['with_feedback'] += 1
            groups[group]['careers_selected'] += len(entry['selectedCareers'])

for group, stats in groups.items():
    rate = stats['with_feedback'] / max(stats['total'], 1) * 100
    avg = stats['careers_selected'] / max(stats['with_feedback'], 1)
    print(f"{group}: {stats['total']} sessions, "
          f"{rate:.1f}% gave feedback, "
          f"{avg:.1f} avg careers selected")
```

---

# COMPLETE FILE STRUCTURE

```
project/
├── public/
│   ├── index.html                      # Your quiz app (with all changes above)
│   ├── data/
│   │   └── onet-careers.json           # Generated by build_career_embeddings.py
│   └── models/
│       └── career-model/
│           ├── model.json              # Generated by export_tfjs.py (Phase 3)
│           └── group1-shard1of1.bin    # Generated by export_tfjs.py (Phase 3)
├── data/
│   ├── raw/
│   │   ├── Interests.txt              # Downloaded from O*NET
│   │   └── Occupation Data.txt        # Downloaded from O*NET
│   ├── feedback.jsonl                  # Collected user feedback (Phase 2)
│   └── processed/
│       ├── X_train.npy                 # Generated by preprocess.py (Phase 3)
│       ├── y_train.npy
│       ├── X_val.npy
│       ├── y_val.npy
│       └── career_labels.json
├── models/
│   └── career_classifier.keras         # Generated by train.py (Phase 3)
├── scripts/
│   ├── build_career_embeddings.py      # Phase 1: O*NET → JSON
│   ├── audit_data.py                   # Phase 2: Check data quality
│   ├── preprocess.py                   # Phase 3: JSONL → numpy arrays
│   ├── train.py                        # Phase 3: Train the model
│   ├── export_tfjs.py                  # Phase 3: Keras → TF.js
│   └── analyze_ab.py                   # Phase 3: A/B test analysis
├── server.js                           # Optional: Express server for feedback
└── package.json
```

---

# SUMMARY TIMELINE

| Phase | What You Build | Dependencies | Time Estimate |
|-------|---------------|--------------|---------------|
| **1** | KNN engine + O\*NET career data | None — ship immediately | 1-2 days |
| **2** | Feedback UI + data collection | Phase 1 deployed, users taking quizzes | 1 day to build, then wait for data |
| **3** | Neural net training + deployment | 500+ feedback sessions collected | 2-3 days |

Phase 1 gives you intelligent career matching from day one. Phase 2 runs in the background while users take the quiz. Phase 3 upgrades the intelligence once you have enough data. Each phase builds on the previous one, and at no point do you need to take the app down or start over.
