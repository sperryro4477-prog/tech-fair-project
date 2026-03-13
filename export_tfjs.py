"""
export_tfjs.py
──────────────
Converts the trained Keras model to TensorFlow.js format
so it can run in the browser.

PREREQUISITES:
  pip install -r requirements.txt

USAGE:
  python train.py              # train first
  python export_tfjs.py        # then export

OUTPUT:
  models/career-model/model.json
  models/career-model/group1-shard1of1.bin
  data/processed/career_labels.json  (already there, confirmed in place)
"""

import os
import shutil
import tensorflow as tf
from tensorflow import keras

try:
    import tensorflowjs as tfjs
except ImportError:
    print("ERROR: tensorflowjs not installed.")
    print("Run: pip install tensorflowjs")
    exit(1)

# ─── CONFIG ───
KERAS_MODEL_PATH = 'models/career_classifier.keras'
TFJS_OUTPUT_DIR = 'models/career-model'
LABELS_SOURCE = 'data/processed/career_labels.json'
LABELS_DEST = 'data/processed/career_labels.json'  # already in place — no copy needed


def main():
    # ─── Verify model exists ───
    if not os.path.exists(KERAS_MODEL_PATH):
        print(f"ERROR: Model not found at {KERAS_MODEL_PATH}")
        print("Run 'python train.py' first.")
        return

    # ─── Load the Keras model ───
    print(f"Loading model from: {KERAS_MODEL_PATH}")
    model = keras.models.load_model(KERAS_MODEL_PATH)
    model.summary()

    # ─── Export to TF.js ───
    print(f"\nExporting to TensorFlow.js format...")
    os.makedirs(TFJS_OUTPUT_DIR, exist_ok=True)

    tfjs.converters.save_keras_model(model, TFJS_OUTPUT_DIR)

    # ─── Confirm career labels are in place ───
    if os.path.exists(LABELS_SOURCE):
        print(f"Career labels confirmed at: {LABELS_SOURCE}")
    else:
        print(f"WARNING: {LABELS_SOURCE} not found. Run preprocess.py first.")

    # ─── List output files ───
    print(f"\n{'='*50}")
    print(f"SUCCESS: TF.js model exported to {TFJS_OUTPUT_DIR}/")
    print(f"{'='*50}")
    print(f"\nFiles created:")
    total_size = 0
    for fname in sorted(os.listdir(TFJS_OUTPUT_DIR)):
        fpath = os.path.join(TFJS_OUTPUT_DIR, fname)
        size = os.path.getsize(fpath)
        total_size += size
        print(f"  {fname:<40s} {size:>8,} bytes")
    print(f"  {'TOTAL':<40s} {total_size:>8,} bytes")

    # ─── Usage instructions ───
    print(f"""
NEXT STEPS:
  1. Start the server: python server.py
  2. Open http://localhost:5000 and take the quiz
  3. The neural network will load automatically — no HTML changes needed!

Your model is served at:
  http://localhost:5000/models/career-model/model.json

Career labels are served at:
  http://localhost:5000/data/processed/career_labels.json
""")


if __name__ == '__main__':
    main()
