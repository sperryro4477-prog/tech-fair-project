"""
train.py
────────
Trains a TensorFlow/Keras neural network on preprocessed
RIASEC quiz data. Outputs a saved Keras model.

PREREQUISITES:
  pip install tensorflow numpy

USAGE:
  python preprocess.py data/feedback.jsonl   # run first
  python train.py                             # then this

OUTPUT:
  models/career_classifier.keras
"""

import json
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ─── CONFIG ───
DATA_DIR = 'data/processed'
MODEL_DIR = 'models'
EPOCHS = 100         # Max epochs (early stopping will cut short)
BATCH_SIZE = 16
LEARNING_RATE = 0.001
PATIENCE = 10        # Stop if no improvement for this many epochs


def main():
    # ─── Load data ───
    print("Loading preprocessed data...")
    X_train = np.load(os.path.join(DATA_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_train.npy'))
    X_val = np.load(os.path.join(DATA_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(DATA_DIR, 'y_val.npy'))

    with open(os.path.join(DATA_DIR, 'career_labels.json'), 'r') as f:
        career_labels = json.load(f)

    num_classes = len(career_labels)
    print(f"  Training samples:   {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Career classes:     {num_classes}")
    print(f"  Random baseline:    {1/num_classes:.1%}")

    # ─── Build model ───
    print("\nBuilding model...")
    model = keras.Sequential([
        layers.Input(shape=(6,)),

        # Layer 1: 64 units with batch normalization
        layers.Dense(64, activation='relu', name='hidden_1'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        # Layer 2: 32 units
        layers.Dense(32, activation='relu', name='hidden_2'),
        layers.Dropout(0.2),

        # Output: probability distribution over career classes
        layers.Dense(num_classes, activation='softmax', name='output')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # ─── Train ───
    print(f"\nTraining (max {EPOCHS} epochs, early stop patience={PATIENCE})...")

    callbacks = [
        # Stop early if validation loss plateaus
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate if stuck
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    # ─── Evaluate ───
    print("\n" + "=" * 50)
    print("EVALUATION")
    print("=" * 50)

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"  Validation accuracy:  {val_acc:.1%}")
    print(f"  Validation loss:      {val_loss:.4f}")
    print(f"  Random baseline:      {1/num_classes:.1%}")
    print(f"  Model vs. random:     {val_acc / (1/num_classes):.1f}x better")

    # Top-3 accuracy
    val_predictions = model.predict(X_val, verbose=0)
    top3_correct = 0
    for pred, true_label in zip(val_predictions, y_val):
        top3_indices = pred.argsort()[-3:][::-1]
        true_index = true_label.argmax()
        if true_index in top3_indices:
            top3_correct += 1
    top3_acc = top3_correct / len(y_val)
    print(f"  Top-3 accuracy:       {top3_acc:.1%}")

    # ─── Save ───
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, 'career_classifier.keras')
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")

    # ─── Per-class accuracy ───
    print("\nPer-class performance:")
    print(f"  {'Career':<30s} {'Samples':>8} {'Accuracy':>10}")
    print("  " + "-" * 50)

    for i, career in enumerate(career_labels):
        # Find validation samples for this class
        class_mask = y_val[:, i] == 1
        class_count = class_mask.sum()
        if class_count > 0:
            class_preds = val_predictions[class_mask]
            class_correct = (class_preds.argmax(axis=1) == i).sum()
            class_acc = class_correct / class_count
            print(f"  {career:<30s} {class_count:>8} {class_acc:>9.0%}")
        else:
            print(f"  {career:<30s} {0:>8}      n/a")

    print(f"\nNext step: python export_tfjs.py")


if __name__ == '__main__':
    main()
