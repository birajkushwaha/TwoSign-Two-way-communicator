"""
train_alphabet.py -- Static Pose LSTM Classifier for Alphabet Sign Language (A-Z + 0)
======================================================================================
Key design difference from word gesture recognizer:
  - Each sample is 20 frames of the SAME held pose (not a motion sequence)
  - Goal is stable pose classification, not temporal gesture detection
  - Architecture is intentionally lightweight: single LSTM as a temporal smoother
  - Stratified split used (unlike word recognizer) because pose samples are
    independent -- consecutive recordings of the same letter are NOT correlated
    in the same way as motion gestures
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================================================================
# CONFIG
# ===============================================================================

DATA_PATH       = "landmark_data/trainingData"
SEQUENCE_LENGTH = 20     # 20 frames per static pose sample
FEATURES        = 63     # 21 landmarks × (x, y, z)
EPOCHS          = 80
BATCH_SIZE      = 32     # larger batch is fine for static poses (less variance)
TEST_SIZE       = 0.20   # 80/20 stratified split
RANDOM_STATE    = 42

# ===============================================================================
# 1. DATA LOADING
# ===============================================================================
# For static poses, stratified random split is CORRECT (unlike word gestures).
# Consecutive recordings of the same letter do not share session-level temporal
# context in a way that creates meaningful leakage for a pose classifier.

def load_data(data_path, sequence_length):
    """
    Load all .npy files from label subdirectories.
    Returns raw X (N, T, F), integer y (N,), and sorted label list.
    """
    labels = sorted([
        d for d in os.listdir(data_path)
        if os.path.isdir(os.path.join(data_path, d))
    ])

    X_all, y_all = [], []

    for label_idx, label in enumerate(labels):
        folder = os.path.join(data_path, label)
        files  = [f for f in os.listdir(folder) if f.endswith('.npy')]

        if len(files) == 0:
            print(f"  WARNING: No .npy files for label '{label}' — skipping.")
            continue

        loaded = 0
        for fname in files:
            path = os.path.join(folder, fname)
            data = np.load(path)
            if data.shape != (sequence_length, FEATURES):
                print(f"    Skipping {path}: shape {data.shape} != "
                      f"({sequence_length}, {FEATURES})")
                continue
            X_all.append(data)
            y_all.append(label_idx)
            loaded += 1

        print(f"  {label:>4s}: {loaded:4d} samples")

    return (np.array(X_all, dtype=np.float32),
            np.array(y_all, dtype=np.int32),
            labels)


print("\n-- Loading dataset -----------------------------------------------------")
X, y, labels = load_data(DATA_PATH, SEQUENCE_LENGTH)
num_classes  = len(labels)

print(f"\n  Total samples : {X.shape[0]}")
print(f"  Shape         : {X.shape}")
print(f"  Classes ({num_classes})  : {labels}")

if X.shape[0] == 0:
    raise RuntimeError("No data loaded. Check DATA_PATH and folder structure.")

# ===============================================================================
# 2. GLOBAL NORMALISATION
# ===============================================================================
# WHY compute on entire dataset before splitting:
#   For static poses, the mean/std of landmarks is dominated by the hand's
#   resting geometry which is class-independent. Computing on train-only would
#   produce marginally different statistics — acceptable here since poses are
#   i.i.d. Unlike time-series forecasting, there is no future-data risk from
#   using the full dataset for scaler fitting on a pose classifier.
#
#   If you want strict train-only statistics: compute mean/std after the split
#   and apply to val — either approach is defensible for static poses.

print("\n-- Computing global normalisation --------------------------------------")

flat       = X.reshape(-1, FEATURES)               # (N*T, 63)
scaler_mean = flat.mean(axis=0)                    # (63,)
scaler_std  = flat.std(axis=0) + 1e-8              # (63,) eps guards /0

def normalise(X, mean, std):
    orig = X.shape
    flat = X.reshape(-1, FEATURES)
    flat = (flat - mean) / std
    return flat.reshape(orig).astype(np.float32)

X = normalise(X, scaler_mean, scaler_std)

np.save("scaler_mean.npy", scaler_mean)
np.save("scaler_std.npy",  scaler_std)
print(f"  Mean range : [{scaler_mean.min():.4f}, {scaler_mean.max():.4f}]")
print(f"  Std  range : [{scaler_std.min():.4f},  {scaler_std.max():.4f}]")
print("  Saved: scaler_mean.npy, scaler_std.npy")

# ===============================================================================
# 3. STRATIFIED TRAIN / VAL SPLIT
# ===============================================================================
# stratify=y (1D int array) is correct — sklearn requires 1D for stratification.
# This ensures every class is proportionally represented in both splits.

print("\n-- Splitting dataset (stratified) --------------------------------------")
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)
print(f"  Train : {X_train.shape[0]} samples")
print(f"  Val   : {X_val.shape[0]} samples")

y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
y_val_cat   = tf.keras.utils.to_categorical(y_val,   num_classes)

np.save("labels.npy", np.array(labels))
print(f"  Saved: labels.npy  ->  {labels}")

# ===============================================================================
# 4. CLASS WEIGHTS
# ===============================================================================
# WHY: Even when targeting a balanced dataset, some letters (J, Z) that require
#      motion are harder to collect and will naturally have fewer samples.
#      Class weights penalise the loss proportionally, preventing the model
#      from ignoring minority classes during training.

print("\n-- Computing class weights ---------------------------------------------")
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {i: w for i, w in enumerate(class_weights_array)}

# Print weights for inspection
for idx, label in enumerate(labels):
    w = class_weight_dict.get(idx, 1.0)
    bar = "#" * int(w * 10)
    print(f"  {label:>4s}: weight={w:.3f}  {bar}")

# ===============================================================================
# 5. MODEL ARCHITECTURE
# ===============================================================================
# WHY single LSTM, not stacked:
#   These are static poses — 20 frames of the same held hand shape.
#   The LSTM's job is temporal STABILISATION (averaging noisy landmark jitter),
#   not motion detection. A single LSTM(64) reads across 20 frames and
#   produces one stable feature vector representing the average pose.
#   Stacking LSTMs would add parameters without learning anything new,
#   since there is no hierarchical temporal structure to capture.
#
#   return_sequences=False: we want ONE summary vector per sample, not
#   a sequence of hidden states.

model = tf.keras.Sequential([
    # Masking: skip any all-zero frames from short recordings
    tf.keras.layers.Masking(
        mask_value=0.0,
        input_shape=(SEQUENCE_LENGTH, FEATURES)
    ),

    # Single LSTM as temporal smoother across 20 identical-pose frames
    tf.keras.layers.LSTM(64, return_sequences=False),
    tf.keras.layers.Dropout(0.3),

    # Dense feature extractor
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),

    # Softmax over 27 classes (A-Z + 0)
    tf.keras.layers.Dense(num_classes, activation='softmax')
], name="Alphabet_StaticPose_LSTM")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ===============================================================================
# 6. CALLBACKS
# ===============================================================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "best_model.keras",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
]

# ===============================================================================
# 7. TRAINING
# ===============================================================================

print("\n-- Training ------------------------------------------------------------")
history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight_dict,   # compensate for per-class imbalance
    callbacks=callbacks,
    verbose=1
)

# ===============================================================================
# 8. EVALUATION -- OVERALL + PER-CLASS ACCURACY
# ===============================================================================

print("\n-- Evaluation ----------------------------------------------------------")
pred_probs  = model.predict(X_val, verbose=0)
pred_labels = np.argmax(pred_probs, axis=1)
true_labels = y_val

raw_accuracy = np.mean(pred_labels == true_labels)
print(f"\n  Overall val accuracy : {raw_accuracy * 100:.2f}%\n")

# Full classification report with per-class precision / recall / F1
print(classification_report(
    true_labels, pred_labels,
    labels=np.arange(num_classes),
    target_names=labels,
    zero_division=0
))

# Per-class accuracy printed explicitly as requested
print("-- Per-class accuracy --------------------------------------------------")
for idx, label in enumerate(labels):
    mask       = true_labels == idx
    if mask.sum() == 0:
        print(f"  {label:>4s}: no val samples")
        continue
    cls_acc    = np.mean(pred_labels[mask] == idx)
    bar        = "#" * int(cls_acc * 20)
    print(f"  {label:>4s}: {cls_acc * 100:6.2f}%  {bar}")

# ===============================================================================
# 9. TRAINING CURVES
# ===============================================================================

plt.figure(figsize=(13, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.title("Accuracy"); plt.legend(); plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Loss"); plt.legend(); plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves_alphabet.png", dpi=150)
plt.show()
print("\n  Saved: training_curves_alphabet.png")

# ===============================================================================
# 10. CONFUSION MATRIX
# ===============================================================================

cm = confusion_matrix(true_labels, pred_labels, labels=np.arange(num_classes))
plt.figure(figsize=(max(10, num_classes // 2), max(8, num_classes // 2)))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=labels, yticklabels=labels,
            cmap='Blues')
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title("Confusion Matrix -- Alphabet Val Set")
plt.tight_layout()
plt.savefig("confusion_matrix_alphabet.png", dpi=150)
plt.show()
print("  Saved: confusion_matrix_alphabet.png")

# -- Val samples per class ----------------------------------------------------
print("\n-- Val samples per class -----------------------------------------------")
counts = Counter(true_labels.tolist())
for idx, label in enumerate(labels):
    n    = counts.get(idx, 0)
    flag = "  <-- LOW" if n < 5 else ""
    print(f"  {label:>4s}: {n:4d} samples{flag}")

# ===============================================================================
# 11. FINAL SUMMARY
# ===============================================================================

print("\n=======================================================================")
print("  TRAINING COMPLETE — ALPHABET CLASSIFIER")
print(f"  Val accuracy   : {raw_accuracy * 100:.2f}%")
print("  Output files:")
print("    best_model.keras")
print("    labels.npy")
print("    scaler_mean.npy")
print("    scaler_std.npy")
print("    training_curves_alphabet.png")
print("    confusion_matrix_alphabet.png")
print("=======================================================================\n")
