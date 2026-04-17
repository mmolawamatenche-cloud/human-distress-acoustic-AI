import os
from collections import Counter

import joblib
import numpy as np
from scipy.io import wavfile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# ===== DATASET PATH =====
dataset_path = "sounds"

if not os.path.isdir(dataset_path):
    raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

X = []
y = []

# ===== LOAD DATA =====
for label in sorted(os.listdir(dataset_path)):
    folder_path = os.path.join(dataset_path, label)
    if not os.path.isdir(folder_path):
        continue

    for file in sorted(os.listdir(folder_path)):
        if not file.lower().endswith(".wav"):
            continue

        file_path = os.path.join(folder_path, file)

        try:
            sr, data = wavfile.read(file_path)

            if data.ndim > 1:
                data = data.mean(axis=1)

            max_val = np.max(np.abs(data))
            if max_val == 0:
                print(f"Skipping silent file: {file_path}")
                continue

            data = data / max_val
            energy = np.sum(data**2)
            zcr = np.mean(np.abs(np.diff(np.sign(data))))

            X.append([energy, zcr])
            y.append(label)

        except Exception as e:
            print(f"Error loading {file_path}: {e}")

if len(X) == 0:
    raise ValueError("No valid WAV files found in the dataset.")

print(f"Loaded {len(X)} audio files from {dataset_path}")
print("Class counts:", Counter(y))

X = np.array(X)
y = np.array(y)

# ===== TRAIN / TEST SPLIT =====
if len(X) < 8 or len(set(y)) == 1:
    print("Warning: dataset too small for a reliable test split. Training on all available data.")
    X_train, y_train = X, y
    X_test, y_test = np.empty((0, X.shape[1])), np.empty((0,), dtype=y.dtype)
else:
    try:
        stratify = y if len(set(y)) > 1 and len(X) >= len(set(y)) * 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify,
        )
    except ValueError as e:
        print(f"Warning: could not split dataset for evaluation: {e}")
        X_train, y_train = X, y
        X_test, y_test = np.empty((0, X.shape[1])), np.empty((0,), dtype=y.dtype)

# ===== TRAIN MODEL =====
model = RandomForestClassifier()
model.fit(X_train, y_train)

# ===== TEST MODEL =====n
print("\n=== MODEL PERFORMANCE ===")
if len(y_test) > 0:
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, zero_division=0))
else:
    print("No test split performed due to a small dataset.")

# ===== SAVE MODEL =====
joblib.dump(model, "distress_model.pkl")
print("\nModel saved as distress_model.pkl")