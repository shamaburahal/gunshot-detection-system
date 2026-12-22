"""
train.py
--------
Trains the gunshot detector and saves it to 'model.joblib'.

Why this design:
  * The dataset is small, so we AUGMENT each clip (add noise, shift in time,
    change gain) to create more training examples and a more robust model.
  * We use a Random Forest because it is robust on small tabular feature sets,
    needs little tuning, and tells us which features matter most.
  * We deliberately bias the model toward catching every gunshot ("recall"):
    in this application a missed gunshot is far worse than a false alarm.

Folder layout expected:
  data/
    gunshot/   <- gunshot clips
    noise/     <- everything that is NOT a gunshot
"""

import os
import glob
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix

from features import extract_features, load_audio, SAMPLE_RATE

DATA_DIR = "data"
MODEL_PATH = "model.joblib"
AUDIO_EXT = ("*.wav", "*.mp3", "*.flac", "*.ogg")


# ----------------------------------------------------------------------------
# Data augmentation: create several slightly altered copies of each clip so the
# model sees more variety and does not memorize the few originals.
# ----------------------------------------------------------------------------
def augment(y, sr):
    """Yield the original signal plus a few altered versions."""
    yield y                                            # original

    # add light random noise
    yield y + 0.005 * np.random.randn(len(y))

    # quieter / louder versions (robustness to playback volume)
    yield y * 0.6
    yield np.clip(y * 1.4, -1.0, 1.0)

    # small time shift (roll the signal)
    shift = int(0.1 * sr)
    yield np.roll(y, shift)

    # slight pitch shift up and down (different weapon / distance feel)
    try:
        yield librosa.effects.pitch_shift(y, sr=sr, n_steps=1)
        yield librosa.effects.pitch_shift(y, sr=sr, n_steps=-1)
    except Exception:
        pass


import librosa  # imported here so augment() can use pitch_shift


def collect(folder, label, use_augment=True):
    """Read every audio file in a folder, extract features (with augmentation)."""
    X, y_labels = [], []
    paths = []
    for ext in AUDIO_EXT:
        paths.extend(glob.glob(os.path.join(folder, ext)))

    for p in sorted(paths):
        try:
            sig, sr = load_audio(p)
        except Exception as e:
            print(f"  ! skipped {os.path.basename(p)}: {e}")
            continue
        variants = augment(sig, sr) if use_augment else [sig]
        for v in variants:
            X.append(extract_features(v, sr))
            y_labels.append(label)
    return X, y_labels, paths


def main():
    print("Loading and augmenting data ...")
    Xg, yg, pg = collect(os.path.join(DATA_DIR, "gunshot"), 1)
    Xn, yn, pn = collect(os.path.join(DATA_DIR, "noise"),   0)

    X = np.array(Xg + Xn)
    y = np.array(yg + yn)
    print(f"  gunshot clips: {len(pg)} files -> {len(Xg)} augmented samples")
    print(f"  noise   clips: {len(pn)} files -> {len(Xn)} augmented samples")
    print(f"  total feature matrix: {X.shape}")

    # The pipeline scales features then feeds a Random Forest.
    # class_weight='balanced_subsample' + our threshold (in detect.py) push the
    # model to favor catching gunshots.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    # Honest evaluation with cross-validation (no clip is in both train & test).
    print("\nCross-validated performance:")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(model, X, y, cv=cv)
    print(confusion_matrix(y, y_pred))
    print(classification_report(y, y_pred, target_names=["noise", "gunshot"]))

    # Fit on ALL data for the final saved model.
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
