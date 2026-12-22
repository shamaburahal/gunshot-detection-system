"""
features.py
-----------
Audio feature extraction for gunshot detection.

We extract a fixed-length feature vector from any audio clip. The vector mixes
three families of features that together separate gunshots from everyday noise:

  1. MFCCs (Mel-Frequency Cepstral Coefficients) + their mean/std over time.
     These describe the overall "timbre" / spectral shape of the sound.
  2. Spectral descriptors: centroid, rolloff, bandwidth, flatness, zero-crossing
     rate. These captured the clearest gunshot-vs-noise separation in our analysis.
  3. Temporal / energy descriptors: how sharp the onset is and how fast the
     sound decays. Gunshots are impulsive: a very sharp attack and a fast decay.
"""

import numpy as np
import librosa

# Standard analysis settings. We resample everything to ONE sample rate so that
# files recorded at 44.1 kHz and 48 kHz produce comparable features.
SAMPLE_RATE = 22050      # Hz - plenty for gunshot content, keeps things fast
N_MFCC = 20              # number of MFCC coefficients


def load_audio(path, sr=SAMPLE_RATE):
    """Load an audio file as mono at a fixed sample rate, normalized to [-1, 1]."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    # Peak-normalize so loudness/volume of playback does not bias the model
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y, sr


def extract_features(y, sr=SAMPLE_RATE):
    """
    Turn a 1-D audio signal into a single fixed-length feature vector.
    Returns a 1-D numpy array.
    """
    feats = []

    # ---- 1. MFCCs (mean + std across time) -------------------------------
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    feats.extend(np.mean(mfcc, axis=1))   # average timbre
    feats.extend(np.std(mfcc, axis=1))    # how much timbre varies in time

    # Also the first derivative (delta) of the MFCCs - captures how the
    # spectrum changes over time, which is strong for impulsive sounds.
    delta = librosa.feature.delta(mfcc)
    feats.extend(np.mean(delta, axis=1))

    # ---- 2. Spectral descriptors -----------------------------------------
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    flatness = librosa.feature.spectral_flatness(y=y)
    zcr = librosa.feature.zero_crossing_rate(y)

    for f in (centroid, rolloff, bandwidth, flatness, zcr):
        feats.append(np.mean(f))
        feats.append(np.std(f))

    # ---- 3. Temporal / energy descriptors --------------------------------
    rms = librosa.feature.rms(y=y)[0]
    feats.append(np.mean(rms))
    feats.append(np.std(rms))
    feats.append(np.max(rms))

    # Onset sharpness: peak of the onset-strength envelope.
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    feats.append(np.max(onset_env))
    feats.append(np.mean(onset_env))

    # Decay ratio: energy 10 frames after the peak vs. at the peak.
    # Gunshots decay fast -> small ratio. Sustained sounds -> large ratio.
    peak_frame = int(np.argmax(rms))
    if peak_frame + 10 < len(rms):
        decay_ratio = rms[peak_frame + 10] / (rms[peak_frame] + 1e-9)
    else:
        decay_ratio = 1.0
    feats.append(decay_ratio)

    # Crest factor: peak amplitude / RMS amplitude. Impulsive sounds are spiky.
    crest = np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-9)
    feats.append(crest)

    return np.array(feats, dtype=np.float32)


def features_from_file(path, sr=SAMPLE_RATE):
    """Convenience: load a file and return its feature vector."""
    y, sr = load_audio(path, sr=sr)
    return extract_features(y, sr)
