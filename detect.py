"""
detect.py
---------
Load ONE audio file, decide gunshot vs. not, and show a full visual analysis.

Usage:
    python detect.py path/to/clip.wav

What it shows (one figure, 4 panels):
    1. Waveform            - the raw signal amplitude over time
    2. Spectrogram         - frequency content over time (the "fingerprint")
    3. Average FFT spectrum - which frequencies carry the energy overall
    4. RMS energy envelope  - loudness over time (shows the sharp gunshot attack)

It also prints the verdict and a confidence score, plus the key acoustic
measurements (centroid, rolloff, flatness, decay) so you can see WHY it decided.
"""

import sys
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import librosa
import librosa.display

from features import extract_features, load_audio, SAMPLE_RATE

MODEL_PATH = "model.joblib"

# Decision threshold for the "gunshot" probability. We set it BELOW 0.5 on
# purpose: we would rather raise a false alarm than miss a real gunshot.
GUNSHOT_THRESHOLD = 0.80


def describe_acoustics(y, sr):
    """Return a few human-readable measurements explaining the sound."""
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    rolloff  = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    zcr      = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    rms = librosa.feature.rms(y=y)[0]
    peak_frame = int(np.argmax(rms))
    decay = rms[peak_frame + 10] / (rms[peak_frame] + 1e-9) if peak_frame + 10 < len(rms) else 1.0
    return {
        "Spectral centroid (Hz)": round(centroid, 1),
        "Spectral rolloff (Hz)":  round(rolloff, 1),
        "Spectral flatness":      round(flatness, 4),
        "Zero-crossing rate":     round(zcr, 4),
        "Decay ratio":            round(float(decay), 3),
    }


def analyze(path):
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Run:  python train.py  first.")
        return

    model = joblib.load(MODEL_PATH)

    # --- load + classify ---------------------------------------------------
    y, sr = load_audio(path)
    feats = extract_features(y, sr).reshape(1, -1)
    prob_gunshot = float(model.predict_proba(feats)[0][1])
    is_gunshot = prob_gunshot >= GUNSHOT_THRESHOLD

    verdict = "GUNSHOT DETECTED" if is_gunshot else "Not a gunshot"
    print("=" * 50)
    print(f"File:       {os.path.basename(path)}")
    print(f"Verdict:    {verdict}")
    print(f"Confidence: {prob_gunshot * 100:.1f}% gunshot")
    print("-" * 50)
    for k, v in describe_acoustics(y, sr).items():
        print(f"  {k:<24}: {v}")
    print("=" * 50)

    # --- visualize ---------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"{os.path.basename(path)}   ->   {verdict}  ({prob_gunshot*100:.0f}%)",
                 fontsize=14, fontweight="bold",
                 color=("firebrick" if is_gunshot else "seagreen"))

    t = np.linspace(0, len(y) / sr, len(y))

    # 1. Waveform
    axes[0, 0].plot(t, y, color="steelblue", linewidth=0.6)
    axes[0, 0].set_title("1. Waveform (amplitude vs time)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")

    # 2. Spectrogram (dB)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="hz",
                                   ax=axes[0, 1], cmap="magma")
    axes[0, 1].set_title("2. Spectrogram (frequency vs time)")
    axes[0, 1].set_ylim(0, 11000)
    fig.colorbar(img, ax=axes[0, 1], format="%+2.0f dB")

    # 3. Average FFT spectrum
    fft = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    axes[1, 0].semilogy(freqs, fft + 1e-9, color="darkorange", linewidth=0.7)
    axes[1, 0].set_title("3. Frequency spectrum (energy per frequency)")
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Magnitude (log)")
    axes[1, 0].set_xlim(0, 11000)

    # 4. RMS energy envelope
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.times_like(rms, sr=sr)
    axes[1, 1].plot(times, rms, color="crimson", linewidth=1.2)
    axes[1, 1].fill_between(times, rms, alpha=0.3, color="crimson")
    axes[1, 1].set_title("4. Energy envelope (loudness vs time)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("RMS energy")

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_png = os.path.splitext(os.path.basename(path))[0] + "_analysis.png"
    plt.savefig(out_png, dpi=120)
    print(f"Saved analysis figure -> {out_png}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect.py path/to/audiofile")
    else:
        analyze(sys.argv[1])
