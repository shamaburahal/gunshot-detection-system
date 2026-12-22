"""
tdoa_eval.py
------------
Stress-test the localization algorithm.

It runs the full pipeline for many source positions across the area, at a
chosen noise level, and reports how large the localization error is at each
point. The result is an error heatmap: green = accurate, red = poor.

This answers the questions your project report will ask:
  * How accurate is the system on average?
  * Where does it work well, and where does it struggle?
  * How does noise (SNR) affect accuracy?

Usage:
    python tdoa_eval.py                 # synthetic burst, default grid
    python tdoa_eval.py gunshot.wav     # use a real recording as the source
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from tdoa_core import simulate_signals, measure_tdoas, localize

FS = 22050

MICS = np.array([
    [0.0,  0.0],
    [10.0, 0.0],
    [10.0, 10.0],
    [0.0,  10.0],
])

GRID_STEP = 1.0     # metres between tested source points
SNR_DB = 15.0       # noise level for the test (lower = harder)
TRIALS = 3          # repeats per point (different noise) -> average error


def load_source_signal(path=None):
    if path:
        import librosa
        y, _ = librosa.load(path, sr=FS, mono=True)
        peak = int(np.argmax(np.abs(y)))
        half = int(0.15 * FS)
        seg = y[max(0, peak - half): peak + half]
        return seg / (np.max(np.abs(seg)) + 1e-9)
    rng = np.random.default_rng(0)
    n = int(0.05 * FS)
    return rng.normal(0, 1, n) * np.exp(-np.linspace(0, 8, n))


def main(path=None):
    sig = load_source_signal(path)

    xs = np.arange(0.5, 10.0, GRID_STEP)
    ys = np.arange(0.5, 10.0, GRID_STEP)
    error_map = np.zeros((len(ys), len(xs)))

    print("Running grid evaluation ... (this takes a moment)")
    all_errors = []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            errs = []
            for trial in range(TRIALS):
                recs = simulate_signals([x, y], MICS, sig, FS,
                                        snr_db=SNR_DB, seed=trial)
                tdoas = measure_tdoas(recs, FS, ref=0)
                est = localize(MICS, tdoas, ref=0)
                errs.append(np.linalg.norm(est - np.array([x, y])))
            err = float(np.mean(errs))
            error_map[iy, ix] = err
            all_errors.append(err)

    all_errors = np.array(all_errors)
    print("=" * 50)
    print(f"Source sound : {'real file' if path else 'synthetic burst'}")
    print(f"SNR          : {SNR_DB} dB")
    print(f"Mean error   : {all_errors.mean():.3f} m")
    print(f"Median error : {np.median(all_errors):.3f} m")
    print(f"90th pct     : {np.percentile(all_errors, 90):.3f} m")
    print(f"Worst error  : {all_errors.max():.3f} m")
    print("=" * 50)

    # ---- heatmap ----------------------------------------------------------
    plt.figure(figsize=(8, 7))
    im = plt.imshow(error_map, origin="lower",
                    extent=[xs.min(), xs.max(), ys.min(), ys.max()],
                    cmap="RdYlGn_r", vmin=0, vmax=max(0.5, np.percentile(all_errors, 95)))
    plt.colorbar(im, label="Localization error (m)")
    plt.scatter(MICS[:, 0], MICS[:, 1], marker="^", s=200,
                color="navy", edgecolor="white", label="Microphones", zorder=3)
    plt.title(f"Localization error across the area  (SNR = {SNR_DB} dB)\n"
              f"mean = {all_errors.mean():.2f} m",
              fontweight="bold")
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.legend(); plt.tight_layout()
    out = "tdoa_error_heatmap.png"
    plt.savefig(out, dpi=120)
    print(f"Saved heatmap -> {out}")
    plt.show()


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(arg)
