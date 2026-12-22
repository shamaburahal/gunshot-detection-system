"""
tdoa_sim.py
-----------
Run ONE full TDOA localization scenario and visualize it.

It places 4 virtual microphones, picks a source position, generates what each
mic would hear (using a REAL gunshot recording as the source sound if you give
it one), estimates the time differences with GCC-PHAT, solves for the location,
and draws a map of: mic positions, the true source, and the estimated source.

Usage:
    python tdoa_sim.py                       # uses a synthetic burst
    python tdoa_sim.py path/to/gunshot.wav   # uses a real recording
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from tdoa_core import (simulate_signals, measure_tdoas, localize,
                       SPEED_OF_SOUND)

FS = 22050  # working sample rate

# ---- the scene: 4 microphones in a 10 x 10 metre square -------------------
MICS = np.array([
    [0.0,  0.0],
    [10.0, 0.0],
    [10.0, 10.0],
    [0.0,  10.0],
])

# where the gunshot actually happens (metres)
TRUE_SOURCE = np.array([3.5, 7.0])

SNR_DB = 20.0   # signal-to-noise ratio of the simulated recordings


def load_source_signal(path=None):
    """Return a short 'dry' source sound: a real gunshot if given, else a burst."""
    if path:
        import librosa
        y, _ = librosa.load(path, sr=FS, mono=True)
        # use the loudest 0.3 s around the peak so the burst is well-defined
        peak = int(np.argmax(np.abs(y)))
        half = int(0.15 * FS)
        seg = y[max(0, peak - half): peak + half]
        seg = seg / (np.max(np.abs(seg)) + 1e-9)
        return seg
    # synthetic impulsive burst (decaying noise) if no file supplied
    rng = np.random.default_rng(0)
    n = int(0.05 * FS)
    return rng.normal(0, 1, n) * np.exp(-np.linspace(0, 8, n))


def main(path=None):
    sig = load_source_signal(path)

    # 1. simulate what each mic records
    recordings = simulate_signals(TRUE_SOURCE, MICS, sig, FS,
                                  snr_db=SNR_DB, seed=42)

    # 2. estimate time differences, 3. solve for position
    tdoas = measure_tdoas(recordings, FS, ref=0)
    est = localize(MICS, tdoas, ref=0)
    error = float(np.linalg.norm(est - TRUE_SOURCE))

    print("=" * 50)
    print(f"Source sound : {'real file: ' + path if path else 'synthetic burst'}")
    print(f"True source  : ({TRUE_SOURCE[0]:.2f}, {TRUE_SOURCE[1]:.2f}) m")
    print(f"Estimated    : ({est[0]:.2f}, {est[1]:.2f}) m")
    print(f"Error        : {error:.3f} m")
    print("Measured TDOAs (ms, vs mic 0):", (tdoas * 1000).round(3))
    print("=" * 50)

    # ---- plot -------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 6))

    # left: the map
    axL.scatter(MICS[:, 0], MICS[:, 1], marker="^", s=180,
                color="steelblue", label="Microphones", zorder=3)
    for i, (mx, my) in enumerate(MICS):
        axL.annotate(f"mic {i}", (mx, my), textcoords="offset points",
                     xytext=(8, 8), fontsize=10)
    axL.scatter(*TRUE_SOURCE, marker="*", s=400, color="seagreen",
                label="True source", zorder=4)
    axL.scatter(*est, marker="x", s=200, color="crimson", linewidths=3,
                label="Estimated", zorder=5)
    axL.plot([TRUE_SOURCE[0], est[0]], [TRUE_SOURCE[1], est[1]],
             "r--", alpha=0.6)
    axL.set_title(f"TDOA localization  (error = {error:.2f} m)",
                  fontweight="bold")
    axL.set_xlabel("x (m)"); axL.set_ylabel("y (m)")
    axL.set_aspect("equal"); axL.grid(alpha=0.3); axL.legend()
    axL.set_xlim(-2, 12); axL.set_ylim(-2, 12)

    # right: the recorded signals, offset so the delays are visible
    t = np.arange(len(recordings[0])) / FS * 1000  # ms
    for i, rec in enumerate(recordings):
        axR.plot(t, rec / (np.max(np.abs(rec)) + 1e-9) + i * 2.5,
                 linewidth=0.6, label=f"mic {i}")
    axR.set_title("What each microphone records (note the time shifts)",
                  fontweight="bold")
    axR.set_xlabel("Time (ms)")
    axR.set_yticks([]); axR.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out = "tdoa_simulation.png"
    plt.savefig(out, dpi=120)
    print(f"Saved figure -> {out}")
    plt.show()


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(arg)
