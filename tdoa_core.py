"""
tdoa_core.py
------------
The math engine for acoustic source localization by TDOA
(Time Difference Of Arrival).

Two jobs:
  1. Estimate the time delay between two recordings of the same sound,
     using GCC-PHAT (the robust, echo-resistant standard method).
  2. Given microphone positions and the measured arrival-time differences,
     solve for the (x, y) position of the sound source.

Nothing here needs hardware. When you switch to real microphones, only the
*source* of the signals changes - this math stays identical.
"""

import numpy as np
from scipy.optimize import least_squares

SPEED_OF_SOUND = 343.0   # metres per second, dry air at ~20 C


# ---------------------------------------------------------------------------
# 1. Time-delay estimation between two signals
# ---------------------------------------------------------------------------
def gcc_phat(sig, ref, fs, max_tau=None, interp=16):
    """
    Estimate the time delay (in seconds) between `sig` and `ref` using the
    Generalized Cross-Correlation with Phase Transform (GCC-PHAT).

    A positive result means `sig` arrives LATER than `ref`.

    Why GCC-PHAT and not plain cross-correlation:
      It whitens the spectrum (keeps only phase information), which makes the
      correlation peak very sharp and far more robust to echoes and coloured
      noise - exactly the conditions in a real street.
    """
    n = sig.shape[0] + ref.shape[0]

    SIG = np.fft.rfft(sig, n=n)
    REF = np.fft.rfft(ref, n=n)
    R = SIG * np.conj(REF)

    # PHAT weighting: divide by magnitude, keep only phase
    denom = np.abs(R)
    denom[denom < 1e-12] = 1e-12
    R /= denom

    # Upsample (interp) for sub-sample delay resolution
    cc = np.fft.irfft(R, n=interp * n)

    max_shift = int(interp * n / 2)
    if max_tau is not None:
        max_shift = min(int(interp * fs * max_tau), max_shift)

    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))

    shift = np.argmax(np.abs(cc)) - max_shift
    tau = shift / float(interp * fs)
    return tau


# ---------------------------------------------------------------------------
# 2. Build delayed signals for a simulated scene (no hardware needed)
# ---------------------------------------------------------------------------
def simulate_signals(source_xy, mic_positions, base_signal, fs,
                     c=SPEED_OF_SOUND, snr_db=20.0, seed=None):
    """
    Given a source position, mic positions, and one 'dry' sound (e.g. a real
    gunshot WAV), produce what each microphone would record: the same sound,
    delayed by its travel time, attenuated by distance, plus a little noise.

    Returns: list of 1-D arrays (one recording per microphone).
    """
    rng = np.random.default_rng(seed)
    mic_positions = np.asarray(mic_positions, dtype=float)
    source_xy = np.asarray(source_xy, dtype=float)

    distances = np.linalg.norm(mic_positions - source_xy, axis=1)
    delays = distances / c                      # seconds
    delay_samples = np.round(delays * fs).astype(int)

    max_delay = delay_samples.max()
    out_len = len(base_signal) + max_delay + 1

    recordings = []
    sig_power = np.mean(base_signal ** 2) + 1e-12
    for d_samp, dist in zip(delay_samples, distances):
        rec = np.zeros(out_len, dtype=np.float64)
        # 1/distance amplitude attenuation (clamp so nearby mics don't explode)
        atten = 1.0 / max(dist, 0.5)
        rec[d_samp:d_samp + len(base_signal)] = base_signal * atten

        # add white noise at the requested SNR
        noise_power = sig_power * atten ** 2 / (10 ** (snr_db / 10))
        rec += rng.normal(0, np.sqrt(noise_power), size=out_len)
        recordings.append(rec)

    return recordings


# ---------------------------------------------------------------------------
# 3. Localize the source from measured TDOAs
# ---------------------------------------------------------------------------
def measure_tdoas(recordings, fs, ref=0):
    """
    Estimate the arrival-time difference of every mic relative to `ref`,
    using GCC-PHAT. Returns an array of TDOAs (seconds), tdoa[ref] == 0.
    """
    tdoas = np.zeros(len(recordings))
    for i, rec in enumerate(recordings):
        if i == ref:
            continue
        tdoas[i] = gcc_phat(rec, recordings[ref], fs)
    return tdoas


def localize(mic_positions, tdoas, ref=0, c=SPEED_OF_SOUND, guess=None):
    """
    Solve for the source (x, y) given mic positions and TDOAs relative to the
    reference mic. Uses non-linear least squares: we look for the point whose
    predicted TDOAs best match the measured ones.

    Works with 3 mics (minimum for 2-D) but is more accurate with 4+.
    """
    mic_positions = np.asarray(mic_positions, dtype=float)
    ref_pos = mic_positions[ref]

    # measured range differences (distance to mic i minus distance to ref)
    range_diff = c * np.asarray(tdoas)

    def residuals(p):
        d = np.linalg.norm(mic_positions - p, axis=1)
        d_ref = np.linalg.norm(ref_pos - p)
        predicted = d - d_ref
        return predicted - range_diff

    if guess is None:
        guess = mic_positions.mean(axis=0)   # start at the centroid

    sol = least_squares(residuals, guess, method="lm")
    return sol.x
