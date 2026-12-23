"""Deterministic light mastering for training clips. Same chain for every clip; no learned denoiser.

1. High-pass 75 Hz (4th-order Butterworth, zero phase): removes room/HVAC rumble below the voice.
2. Resample to 24 kHz (Mimi rate): also drops preamp hiss above 12 kHz.
3. Optional pause gate: frames near the noise floor are pulled down by up to `gate_db`, with smooth gain,
   so breaths and word tails stay; only the floor between words gets quieter.
4. Loudness to -17 LUFS, then scale down if the 4x-oversampled peak exceeds -1 dBTP.
"""
import numpy as np
import pyloudnorm as pyln
from scipy.signal import butter, resample_poly, sosfiltfilt

SR = 24000


def master(x, sr, gate_db=0.0, lufs=-17.0):
    x = sosfiltfilt(butter(4, 75, "highpass", fs=sr, output="sos"), x.astype(np.float64))
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    if gate_db > 0:
        hop = SR // 100  # 10 ms
        env = np.sqrt(np.convolve(x ** 2, np.ones(hop * 3) / (hop * 3), "same")[::hop] + 1e-12)
        db = 20 * np.log10(env)
        floor = np.percentile(db, 10)
        # 0 dB above floor+12, full cut at floor+3, linear in between
        cut = np.clip((floor + 12 - db) / 9, 0, 1) * gate_db
        k = np.hanning(9); cut = np.convolve(cut, k / k.sum(), "same")
        gain = 10 ** (-np.repeat(cut, hop)[: len(x)] / 20)
        x = x[: len(gain)] * gain
    meter = pyln.Meter(SR)
    x = x * 10 ** ((lufs - meter.integrated_loudness(x)) / 20)
    tp = np.max(np.abs(resample_poly(x, 4, 1)))
    if tp > 10 ** (-1 / 20):
        x = x * 10 ** (-1 / 20) / tp
    return x.astype(np.float32)
