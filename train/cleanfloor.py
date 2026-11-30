"""Downward expander: turn down the quiet moments (silence, breath tails, the floor
between words) so the noise floor matches the teacher's; the voice is not touched.

The student's floor is about 9 dB louder and brighter than the teacher's (5th percentile
of 21 ms frame levels: -61.5 against -70 dB below the loud frames). Frames quieter than
THRESHOLD dB below the loud level are turned down by RATIO times their distance below the
threshold, at most DEPTH dB. The gain is smoothed (about 15 ms), so no clicks.
Cost: one framewise RMS and one smoothing pass, a small fraction of synthesis time.

Usage: python cleanfloor.py IN.wav OUT.wav
"""
import sys

import numpy as np

THRESHOLD, RATIO, DEPTH = -42.0, 1.0, 9.0


def clean_floor(wave, sample_rate=24000, threshold=THRESHOLD, ratio=RATIO, depth=DEPTH):
    hop = sample_rate // 200                                   # 5 ms
    n = len(wave)
    pad = np.pad(wave, (hop, hop + (-n) % hop))
    frames = np.lib.stride_tricks.sliding_window_view(pad, 4 * hop)[::hop]
    level = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    loud = np.percentile(level, 95)
    below = threshold - (level - loud)                         # dB under the threshold
    gain_db = -np.clip(ratio * below, 0.0, depth)
    kernel = np.hanning(7)[1:-1]
    gain_db = np.convolve(np.pad(gain_db, 2, mode="edge"), kernel / kernel.sum(), mode="valid")
    centres = np.arange(len(gain_db)) * hop + 2 * hop          # frame centres in the padded signal
    gain = 10 ** (np.interp(np.arange(n) + hop, centres, gain_db) / 20)
    return (wave * gain).astype(wave.dtype)


if __name__ == "__main__":
    import soundfile as sf
    y, sr = sf.read(sys.argv[1], dtype="float32")
    sf.write(sys.argv[2], clean_floor(y, sr), sr)
