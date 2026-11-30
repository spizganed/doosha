"""High-band shaping from the wave's own pulses (a post-process, numpy and scipy only).

The student's band above CUT Hz is a steady hiss; the teacher's comes in bursts with
each glottal pulse. The 1.5 to 5 kHz band of the student already has the pulses
(its kurtosis is near the teacher's), so its envelope gives their exact times.
In voiced frames, the band above CUT is multiplied by that envelope, normalized to
a mean of 1 over 20 ms. Zero-phase filters keep the bursts on the pulses.

Usage: python hfshape.py SAMPLES_DIR NAME DEPTH...  writes <i>-NAME-hs<DEPTH>.wav
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 24000
CUT = 5000.0
SOURCE = (1500.0, 5000.0)


def smooth(x, width):
    k = np.hanning(width + 2)[1:-1]
    return np.convolve(x, k / k.sum(), mode="same")


def voicing(y, hop=240, size=960):
    """Per-sample voicing weight 0 to 1: normalized autocorrelation peak of
    the band below 1 kHz at 70 to 400 Hz lags, in 40 ms frames."""
    low = signal.sosfiltfilt(signal.butter(4, 1000, "lowpass", fs=SR, output="sos"), y)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(low, size // 2), size)[::hop] * np.hanning(size)
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * size)) ** 2)[:, :size]
    ac = ac / (ac[:, :1] + 1e-12)
    peak = ac[:, SR // 400:SR // 70].max(1)
    loud = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    weight = np.clip((peak - 0.4) / 0.3, 0, 1) * (loud > loud.max() - 40)
    return smooth(np.repeat(weight, hop)[:len(y)], 2 * hop)


def shape(y, depth, cut=CUT):
    sos_src = signal.butter(4, SOURCE, "bandpass", fs=SR, output="sos")
    envelope = smooth(np.abs(signal.hilbert(signal.sosfiltfilt(sos_src, y))), 24)   # 1 ms
    envelope = envelope / (smooth(envelope, 480) + 1e-9)                              # mean 1 over 20 ms
    high = signal.sosfiltfilt(signal.butter(6, cut, "highpass", fs=SR, output="sos"), y)
    gain = np.maximum(1 + depth * voicing(y) * (envelope - 1), 0)
    return (y + high * (gain - 1)).astype(np.float32)


def main():
    root, name, depths = Path(sys.argv[1]), sys.argv[2], [float(d) for d in sys.argv[3:]]
    for path in sorted(root.glob(f"*-{name}.wav")):
        y, sr = sf.read(path, dtype="float32")
        assert sr == SR
        for d in depths:
            sf.write(path.with_name(path.name.replace(f"-{name}.wav", f"-{name}-hs{d:g}.wav")), shape(y, d), SR)


if __name__ == "__main__":
    main()
