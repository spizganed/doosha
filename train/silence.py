"""Noise floor in silence: the level of each system against the teacher in the teacher's silent frames.

Usage (bench venv, in train/): python silence.py eval-small SYSTEM...
Silent frames: more than 50 dB below the loudest frame of the teacher clip. The level is summed over the silent
frames of all 60 clips, per band, and printed in dB against the teacher. BigVGAN rebuilding the teacher is near
0 dB; our models were 7 to 11 dB too loud at 3-9 kHz (the background hiss).
"""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

N, HOP = 1024, 256
BANDS = ((0, 500), (500, 1500), (1500, 3000), (3000, 4500), (4500, 6500), (6500, 9000), (9000, 12000))


def spectrum(path, frames):
    y = sf.read(path)[0]
    y = np.pad(y, (N // 2, N // 2 + frames * HOP))
    idx = np.arange(frames)[:, None] * HOP + np.arange(N)
    return np.abs(np.fft.rfft(y[idx] * np.hanning(N), axis=1)) ** 2


def main():
    ev, names = Path(sys.argv[1]), sys.argv[2:]
    f = np.linspace(0, 12000, N // 2 + 1)
    teacher = np.zeros(len(BANDS))
    systems = {n: np.zeros(len(BANDS)) for n in names}
    for i in range(60):
        frames = len(sf.read(ev / f"{i}-teacher.flac")[0]) // HOP
        T = spectrum(ev / f"{i}-teacher.flac", frames)
        level = 10 * np.log10(T.sum(1) + 1e-12)
        silent = level < level.max() - 50
        if silent.sum() < 3:
            continue
        band_sum = lambda S: np.array([S[silent][:, (f >= lo) & (f < hi)].sum() for lo, hi in BANDS])
        teacher += band_sum(T)
        for n in names:
            systems[n] += band_sum(spectrum(ev / f"{i}-{n}.wav", frames))
    print("silence floor against the teacher, dB:", " ".join(f"{lo / 1000:g}-{hi / 1000:g}k" for lo, hi in BANDS))
    for n, s in systems.items():
        print(f"  {n:26s}", " ".join(f"{x:+5.1f}" for x in 10 * np.log10(s / teacher)))


if __name__ == "__main__":
    main()
