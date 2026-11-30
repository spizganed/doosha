"""Spread between renders that are not time-aligned: the floor in the own silent frames of each file, summed per band
over the 60 clips (as silence.py), in dB against render A of the teacher; plus the per-clip spread.
Usage (bench venv, in train/): python teacherspread.py DIR NAME...   (DIR holds <i>-teacher.flac as render A)
"""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

N, HOP = 1024, 256
BANDS = ((0, 500), (500, 1500), (1500, 3000), (3000, 4500), (4500, 6500), (6500, 9000), (9000, 12000))


def floor(path):
    y = sf.read(path)[0]
    y = np.pad(y, (N // 2, N // 2))
    n = (len(y) - N) // HOP + 1
    spec = np.abs(np.fft.rfft(y[np.arange(n)[:, None] * HOP + np.arange(N)] * np.hanning(N), axis=1)) ** 2
    level = 10 * np.log10(spec.sum(1) + 1e-12)
    quiet = level < level.max() - 50
    f = np.linspace(0, 12000, N // 2 + 1)
    return np.array([spec[quiet][:, (f >= lo) & (f < hi)].sum() for lo, hi in BANDS]), int(quiet.sum())


def main():
    d, names = Path(sys.argv[1]), sys.argv[2:]
    ref = [floor(d / f"{i}-teacher.flac") for i in range(60)]
    print("floor in own silent frames, dB against teacher render A: 0-0.5k 0.5-1.5k 1.5-3k 3-4.5k 4.5-6.5k 6.5-9k 9-12k  (silent frames A/B)")
    for n in names:
        rows = [floor(d / f"{i}-{n}.wav") for i in range(60)]
        tot = lambda r: np.sum([x[0] for x in r], 0)
        diff = 10 * np.log10(tot(rows) / tot(ref))
        clip = np.array([10 * np.log10((r[0].sum() + 1e-20) / (a[0].sum() + 1e-20)) for r, a in zip(rows, ref) if r[1] and a[1]])
        print(f"  {n:24s}" + " ".join(f"{v:+6.1f}" for v in diff) + f"   frames {sum(a[1] for a in ref)}/{sum(r[1] for r in rows)}"
              f"   per-clip total floor: median {np.median(clip):+.1f} dB, 10-90 % {np.percentile(clip, 10):+.1f}..{np.percentile(clip, 90):+.1f}")


main()
