"""De-esser for rendered clips: compress the 4 to 10 kHz band in the loudest sibilant frames.

Usage (in the repo root): python train/deess.py DIR SUFFIX [--depth 4] [--percentile 85]
Reads DIR/<i>-SUFFIX.wav and writes DIR/<i>-SUFFIX-deess<depth>.wav. In each frame, the energy E of the 4 to 10 kHz
band above the clip's percentile threshold is compressed with a ratio of 2, with at most --depth dB of cut.
The gain is smoothed over 3 frames and fades in from 3.5 to 4.5 kHz. No reference audio is used, so the same
filter can run after synthesis on the phone.
"""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

SR, N, HOP = 24000, 1024, 256


def deess(x, depth, percentile):
    f, _, z = stft(x, SR, nperseg=N, noverlap=N - HOP)
    band = (f >= 4000) & (f < 10000)
    e = (np.abs(z[band]) ** 2).sum(0) + 1e-12
    thr = np.percentile(e, percentile)
    gain = np.clip(np.sqrt(thr / e), 10 ** (-depth / 20), 1.0)          # ratio 2 above the threshold
    gain = np.convolve(gain, np.ones(3) / 3, mode="same")
    weight = np.clip((f - 3500) / 1000, 0, 1)[:, None]                    # 0 below 3.5 kHz, 1 above 4.5 kHz
    z = z * (1 - weight + weight * gain[None])
    return istft(z, SR, nperseg=N, noverlap=N - HOP)[1][:len(x)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("suffix")
    p.add_argument("--depth", type=float, default=4.0)
    p.add_argument("--percentile", type=float, default=85.0)
    a = p.parse_args()
    files = sorted(a.dir.glob(f"*-{a.suffix}.wav"))
    for path in files:
        x, sr = sf.read(path)
        assert sr == SR
        y = deess(x, a.depth, a.percentile)
        sf.write(path.with_name(path.name.replace(f"-{a.suffix}.wav", f"-{a.suffix}-deess{a.depth:g}.wav")), y, SR)
    print(f"{len(files)} clips")


if __name__ == "__main__":
    main()
