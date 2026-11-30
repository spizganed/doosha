"""Buzz in breaths, pauses and other unvoiced sound: periodicity where the teacher has no voicing.

Usage: python breath.py DIR NAME...   (DIR has <i>-teacher.flac and <i>-NAME.wav, as hift.evaluate writes them)
The teacher's pitch tracker (pyin) marks its unvoiced frames. In those frames that are not silent (level within
45 dB of the clip's loudest frame), each source's periodicity is the highest normalized autocorrelation of the
0.1 to 3 kHz band at lags of 2.5 to 14 ms (pitch 70 to 400 Hz). 0 is noise, 1 is a pure tone. A value above
the teacher's is buzz in sound that must be noise. Prints the mean, and the share of frames above 0.5.
"""
import re, sys
from pathlib import Path
import librosa
import numpy as np
import scipy.signal as ss
import soundfile as sf

SR, N, H = 24000, 1024, 256
SOS = ss.butter(4, (100, 3000), "bandpass", fs=SR, output="sos")
LAGS = np.arange(int(0.0025 * SR), int(0.014 * SR))


def periodicity(y, frames):
    y = ss.sosfiltfilt(SOS, y)
    out = []
    for t in frames:
        x = y[t * H:t * H + N]
        if len(x) < N:
            out.append(0.0)
            continue
        x = (x - x.mean()) * np.hanning(N)
        r = np.correlate(x, x, "full")[N - 1:]
        out.append(float(r[LAGS].max() / (r[0] + 1e-12)))
    return np.array(out)


def main():
    d, names = Path(sys.argv[1]), sys.argv[2:]
    clips = sorted(int(m[1]) for p in d.iterdir() if (m := re.fullmatch(r"(\d+)-teacher\.flac", p.name)))
    values = {n: [] for n in ["teacher", *names]}
    for i in clips:
        t, _ = sf.read(d / f"{i}-teacher.flac", dtype="float32")
        _, voiced, _ = librosa.pyin(t, fmin=70, fmax=400, sr=SR, frame_length=N, hop_length=H, center=False)
        level = 10 * np.log10(np.array([np.mean(t[k * H:k * H + N] ** 2) + 1e-12 for k in range(len(voiced))]))
        frames = np.where(~voiced & (level > level.max() - 45))[0]
        for n in values:
            y = t if n == "teacher" else sf.read(d / f"{i}-{n}.wav", dtype="float32")[0]
            values[n].append(periodicity(y, frames))
    for n, v in values.items():
        v = np.concatenate(v)
        print(f"{n:14s} unvoiced periodicity {v.mean():.3f}  above 0.5: {np.mean(v > 0.5):5.1%}  ({len(v)} frames)")


if __name__ == "__main__":
    main()
