"""Where does a student differ from the teacher? Per-band measures on matched sentences.

Usage: python gap.py SAMPLES_DIR [NAME]   (files <i>-NAME.wav and <i>-teacher.flac)
Prints, per band, the student minus the teacher for:
  level  long-term level in speech frames (dB, relative to the total)
  harm   harmonic share in voiced frames: energy near k*f0 over all energy (higher = more periodic)
  kurt   kurtosis of the band signal in voiced frames (higher = pulses, lower = steady noise)
  floor  level of the quietest 10 % of speech frames (dB, relative to the loud frames)
Needs numpy, scipy and soundfile only.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 24000
BANDS = [(60, 300), (300, 800), (800, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 11500)]
N, HOP = 2048, 256


def load(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = signal.resample_poly(y, SR, sr).astype(np.float32)
    return y


def f0_track(y):
    """Autocorrelation pitch per frame (70 to 400 Hz), 0 where unvoiced."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, N // 2), N)[::HOP] * np.hanning(N)
    spec = np.abs(np.fft.rfft(frames, 2 * N)) ** 2
    ac = np.fft.irfft(spec)[:, :N]
    ac = ac / (ac[:, :1] + 1e-12)
    lo, hi = SR // 400, SR // 70
    lag = lo + np.argmax(ac[:, lo:hi], axis=1)
    peak = ac[np.arange(len(ac)), lag]
    return np.where(peak > 0.5, SR / lag, 0.0)


def measure(y):
    f, t, Z = signal.stft(y, SR, nperseg=N, noverlap=N - HOP, boundary="even")
    S = np.abs(Z) ** 2
    db = 10 * np.log10(S.sum(0) + 1e-12)
    speech = db > db.max() - 45
    f0 = f0_track(y)[: S.shape[1]]
    voiced = speech[: len(f0)] & (f0 > 0)
    tot = S[:, speech].sum()
    out = {"level": [], "harm": [], "kurt": [], "floor": []}
    lvl = db[speech]
    quiet = np.where(speech)[0][lvl <= np.quantile(lvl, 0.1)]
    loud = np.where(speech)[0][lvl >= np.quantile(lvl, 0.7)]
    for a, b in BANDS:
        band = (f >= a) & (f < b)
        out["level"].append(10 * np.log10(S[band][:, speech].sum() / tot + 1e-12))
        # Harmonic share: bins within 25 % of f0/2 of a harmonic, per voiced frame.
        shares = []
        for j in np.where(voiced)[0]:
            h = f[band] / f0[j]
            near = np.abs(h - np.round(h)) < 0.25
            e = S[band, j]
            shares.append(e[near].sum() / (e.sum() + 1e-12))
        out["harm"].append(float(np.mean(shares)) if shares else np.nan)
        sos = signal.butter(6, [a, min(b, SR / 2 - 100)], "bandpass", fs=SR, output="sos")
        x = signal.sosfilt(sos, y)
        fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, N // 2), 480)[::HOP][: len(voiced)]
        fr = fr[voiced[: len(fr)]]
        out["kurt"].append(float(np.mean((fr ** 4).mean(1) / ((fr ** 2).mean(1) ** 2 + 1e-20))) if len(fr) else np.nan)
        out["floor"].append(10 * np.log10(S[band][:, quiet].mean() / (S[band][:, loud].mean() + 1e-20) + 1e-12))
    return {k: np.array(v) for k, v in out.items()}


def main():
    root, name = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "final"
    ids = sorted(int(p.name.split("-")[0]) for p in root.glob("*-teacher.flac"))
    student, teacher = [], []
    for i in ids:
        student.append(measure(load(root / f"{i}-{name}.wav")))
        teacher.append(measure(load(root / f"{i}-teacher.flac")))
    print("band Hz        " + "".join(f"{f'{a}-{b}':>11}" for a, b in BANDS))
    for key in ("level", "harm", "kurt", "floor"):
        s = np.nanmean([m[key] for m in student], 0)
        t = np.nanmean([m[key] for m in teacher], 0)
        print(f"{key:6} teacher" + "".join(f"{v:11.2f}" for v in t))
        print(f"{key:6} student" + "".join(f"{v:11.2f}" for v in s))


if __name__ == "__main__":
    main()
