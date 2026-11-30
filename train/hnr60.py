"""Harmonic-to-noise ratio per band on all clips, with the teacher's pitch for every source.

Usage: python hnr60.py DIR NAME...   (DIR has <i>-teacher.flac and <i>-NAME.wav, as hift.evaluate writes them)
hnr.py tracks the pitch of each source and reads 10 clips; here the teacher's pyin track (voiced frames within
30 dB of the loudest) is the same for all sources, so a difference comes from the sound, not from the tracker.
Per band: energy within +-20 % of f0/2 around each harmonic against the energy between them (dB, summed over clips).
"""
import re, sys
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf

SR, N, H = 24000, 2048, 256
BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
freqs = librosa.fft_frequencies(sr=SR, n_fft=N)


def measure(y, f0, frames):
    S = np.abs(librosa.stft(y, n_fft=N, hop_length=H)) ** 2
    out = np.zeros((len(BANDS), 2))
    for t in frames:
        if t >= S.shape[1]:
            continue
        phase = (freqs / f0[t]) % 1.0
        near = (phase < 0.2) | (phase > 0.8)
        for b, (lo, hi) in enumerate(BANDS):
            band = (freqs >= max(lo, 0.5 * f0[t])) & (freqs < hi)
            out[b, 0] += S[band & near, t].sum()
            out[b, 1] += S[band & ~near, t].sum()
    return out


d, names = Path(sys.argv[1]), sys.argv[2:]
clips = sorted(int(m[1]) for p in d.iterdir() if (m := re.fullmatch(r"(\d+)-teacher\.flac", p.name)))
total = {n: np.zeros((len(BANDS), 2)) for n in ["teacher", *names]}
for i in clips:
    t, _ = sf.read(d / f"{i}-teacher.flac", dtype="float32")
    f0, voiced, _ = librosa.pyin(t, fmin=70, fmax=600, sr=SR, frame_length=N, hop_length=H)
    level = 10 * np.log10((np.abs(librosa.stft(t, n_fft=N, hop_length=H)) ** 2).sum(0) + 1e-12)
    frames = [k for k in range(min(len(f0), len(level))) if voiced[k] and level[k] > level.max() - 30]
    for n in total:
        y = t if n == "teacher" else sf.read(d / f"{i}-{n}.wav", dtype="float32")[0]
        total[n] += measure(y, f0, frames)
for n, v in total.items():
    print(f"{n:14s} " + "  ".join(f"{lo}-{hi} Hz {10 * np.log10(h / x):5.2f} dB" for (lo, hi), (h, x) in zip(BANDS, v)))
