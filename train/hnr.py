"""Harmonic-to-noise ratio per band on voiced frames: energy within +-20 % of
f0/2 around each harmonic against the energy between the harmonics.
Usage: python hnr.py DIR NAME... (DIR has <i>-NAME.wav or .flac)."""
import re, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf

SR, N, H = 24000, 2048, 256
BANDS = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def hnr(path):
    y, sr = sf.read(path, dtype="float32")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=600, sr=SR, frame_length=N, hop_length=H)
    S = np.abs(librosa.stft(y, n_fft=N, hop_length=H)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N)
    level = 10 * np.log10(S.sum(0) + 1e-12)
    out = np.zeros((len(BANDS), 2))
    for t in range(min(S.shape[1], len(f0))):
        if not voiced[t] or level[t] < level.max() - 30:
            continue
        phase = (freqs / f0[t]) % 1.0
        near = (phase < 0.2) | (phase > 0.8)
        for b, (lo, hi) in enumerate(BANDS):
            band = (freqs >= max(lo, 0.5 * f0[t])) & (freqs < hi)
            out[b, 0] += S[band & near, t].sum()
            out[b, 1] += S[band & ~near, t].sum()
    return out


d = Path(sys.argv[1])
for name in sys.argv[2:]:
    files = sorted(p for p in d.iterdir() if re.fullmatch(rf"\d+-{re.escape(name)}\.(wav|flac)", p.name))[:10]
    total = sum(hnr(p) for p in files)
    print(f"{name:12s} " + "  ".join(f"{lo}-{hi} Hz {10 * np.log10(h / n):5.1f} dB" for (lo, hi), (h, n) in zip(BANDS, total)))
