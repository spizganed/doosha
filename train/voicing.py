"""Share of speech frames that pyin calls voiced, and the voiced probability
in frames with strong high-frequency energy (fricatives). Usage: python voicing.py DIR NAME..."""
import re, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf

SR, H, N = 24000, 256, 1024


def measure(path):
    y, sr = sf.read(path, dtype="float32")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    f0, voiced, prob = librosa.pyin(y, fmin=70, fmax=600, sr=SR, frame_length=N, hop_length=H)
    S = np.abs(librosa.stft(y, n_fft=N, hop_length=H)) ** 2
    m = min(S.shape[1], len(voiced))
    S, voiced, prob = S[:, :m], voiced[:m], prob[:m]
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N)
    total = S.sum(0)
    speech = 10 * np.log10(total + 1e-12) > 10 * np.log10(total.max()) - 40
    hf_share = S[freqs > 4000].sum(0) / (total + 1e-12)
    fric = speech & (hf_share > 0.5)
    return voiced[speech].mean(), prob[fric].mean() if fric.any() else np.nan, fric.sum()


d = Path(sys.argv[1])
for name in sys.argv[2:]:
    files = sorted(p for p in d.iterdir() if re.fullmatch(rf"\d+-{re.escape(name)}\.(wav|flac)", p.name))[:12]
    r = np.array([measure(p) for p in files])
    print(f"{name:10s} voiced share {r[:, 0].mean():.3f}  voiced prob in fricatives {np.nanmean(r[:, 1]):.3f}  fricative frames {int(r[:, 2].sum())}")
