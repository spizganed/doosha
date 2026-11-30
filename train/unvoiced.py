"""Periodicity in unvoiced frames (fricatives): normalised autocorrelation of
the 3-11 kHz band envelope at lags of 2.5 to 10 ms, on frames that pyin calls
unvoiced but that have speech energy. Real hiss: low. Hiss made from a pulse
train: high. Usage: python unvoiced.py DIR NAME..."""
import re, sys
from pathlib import Path
import librosa, numpy as np, scipy.signal as ss, soundfile as sf

SR, H, N = 24000, 256, 1024


def measure(path):
    y, sr = sf.read(path, dtype="float32")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=600, sr=SR, frame_length=N, hop_length=H)
    level = librosa.feature.rms(y=y, frame_length=N, hop_length=H)[0]
    env = np.abs(ss.hilbert(ss.sosfilt(ss.butter(6, [3000, 11000], "bandpass", fs=SR, output="sos"), y)))
    peaks = []
    for t in range(min(len(voiced), len(level))):
        if voiced[t] or level[t] < 0.1 * level.max():
            continue
        seg = env[t * H: t * H + N]
        if len(seg) < N:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, "full")[N - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        peaks.append(ac[int(0.0025 * SR):int(0.010 * SR)].max())
    return np.mean(peaks) if peaks else np.nan, len(peaks)


d = Path(sys.argv[1])
for name in sys.argv[2:]:
    files = sorted(p for p in d.iterdir() if re.fullmatch(rf"\d+-{re.escape(name)}\.(wav|flac)", p.name))[:12]
    r = np.array([measure(p) for p in files])
    print(f"{name:10s} unvoiced periodicity {np.nanmean(r[:, 0]):.3f}  frames {int(r[:, 1].sum())}")
