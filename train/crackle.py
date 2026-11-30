"""Crackle and frame-rate buzz. Kurtosis of the signal above 6 kHz (clicks give
high values), and the modulation of the 2-12 kHz envelope at the frame rate
(sample_rate / 256 = 93.75 Hz) against nearby modulation frequencies.
Usage: python crackle.py DIR NAME..."""
import re, sys
from pathlib import Path
import librosa, numpy as np, scipy.signal as ss, soundfile as sf

SR = 24000


def measure(path):
    y, sr = sf.read(path, dtype="float32")
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    hp = ss.sosfilt(ss.butter(8, 6000, "highpass", fs=SR, output="sos"), y)
    frames = librosa.util.frame(hp, frame_length=480, hop_length=240)
    rms = np.sqrt((frames ** 2).mean(0)) + 1e-9
    active = rms > np.percentile(rms, 50)
    kurt = np.mean((frames[:, active] ** 4).mean(0) / rms[active] ** 4)
    bp = ss.sosfilt(ss.butter(6, [2000, 11000], "bandpass", fs=SR, output="sos"), y)
    env = np.abs(ss.hilbert(bp))
    env = env - env.mean()
    f, p = ss.welch(env, fs=SR, nperseg=8192)
    at = lambda hz: p[np.argmin(np.abs(f - hz))]
    side = np.mean([at(hz) for hz in (80, 85, 102, 107)])
    return kurt, 10 * np.log10(at(93.75) / side), 10 * np.log10(at(187.5) / np.mean([at(hz) for hz in (175, 180, 195, 200)]))


d = Path(sys.argv[1])
for name in sys.argv[2:]:
    files = sorted(p for p in d.iterdir() if re.fullmatch(rf"\d+-{re.escape(name)}\.(wav|flac)", p.name))
    r = np.array([measure(p) for p in files])
    print(f"{name:12s} HF kurtosis {r[:, 0].mean():5.2f}  93.75 Hz line {r[:, 1].mean():+5.1f} dB  187.5 Hz line {r[:, 2].mean():+5.1f} dB")
