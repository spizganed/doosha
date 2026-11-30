"""Matched EQ for rendered clips: fit on the validation clips, apply to all.

Usage (in train/): python eqfile.py DIR NAME [--fit 0-29]
Fits the third-octave EQ of eq.py (teacher minus NAME, long-term spectrum of the speech frames, smoothed over 3
bands, at most 6 dB) on clips 0 to 29 (the validation half of hift.evaluate's order) and writes
DIR/<i>-NAME-eq.wav for all clips. Score it on the test half (30 to 59): python ears.py DIR --clips 30-59 ...
"""
import argparse, re
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import istft, stft
from eq import LIMIT_DB, ltas
import librosa

SR, N, HOP = 24000, 1024, 256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("name")
    p.add_argument("--fit", default="0-29")
    a = p.parse_args()
    lo, hi = map(int, a.fit.split("-"))
    pick = lambda tag: [a.dir / f"{i}-{tag}.{'flac' if tag == 'teacher' else 'wav'}" for i in range(lo, hi + 1)]
    teacher, student = ltas(pick("teacher")), ltas(pick(a.name))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N)
    centres = 1000 * 2 ** (np.arange(-17, 14) / 3)
    fs, db = [], []
    for f in centres:
        band = (freqs >= f / 2 ** (1 / 6)) & (freqs < f * 2 ** (1 / 6))
        if band.sum():
            fs.append(f)
            db.append(np.clip(10 * np.log10(teacher[band].sum() / max(student[band].sum(), 1e-12)), -LIMIT_DB, LIMIT_DB))
    db = np.convolve(np.pad(db, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    print("EQ (Hz: dB):", " ".join(f"{f:.0f}:{v:+.2f}" for f, v in zip(fs, db)))
    gain = 10 ** (np.interp(np.log(np.maximum(freqs, 1)), np.log(fs), db) / 20)
    files = sorted(p for p in a.dir.iterdir() if re.fullmatch(rf"\d+-{re.escape(a.name)}\.wav", p.name))
    for path in files:
        x, _ = sf.read(path, dtype="float32")
        _, _, z = stft(x, SR, nperseg=N, noverlap=N - HOP)
        y = istft(z * gain[:, None], SR, nperseg=N, noverlap=N - HOP)[1][:len(x)]
        sf.write(path.with_name(path.name.replace(".wav", "-eq.wav")), np.clip(y, -1, 1), SR)
    print(len(files), "clips")


if __name__ == "__main__":
    main()
