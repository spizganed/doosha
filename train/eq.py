"""Fit the output EQ of the Vocos head: the long-term spectrum of the teacher
minus that of the student, in third-octave bands, on the speech frames.

Usage: python eq.py DIR NAME [CKPT OUT]
DIR has <i>-teacher.flac and <i>-NAME.wav (from samples.sh, best on validation
sentences, not on the test sentences that score the result).
Prints the (Hz, dB) points. With CKPT and OUT, writes a copy of the inference
checkpoint with config["output_eq"] set to the points.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa

SR = 24000
LIMIT_DB = 6.0


def ltas(paths):
    total = None
    for p in paths:
        y, sr = sf.read(p, dtype="float32")
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
        level = 10 * np.log10(S.sum(0) + 1e-10)
        S = S[:, level > level.max() - 45]
        S = S / S.sum()                        # each clip counts the same
        total = S.sum(1) if total is None else total + S.sum(1)
    return total / total.sum()


def main():
    d, name = Path(sys.argv[1]), sys.argv[2]
    pick = lambda tag: sorted(p for p in d.iterdir() if re.fullmatch(rf"\d+-{re.escape(tag)}\.(wav|flac)", p.name))
    teacher, student = ltas(pick("teacher")), ltas(pick(name))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    centres = 1000 * 2 ** (np.arange(-17, 14) / 3)          # 20 Hz to 10 kHz, third octaves
    points = []
    for f in centres:
        band = (freqs >= f / 2 ** (1 / 6)) & (freqs < f * 2 ** (1 / 6))
        if band.sum() == 0:
            continue
        db = 10 * np.log10(teacher[band].sum() / max(student[band].sum(), 1e-12))
        points.append([float(round(f, 1)), float(np.clip(db, -LIMIT_DB, LIMIT_DB))])
    # Smooth over 3 bands so the EQ follows the trend, not one sentence's formants.
    db = np.array([p[1] for p in points])
    smooth = np.convolve(np.pad(db, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    points = [[f, round(float(v), 2)] for (f, _), v in zip(points, smooth)]
    print(json.dumps(points))
    if len(sys.argv) > 4:
        import torch
        state = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
        state["config"]["output_eq"] = points
        torch.save(state, sys.argv[4])
        print("wrote", sys.argv[4])


if __name__ == "__main__":
    main()
