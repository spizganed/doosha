"""The whole listening battery in one call: every measure we use, each source against the teacher.

Usage (in train/): python ears.py DIR [--clips A-B] NAME...   (DIR holds <i>-teacher.flac and <i>-NAME.wav, as
hift.evaluate writes; --clips limits the own measures to clips A to B, for example the test half 30-59)
Prints one table (a row per measure, a column per source) and appends one JSON line per source to ears.jsonl, so
checkpoints can be compared over time. Each measure is a difference to the teacher (0 = the same as the teacher)
unless it says "abs". The last row counts the measures where a source is the closest to the teacher.

Measures (own, numpy only):
  mel          L1 of the log-mel (the training loss, 0 to 12 kHz)
  stft         multi-resolution log-magnitude STFT error (windows 512, 1024, 2048)
  ltas <band>  long-term level in speech frames, dB, signed: warmth (0.1-0.5 k, 0.5-2 k), presence (2-5 k), air
  sib <band>   level in the teacher's sibilant frames, dB, signed (harsh s and t: 2-4 k and 4-10 k)
  sib flat     spectral flatness 4-10 kHz in sibilant frames (higher = plain hiss, lower = shaped noise)
  sib crest    peak-to-RMS of the 4-10 kHz band in sibilant frames (higher = spiky noise)
  onset        99th percentile of the frame-to-frame rise of the 4-10 kHz level, dB (sharpness of t, k, p)
  pause floor  level of the quietest 10 % of frames against the loud frames, dB (noise in pauses and breaths)
  breath level level in the teacher's pause frames (between words), dB against the speech level
  range        loudness range: 95th minus 10th percentile of frame levels, dB (flat or lively)
From the other scripts (run as they are): breath.py (periodicity in unvoiced sound), unvoiced.py (pulsed hiss),
crackle.py (clicks, frame-rate buzz), hnr60.py (harmonic-to-noise per band).
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 24000
LTAS = [(100, 500), (500, 2000), (2000, 5000), (5000, 8000), (8000, 12000)]
SIB = [(2000, 4000), (4000, 10000)]


def frames(x, n, h):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n // 2)), n)[::h]


def power(x, n=1024, h=256):
    return np.abs(np.fft.rfft(frames(x, n, h) * np.hanning(n), axis=1)) ** 2


def mel_basis():
    import librosa
    return librosa.filters.mel(sr=SR, n_fft=1024, n_mels=80)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def own(t, y, basis):
    """Measures of source y against teacher t (both 24 kHz, cut to the same length)."""
    n = min(len(t), len(y))
    t, y = t[:n], y[:n]
    T, Y = power(t), power(y)
    f = np.fft.rfftfreq(1024, 1 / SR)
    out = {"mel": float(np.abs(np.log(np.maximum(basis @ Y.T, 1e-5)) - np.log(np.maximum(basis @ T.T, 1e-5))).mean())}
    e = 0.0
    for w in (512, 1024, 2048):
        a, b = power(t, w, w // 4), power(y, w, w // 4)
        e += np.abs(np.log(np.maximum(a, 1e-10)) - np.log(np.maximum(b, 1e-10))).mean() / 2
    out["stft"] = float(e / 3)
    level = db(T.sum(1))
    speech = level > level.max() - 40
    for lo, hi in LTAS:
        band = (f >= lo) & (f < hi)
        out[f"ltas {lo / 1000:g}-{hi / 1000:g}k"] = float(db(Y[speech][:, band].sum()) - db(Y[speech].sum())
                                                         - db(T[speech][:, band].sum()) + db(T[speech].sum()))
    hi_share = T[:, (f >= 4000) & (f < 10000)].sum(1) / (T.sum(1) + 1e-12)
    sib = (hi_share > 0.5) & (level > np.percentile(level, 50))
    if sib.sum() >= 3:
        for lo, hi in SIB:
            band = (f >= lo) & (f < hi)
            out[f"sib {lo / 1000:g}-{hi / 1000:g}k"] = float(db(Y[sib][:, band].sum()) - db(T[sib][:, band].sum()))
        band = (f >= 4000) & (f < 10000)
        flat = lambda S: np.mean(np.exp(np.mean(np.log(S[sib][:, band] + 1e-12), 1)) / np.mean(S[sib][:, band] + 1e-12, 1))
        out["sib flat"] = float(flat(Y) - flat(T))
        sos = butter(6, [4000, 10000], btype="band", fs=SR, output="sos")
        crest = lambda x: np.mean([np.abs(w).max() / (np.sqrt((w ** 2).mean()) + 1e-9) for w in frames(sosfilt(sos, x), 1024, 256)[sib]])
        out["sib crest"] = float(crest(y) - crest(t))
    rise = lambda S: np.percentile(np.diff(db(S[:, (f >= 4000) & (f < 10000)].sum(1))), 99)
    out["onset"] = float(rise(Y) - rise(T))
    floor = lambda L: np.percentile(L, 10) - np.percentile(L, 95)
    ly = db(Y.sum(1))
    out["pause floor"] = float(floor(ly) - floor(level))
    pause = (level < level.max() - 25) & (level > level.max() - 60)
    if pause.sum() >= 3:
        out["breath level"] = float((db(Y[pause].sum(1)).mean() - db(Y[speech].sum(1)).mean())
                                    - (level[pause].mean() - level[speech].mean()))
    out["range"] = float((np.percentile(ly, 95) - np.percentile(ly, 10)) - (np.percentile(level, 95) - np.percentile(level, 10)))
    return out


def scripts(d, names):
    """Lines of the other scripts, keyed by source name."""
    rows = {}
    for script in ("breath.py", "unvoiced.py", "crackle.py", "hnr60.py"):
        r = subprocess.run([sys.executable, script, str(d), "teacher", *names], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            parts = line.split()
            if parts and parts[0] in ("teacher", *names):
                rows.setdefault(script, {})[parts[0]] = " ".join(parts[1:])
    return rows


def main():
    d, names = Path(sys.argv[1]), sys.argv[2:]
    span = None
    if names and names[0] == "--clips":
        span, names = tuple(map(int, names[1].split("-"))), names[2:]
    basis = mel_basis()
    clips = sorted({int(p.name.split("-")[0]) for p in d.glob("*-teacher.flac")})
    if span:
        clips = [i for i in clips if span[0] <= i <= span[1]]
    table = {n: {} for n in names}
    for n in names:
        acc = {}
        for i in clips:
            path = d / f"{i}-{n}.wav"
            if not path.exists():
                continue
            t, _ = sf.read(d / f"{i}-teacher.flac", dtype="float32")
            y, _ = sf.read(path, dtype="float32")
            for k, v in own(t, y, basis).items():
                acc.setdefault(k, []).append(v)
        table[n] = {k: float(np.mean(v)) for k, v in acc.items()}
    keys = list(dict.fromkeys(k for n in names for k in table[n]))
    print(f"{'measure':14s}" + "".join(f"{n[:18]:>20s}" for n in names))
    wins = {n: 0 for n in names}
    for k in keys:
        vals = [table[n].get(k, float("nan")) for n in names]
        print(f"{k:14s}" + "".join(f"{v:20.3f}" for v in vals))
        best = np.nanargmin([abs(v) for v in vals])
        wins[names[best]] += 1
    print(f"{'closest (n)':14s}" + "".join(f"{wins[n]:20d}" for n in names))
    other = scripts(d, names)
    for script, rows in other.items():
        print(f"-- {script}")
        for n in ("teacher", *names):
            if n in rows:
                print(f"   {n[:18]:18s} {rows[n]}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    with open("ears.jsonl", "a") as fh:
        for n in names:
            fh.write(json.dumps({"time": stamp, "dir": str(d), "name": n, **table[n],
                                 **{s: rows.get(n) for s, rows in other.items()}}) + "\n")


if __name__ == "__main__":
    main()
