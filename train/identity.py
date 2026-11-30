"""How close is each stage's voice to the teacher's, apart from noise and buzz?

Usage (bench venv): python identity.py MODEL_DIR...   (bench/models/<name>, 60 annotated sentences, 2 takes each)
  ltas     mean absolute difference of the long-term spectrum (third octaves 100 Hz to 8 kHz, dB, levels aligned)
  mfcc     distance of the mean MFCC vector (coefficients 1 to 19) over speech frames: an identity proxy
  f1, f2   mean first and second formant in vowels (LPC, Hz)
  f0       median pitch (Hz) and its 5 to 95 % range (semitones)
  rate     phonemes per second of speech
Prints the teacher's values and each model's, with the distance to the teacher.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
import gap
from battery import lpc_envelope

SR = 24000
EDGES = 100 * 2 ** (np.arange(0, 19) / 3)          # third octaves 100 Hz to 6.4 kHz (plus the last band to 8 kHz)


def features(y, dur, symbols):
    import librosa
    f, P = signal.welch(y, SR, nperseg=2048)
    ltas = np.array([10 * np.log10(P[(f >= a) & (f < b)].mean() + 1e-16) for a, b in zip(EDGES[:-1], EDGES[1:])])
    ltas -= ltas.mean()
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=1024, hop_length=256)
    lev = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    speech = lev > np.percentile(lev, 30)
    mfcc = mf[1:, speech[:mf.shape[1]]].mean(1)
    end = np.cumsum(dur)
    f1, f2 = [], []
    for i, sym in enumerate(symbols):
        if audit.phone_class(sym) == "vowel" and dur[i] >= 6:
            mid = (end[i] - dur[i] // 2) * 256
            fr = y[mid - 384: mid + 384]
            if len(fr) < 768:
                continue
            fr = signal.lfilter([1, -0.97], [1], signal.resample_poly(fr, 1, 2)) * np.hanning(384)
            env = lpc_envelope(fr, order=12)
            if env is None:
                continue
            w, h = env
            w = w / 2
            peaks, _ = signal.find_peaks(h)
            fr_hz = [w[p] for p in peaks if 200 < w[p] < 3500]
            if len(fr_hz) >= 2:
                f1.append(fr_hz[0]); f2.append(fr_hz[1])
    f0 = gap.f0_track(y)
    fv = f0[f0 > 0]
    phones = sum(1 for s in symbols if audit.phone_class(s) not in ("start", "end", "space", "pause"))
    speech_s = sum(d for d, s in zip(dur, symbols) if audit.phone_class(s) not in ("start", "end", "space", "pause")) * 256 / SR
    return {"ltas": ltas, "mfcc": mfcc, "f1": np.mean(f1) if f1 else np.nan, "f2": np.mean(f2) if f2 else np.nan,
            "f0": np.median(fv) if len(fv) else np.nan,
            "range": 12 * np.log2(np.percentile(fv, 95) / np.percentile(fv, 5)) if len(fv) > 10 else np.nan,
            "rate": phones / max(speech_s, 1e-3)}


def job(a):
    name, row, path = a
    if name == "teacher":
        return features(audit.load(path), np.array(row["durations"]), row["symbols"].split())
    y, d = audit.synthesize(HERE.parent / "bench" / "models" / name, row)
    return features(y, d, row["symbols"].split())


def main():
    audio = {}
    for f in ("test.jsonl", "validation.jsonl"):
        for line in open(HERE / f):
            r = json.loads(line); audio[r["id"]] = HERE / r["audio"]
    rows = [json.loads(l) for f in ("test", "validation") for l in open(HERE / f"annotations/{f}.jsonl")]
    with ProcessPoolExecutor(8) as pool:
        t = list(pool.map(job, [("teacher", r, audio[r["id"]]) for r in rows]))
        T = {k: np.nanmean([x[k] for x in t], 0) for k in t[0]}
        print(f"{'model':16} {'ltas':>6} {'mfcc':>6} {'f1':>6} {'f2':>6} {'f0':>6} {'range':>6} {'rate':>6}")
        print(f"{'teacher':16} {0:6.2f} {0:6.2f} {T['f1']:6.0f} {T['f2']:6.0f} {T['f0']:6.1f} {T['range']:6.2f} {T['rate']:6.2f}")
        for name in sys.argv[1:]:
            s = list(pool.map(job, [(name, r, audio[r["id"]]) for r in rows for _ in range(2)]))
            S = {k: np.nanmean([x[k] for x in s], 0) for k in s[0]}
            print(f"{name:16} {np.abs(S['ltas'] - T['ltas']).mean():6.2f} {np.linalg.norm(S['mfcc'] - T['mfcc']):6.2f} "
                  f"{S['f1']:6.0f} {S['f2']:6.0f} {S['f0']:6.1f} {S['range']:6.2f} {S['rate']:6.2f}", flush=True)


if __name__ == "__main__":
    main()
