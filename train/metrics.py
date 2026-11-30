"""The audit numbers of one ONNX model in one line, for comparing checkpoints.

Usage (bench venv): python metrics.py MODEL_DIR [LABEL]
The model speaks the 60 annotated test and validation sentences (audit.py) and is compared with the teacher:
  timbre     mean log-mel distance per segment (dB, lower is better)
  q_rise     pitch change over the last 2 vowels of questions (st; teacher about +1.3)
  end_fall   pitch change in the last 130 ms before a pause (st; teacher about -0.7)
  cons_v     voiced share of consonant segments (teacher about 0.36)
  start_hf   share of energy above 5 kHz before the first phoneme (dB; teacher about -22)
  kurt_hi    kurtosis of the 8 to 11.5 kHz band in voiced frames (teacher about 5.2)
  coh_hi     coherence of the frame-to-frame change at 4 to 8 kHz (teacher about 0.61)
Appends a JSON line to metrics.jsonl and prints the line with the teacher values beside it.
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

PUNCT_END = {"<sp>", "<eos>"} | audit.PUNCT


def wave_measures(y):
    """Kurtosis of the top band in voiced frames, coherence at 4 to 8 kHz, and the
    pitch change before each pause."""
    out = {}
    hi = signal.sosfilt(signal.butter(6, [8000, 11500], "bandpass", fs=audit.SR, output="sos"), y)
    f0 = gap.f0_track(y)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(hi, gap.N // 2), 480)[::gap.HOP][: len(f0)]
    frames = frames[f0[: len(frames)] > 0]
    out["kurt_hi"] = float(np.mean((frames ** 4).mean(1) / ((frames ** 2).mean(1) ** 2 + 1e-20))) if len(frames) else np.nan
    f, _, Z = signal.stft(y, audit.SR, nperseg=1024, noverlap=768)
    L = 20 * np.log10(np.abs(Z) + 1e-7)
    speech = L.max(0) > L.max() - 30
    d = np.diff(L[(f >= 4000) & (f < 8000)][:, speech], axis=1)
    out["coh_hi"] = float(np.mean([np.corrcoef(d[i], d[i + 1])[0, 1] for i in range(0, d.shape[0] - 1, 2)]))
    # Pitch change over the last 12 frames of each voiced run that a pause of 8 frames follows.
    v = f0 > 0
    falls, k = [], 0
    while k < len(v):
        if v[k]:
            e = k
            while e < len(v) and v[e]:
                e += 1
            if e - k >= 14 and e + 8 <= len(v) and not v[e:e + 8].any():
                falls.append(12 * np.log2(f0[e - 1] / f0[e - 12]))
            k = e
        else:
            k += 1
    out["falls"] = falls
    return out


def one(job):
    model, row, path = job
    student, durations = audit.synthesize(model, row)
    teacher = audit.load(path)
    res = {}
    for name, y, dur in (("s", student, durations), ("t", teacher, np.array(row["durations"]))):
        F = audit.frame_features(y)
        res[name] = {"F": None, **wave_measures(y)}
        symbols = row["symbols"].split()
        end = np.cumsum(dur)
        cons, start = [], None
        for i, sym in enumerate(symbols):
            c = audit.phone_class(sym)
            seg = audit.segment_stats(F, end[i] - dur[i], end[i])
            if not seg:
                continue
            if c in ("stop-", "stop+", "fric-", "fric+", "affr-", "affr+", "h", "flap"):
                cons.append(seg["voiced"])
            if c == "start":
                start = seg["hf"]
        res[name]["cons"] = cons
        res[name]["start_hf"] = start
        res[name]["mel"] = F["mel"]
        res[name]["dur"] = dur
        # Questions: pitch over the last 2 vowels (first voiced frame to last voiced frame).
        vowels = [i for i, sym in enumerate(symbols) if audit.phone_class(sym) == "vowel" and dur[i] >= 2][-2:]
        rise = np.nan
        if row["text"].strip().endswith("?") and vowels:
            a, b = end[vowels[0]] - dur[vowels[0]], end[vowels[-1]]
            f0 = F["f0"][a:b]
            good = np.where(~np.isnan(f0))[0]
            if len(good) >= 2:
                rise = 12 * np.log2(f0[good[-1]] / f0[good[0]])
        res[name]["q_rise"] = rise
    # Timbre: per segment, both resampled to 8 frames.
    dists = []
    se, te = np.cumsum(res["s"]["dur"]), np.cumsum(res["t"]["dur"])
    for i in range(len(se)):
        a = res["s"]["mel"][:, se[i] - res["s"]["dur"][i]: se[i]]
        b = res["t"]["mel"][:, te[i] - res["t"]["dur"][i]: te[i]]
        if a.shape[1] and b.shape[1]:
            r = lambda m: np.stack([np.interp(np.linspace(0, m.shape[1] - 1, 8), np.arange(m.shape[1]), x) for x in m])
            dists.append(float(np.abs(r(a) - r(b)).mean()))
    for name in ("s", "t"):
        for k in ("mel", "dur", "F"):
            res[name].pop(k)
    res["timbre"] = float(np.mean(dists))
    return res


def main():
    model = Path(sys.argv[1]).resolve()
    label = sys.argv[2] if len(sys.argv) > 2 else model.name
    audio = {}
    for name in ("test.jsonl", "validation.jsonl"):
        for line in open(HERE / name):
            r = json.loads(line)
            audio[r["id"]] = HERE / r["audio"]
    rows = [json.loads(l) for f in ("test", "validation") for l in open(HERE / f"annotations/{f}.jsonl")]
    with ProcessPoolExecutor(8) as pool:
        res = list(pool.map(one, [(model, r, audio[r["id"]]) for r in rows]))
    summary = {}
    for who in ("s", "t"):
        summary[who] = {
            "q_rise": float(np.nanmean([r[who]["q_rise"] for r in res])),
            "end_fall": float(np.mean([x for r in res for x in r[who]["falls"]])),
            "cons_v": float(np.mean([x for r in res for x in r[who]["cons"]])),
            "start_hf": float(np.nanmean([r[who]["start_hf"] for r in res if r[who]["start_hf"] is not None])),
            "kurt_hi": float(np.nanmean([r[who]["kurt_hi"] for r in res])),
            "coh_hi": float(np.mean([r[who]["coh_hi"] for r in res])),
        }
    record = {"label": label, "timbre": float(np.mean([r["timbre"] for r in res])), **summary["s"], "teacher": summary["t"]}
    with open(HERE / "metrics.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    t = summary["t"]
    print(f"{label}: timbre {record['timbre']:.2f} | q_rise {record['q_rise']:+.2f} (t {t['q_rise']:+.2f}) | end_fall {record['end_fall']:+.2f} "
          f"(t {t['end_fall']:+.2f}) | cons_v {record['cons_v']:.3f} (t {t['cons_v']:.3f}) | start_hf {record['start_hf']:.1f} (t {t['start_hf']:.1f}) "
          f"| kurt_hi {record['kurt_hi']:.2f} (t {t['kurt_hi']:.2f}) | coh_hi {record['coh_hi']:.2f} (t {t['coh_hi']:.2f})")


if __name__ == "__main__":
    main()
