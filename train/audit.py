"""Student against teacher, per phoneme class and position.

The student speaks the exact phoneme sequence of each annotated sentence (tokens and
stress from the annotation), and the ONNX model returns its durations, so both waves
split into the same segments. Per segment: duration, level, voicing, pitch slope,
noise (flatness), highs, and a timbre distance (log-mel, each segment resampled to
8 frames). Groups: phoneme class x position. Large gaps point at issues to listen to.

Usage (bench venv): python audit.py MODEL_DIR [ANNOTATIONS...]
  MODEL_DIR holds onnx/model.onnx (bench/models/<name>). Default annotations:
  annotations/test.jsonl and annotations/validation.jsonl (teacher clips in flac/).
Writes audit-<name>.json (all segments) and prints the group table and the worst segments.
"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

SR, HOP, NFFT = 24000, 256, 1024
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

CLASS = {}
for s in ("p", "t", "k"): CLASS[s] = "stop-"
for s in ("b", "d", "ɡ"): CLASS[s] = "stop+"
for s in ("f", "θ", "s", "ʃ"): CLASS[s] = "fric-"
for s in ("v", "ð", "z", "ʒ"): CLASS[s] = "fric+"
for s in ("tʃ",): CLASS[s] = "affr-"
for s in ("dʒ",): CLASS[s] = "affr+"
for s in ("m", "n", "ŋ", "n̩"): CLASS[s] = "nasal"
for s in ("l", "ɹ", "j", "w", "əl"): CLASS[s] = "liquid"
for s in ("h",): CLASS[s] = "h"
for s in ("ɾ", "ʔ"): CLASS[s] = "flap"
PUNCT = {",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…"}


def phone_class(sym):
    if sym == "<bos>": return "start"
    if sym == "<eos>": return "end"
    if sym == "<sp>": return "space"
    if sym in PUNCT: return "pause"
    return CLASS.get(sym, "vowel")


def positions(symbols):
    """Position of each phone: first (of the sentence), initial, medial, final (of a word), last (before a pause)."""
    out = []
    for i, s in enumerate(symbols):
        c = phone_class(s)
        if c in ("start", "end", "space", "pause"):
            out.append("-"); continue
        prev, nxt = symbols[i - 1], symbols[i + 1] if i + 1 < len(symbols) else "<eos>"
        boundary_before = prev in ("<bos>", "<sp>") or prev in PUNCT
        boundary_after = nxt in ("<sp>", "<eos>") or nxt in PUNCT
        if prev == "<bos>": out.append("first")
        elif boundary_after and (nxt in PUNCT or nxt == "<eos>"): out.append("last")
        elif boundary_after: out.append("final")
        elif boundary_before: out.append("initial")
        else: out.append("medial")
    return out


def frame_features(y):
    import librosa
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP, center=True, pad_mode="constant")) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    mel = 10 * np.log10(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=80) + 1e-8)
    f0, voiced, prob = librosa.pyin(y, fmin=50, fmax=600, sr=SR, frame_length=NFFT, hop_length=HOP, center=True, pad_mode="constant")
    mid = (freqs >= 1000) & (freqs < 5000)
    flat = np.exp(np.log(S[mid] + 1e-12).mean(0)) / (S[mid].mean(0) + 1e-12)
    return {"mel": mel, "db": 10 * np.log10(S.sum(0) + 1e-10), "f0": f0, "voiced": voiced.astype(float), "prob": prob,
            "flat": flat, "hf": 10 * np.log10(S[freqs >= 5000].sum(0) / (S.sum(0) + 1e-12) + 1e-12)}


def segment_stats(F, a, b):
    if b <= a:
        return None
    m = F["mel"][:, a:b]
    idx = np.linspace(0, m.shape[1] - 1, 8)
    resampled = np.stack([np.interp(idx, np.arange(m.shape[1]), row) for row in m])
    v = F["voiced"][a:b]
    f0 = F["f0"][a:b]
    good = np.where(~np.isnan(f0))[0]
    slope = float(12 * np.log2(f0[good[-1]] / f0[good[0]])) if len(good) >= 2 else np.nan
    return {"frames": b - a, "db": float(F["db"][a:b].mean()), "voiced": float(v.mean()), "prob": float(F["prob"][a:b].mean()),
            "slope": slope, "flat": float(F["flat"][a:b].mean()), "hf": float(F["hf"][a:b].mean()), "mel8": resampled}


_sessions = {}


def synthesize(model, row):
    import onnxruntime as ort
    key = str(model)
    if key not in _sessions:                     # one session per model: a worker can serve several models
        options = ort.SessionOptions(); options.intra_op_num_threads = 1
        _sessions[key] = ort.InferenceSession(str(model / "onnx" / "model.onnx"), options, providers=["CPUExecutionProvider"])
    _session = _sessions[key]
    one = lambda v: np.array([v], dtype=np.float32)
    audio, durations = _session.run(None, {"tokens": np.array([row["tokens"]], dtype=np.int64), "stress": np.array([row["stress"]], dtype=np.int64),
                                           "voice": np.array([0], dtype=np.int64), "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0)})
    return audio[0].astype(np.float32), durations[0].astype(int)


def load(path):
    import librosa
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def one(job):
    model, row, audio_path = job
    student, sdur = synthesize(model, row)
    teacher = load(audio_path)
    tdur = np.array(row["durations"])
    if len(sdur) != len(tdur):
        raise ValueError(f"{row['id']}: student returned {len(sdur)} durations for {len(tdur)} tokens")
    Fs, Ft = frame_features(student), frame_features(teacher)
    symbols = row["symbols"].split()
    pos = positions(symbols)
    words = row["text"].split()
    out = []
    se, te = np.cumsum(sdur), np.cumsum(tdur)
    word = 0
    for i, sym in enumerate(symbols):
        if sym == "<sp>": word += 1
        s = segment_stats(Fs, se[i] - sdur[i], se[i])
        t = segment_stats(Ft, te[i] - tdur[i], te[i])
        rec = {"id": row["id"], "i": i, "sym": sym, "class": phone_class(sym), "pos": pos[i],
               "word": words[min(word, len(words) - 1)], "sframes": int(sdur[i]), "tframes": int(tdur[i])}
        if s and t:
            rec["mel"] = float(np.abs(s["mel8"] - t["mel8"]).mean())
            for k in ("db", "voiced", "prob", "slope", "flat", "hf"):
                rec["s_" + k], rec["t_" + k] = s[k], t[k]
        out.append(rec)
    return out


def main():
    model = Path(sys.argv[1]).resolve()
    files = sys.argv[2:] or [str(HERE / "annotations" / "test.jsonl"), str(HERE / "annotations" / "validation.jsonl")]
    audio = {}
    for name in ("test.jsonl", "validation.jsonl", "train.jsonl"):
        p = HERE / name
        if p.exists():
            for line in open(p):
                r = json.loads(line); audio[r["id"]] = HERE / r["audio"]
    jobs = []
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["id"] in audio and audio[r["id"]].exists():
                jobs.append((model, r, audio[r["id"]]))
    with ProcessPoolExecutor(8) as pool:
        segments = [s for part in pool.map(one, jobs) for s in part]
    Path(HERE / f"audit-{model.name}.json").write_text(json.dumps(segments))
    report(segments, len(jobs))


def report(segments, sentences):
    groups = defaultdict(list)
    for s in segments:
        groups[(s["class"], s["pos"])].append(s)
    print(f"{sentences} sentences, {len(segments)} segments. Δ = student - teacher. mel = timbre distance (dB).")
    print(f"{'class':7} {'pos':7} {'n':>4} {'mel':>5} {'Δframes':>7} {'Δdb':>5} {'Δvoiced':>7} {'Δslope':>6} {'Δflat':>6} {'Δhf':>5}")
    rows = []
    for (c, p), g in groups.items():
        h = [x for x in g if "mel" in x]
        if len(g) < 5:
            continue
        d = lambda k: np.nanmean([x["s_" + k] - x["t_" + k] for x in h]) if h else np.nan
        rows.append((np.mean([x["mel"] for x in h]) if h else np.nan, c, p, len(g),
                     np.mean([x["sframes"] - x["tframes"] for x in g]), d("db"), d("voiced"), d("slope"), d("flat"), d("hf")))
    for r in sorted(rows, key=lambda r: -np.nan_to_num(r[0])):
        print(f"{r[1]:7} {r[2]:7} {r[3]:4} {r[0]:5.1f} {r[4]:+7.1f} {r[5]:+5.1f} {r[6]:+7.2f} {r[7]:+6.2f} {r[8]:+6.3f} {r[9]:+5.1f}")
    worst = sorted((s for s in segments if "mel" in s and s["sframes"] >= 3), key=lambda s: -s["mel"])[:15]
    print("\nWorst segments (listen to these):")
    for s in worst:
        print(f"  {s['mel']:5.1f}  {s['class']:7} {s['pos']:7} '{s['sym']}' in \"{s['word']}\"  {s['id']}  frames s/t {s['sframes']}/{s['tframes']}")


if __name__ == "__main__":
    main()
