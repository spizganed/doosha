"""Score student samples against the teacher clips.

Usage: python score.py OUT.json DIR
DIR has <i>-teacher.flac (or .wav) and <i>-<name>.wav for each test sentence i.
texts.txt in DIR has one sentence for each i.
Prints one line for each <name> and writes all numbers to OUT.json.
Everything runs on the CPU.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import json, re, sys, time
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 24000
BANDS = [(0, 150), (150, 300), (300, 800), (800, 2000), (2000, 5000), (5000, 12000)]
torch.set_num_threads(4)


def load(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def norm_words(t):
    t = t.lower().replace("-", " ")
    return re.sub(r"[^a-z0-9' ]", " ", t).split()


def wer(ref, hyp):
    r, h = norm_words(ref), norm_words(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def frames(y):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2
    rms_db = 10 * np.log10(S.sum(0) + 1e-10)
    return S, rms_db


def cpp(y, f0, voiced):
    # Cepstral peak prominence (dB) on voiced frames, quefrency of 60 to 500 Hz.
    n = 2048
    fr = librosa.util.frame(np.pad(y, n // 2), frame_length=n, hop_length=256)
    fr = fr * np.hanning(n)[:, None]
    logS = 20 * np.log10(np.abs(np.fft.rfft(fr, axis=0)) + 1e-9)
    cep = np.fft.irfft(logS, axis=0)[: n // 2]
    q = np.arange(n // 2) / SR
    lo, hi = int(SR / 500), int(SR / 60)
    vals = []
    m = min(cep.shape[1], len(voiced))
    for t in range(m):
        if not voiced[t]:
            continue
        c = cep[lo:hi, t]
        k = np.argmax(c)
        a, b = np.polyfit(q[lo:hi], c, 1)
        vals.append(c[k] - (a * q[lo + k] + b))
    return float(np.mean(vals)) if vals else 0.0


def analyse(y):
    S, rms_db = frames(y)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    speech = rms_db > rms_db.max() - 45
    f0, voiced, _ = librosa.pyin(y, fmin=70, fmax=600, sr=SR, frame_length=1024, hop_length=256)
    voiced = voiced & speech[: len(voiced)]
    tot = S[:, speech].sum()
    bands = [10 * np.log10(S[(freqs >= a) & (freqs < b)][:, speech].sum() / tot + 1e-12) for a, b in BANDS]
    sp = np.where(speech)[0]
    lvl = rms_db[sp]
    loud, quiet = sp[lvl >= np.quantile(lvl, 0.7)], sp[lvl <= np.quantile(lvl, 0.3)]
    hf = freqs >= 5000
    hf_ratio = lambda idx: float(S[hf][:, idx].sum() / (S[:, idx].sum() + 1e-12))
    # Spectral flatness at 1 to 5 kHz in loud frames: higher = noisier (rough).
    mid = (freqs >= 1000) & (freqs < 5000)
    Sm = S[mid][:, loud] + 1e-12
    flat = float(np.mean(np.exp(np.log(Sm).mean(0)) / Sm.mean(0)))
    fv = f0[voiced]
    semis = 12 * np.log2(fv / np.median(fv)) if len(fv) else np.zeros(1)
    trimmed, _ = librosa.effects.trim(y, top_db=40)
    # Kurtosis above 6 kHz on the louder half of 20 ms frames: speech pulses there
    # with the voice (high), steady hiss is near 3.
    import scipy.signal as ss
    hp = ss.sosfilt(ss.butter(8, 6000, "highpass", fs=SR, output="sos"), y)
    fr = librosa.util.frame(hp, frame_length=480, hop_length=240)
    rms = np.sqrt((fr ** 2).mean(0)) + 1e-9
    act = rms > np.percentile(rms, 50)
    hf_kurt = float(np.mean((fr[:, act] ** 4).mean(0) / rms[act] ** 4))
    # Fine detail above 2 kHz: mean absolute frame-to-frame change of the log mel
    # (the texture that point-wise losses smooth away). Compared with the teacher below.
    mel = np.log(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=80) + 1e-5)
    centres = librosa.mel_frequencies(n_mels=82, fmax=SR / 2)[1:-1]
    m = min(mel.shape[1], len(speech))
    pairs = speech[1:m] & speech[:m - 1]
    detail = float(np.abs(np.diff(mel[centres >= 2000, :m], axis=1))[:, pairs].mean())
    return dict(
        cpp=cpp(y, f0, voiced),
        bands=[float(b) for b in bands],
        hf_quiet=hf_ratio(quiet), hf_loud=hf_ratio(loud), flat_loud=flat,
        f0_med=float(np.median(fv)) if len(fv) else 0.0,
        f0_range=float(np.percentile(semis, 95) - np.percentile(semis, 5)),
        voiced=float(voiced.mean()),
        dur=len(trimmed) / SR, hf_kurt=hf_kurt, detail=detail,
    )


def mcd(a, b):
    # Mean MFCC distance after DTW, coefficients 1 to 24 (librosa scale, lower = closer).
    ma = librosa.feature.mfcc(y=a, sr=SR, n_mfcc=25, n_fft=1024, hop_length=256)[1:]
    mb = librosa.feature.mfcc(y=b, sr=SR, n_mfcc=25, n_fft=1024, hop_length=256)[1:]
    D, wp = librosa.sequence.dtw(ma, mb, metric="euclidean")
    d = np.array([np.linalg.norm(ma[:, i] - mb[:, j]) for i, j in wp])
    return float(d.mean())


def main():
    out, d = Path(sys.argv[1]), Path(sys.argv[2])
    texts = (d / "texts.txt").read_text().splitlines()
    files = defaultdict(dict)
    for p in sorted(d.iterdir()):
        m = re.match(r"(\d+)-(.+)\.(wav|flac)$", p.name)
        if m:
            files[m.group(2)][int(m.group(1))] = p
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    from transformers import AutoFeatureExtractor, WavLMForXVector
    sv_features = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()

    def embed(y16):
        with torch.no_grad():
            e = sv_model(**sv_features(y16, sampling_rate=16000, return_tensors="pt")).embeddings[0]
        return torch.nn.functional.normalize(e, dim=-1)
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device="cpu")
    teacher = {i: load(p) for i, p in files["teacher"].items()}
    teacher_embedding = {i: embed(librosa.resample(y, orig_sr=SR, target_sr=16000)) for i, y in teacher.items()}
    res = {}
    for name, items in files.items():
        rows = []
        for i, p in sorted(items.items()):
            y = load(p)
            r = analyse(y)
            y16 = librosa.resample(y, orig_sr=SR, target_sr=16000)
            r["utmos"] = float(utmos(torch.from_numpy(y16)[None], 16000).item())
            r["hyp"] = asr(y16.copy())["text"].strip()
            r["wer"] = wer(texts[i], r["hyp"])
            r["mcd"] = mcd(y, teacher[i])
            # Speaker similarity: cosine of WavLM x-vectors against the teacher clip of the same sentence.
            r["spk"] = float(embed(y16) @ teacher_embedding[i])
            rows.append(r)
            print(f"{name} {i} done {time.strftime('%T')}", file=sys.stderr, flush=True)
        res[name] = rows
    t = {k: np.mean([r[k] for r in res["teacher"]], 0) for k in res["teacher"][0] if k != "hyp"}
    summary = {}
    for name, rows in res.items():
        s = {k: np.mean([r[k] for r in rows], 0) for k in rows[0] if k != "hyp"}
        summary[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in s.items()}
        db = s["bands"] - t["bands"]
        print(f"{name:14s} utmos {s['utmos']:.2f} wer {100*s['wer']:.1f}% cpp {s['cpp']:.2f} mcd {s['mcd']:.2f} "
              f"bandsΔ {' '.join(f'{x:+.1f}' for x in db)} hfq {100*s['hf_quiet']:.1f}% hfl {100*s['hf_loud']:.1f}% "
              f"flat {s['flat_loud']:.3f} kurt {s['hf_kurt']:.2f} detail {s['detail'] / t['detail']:.2f} spk {s['spk']:.3f} f0 {s['f0_med']:.0f}Hz rng {s['f0_range']:.1f}st dur {s['dur']:.2f}s")
    out.write_text(json.dumps({"summary": summary, "per_clip": res}, indent=1))


if __name__ == "__main__":
    main()
