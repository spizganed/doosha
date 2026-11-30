"""Objective speech-quality battery: what a listener hears as noise, buzz, colour or damage, each system against the teacher.

Usage (quality venv): python quality.py DIR SYSTEM...   (DIR holds <i>-teacher.flac and <i>-SYSTEM.wav, 24 kHz, time-aligned)
Scores the teacher and every SYSTEM on all clips, prints one table (a row per measure, a column per source) and appends
one JSON line per system to quality.jsonl. Run it with `nice -n 19`; it uses 2 threads.
Env: QUALITY_WHISPER=tiny.en|base.en (default base.en), QUALITY_CLIPS=N (use only the first N clips, for tests).

Measures (a mean over clips; "ref" = needs the teacher clip, the teacher column is then blank):
  nisqa mos/noi/col/dis/loud   NISQA v2 (own weights): MOS, noisiness, coloration, discontinuity, loudness; 1 to 5
  dnsmos sig/bak/ovrl/p808     DNSMOS P.835 (polyfit scores) and P.808 MOS, 16 kHz
  ab ce/cu/pc/pq               Meta Audiobox Aesthetics: enjoyment, usefulness, complexity, quality; 1 to 10
  pesq wb, stoi                ref. PESQ wideband and STOI at 16 kHz
  mcd                          ref. mel cepstral distortion in dB (24 coefficients of the 80-band log-mel, frames within
                               40 dB of the teacher peak, no DTW)
  per rmse, vuv f1             ref. CARGAN-style: RMSE of the torchcrepe periodicity, and F1 of voiced/unvoiced decisions
  wer                          word error rate of faster-whisper against the text in compare/eval/texts.json (all sources)
  spk cos                      ref. cosine of Resemblyzer speaker embeddings
  f0 corr, f0 rmse cents       ref. on frames voiced in both clips
  f0 std st                    std of the pitch in semitones (liveliness of the intonation)
  energy corr                  ref. correlation of the 10 ms log-energy contour
  peak db, clip n, dc, click n, head/tail 50ms db, edge db, lufs, lufs spread   waveform hygiene
                               (click n: sample steps above 6 times the local step level, per clip)
Then: 8-band signed log-mel difference (system minus teacher, dB) in voiced, unvoiced and silence frames of the teacher,
the 10 worst 200 ms segments per system, a gap table (distance to the ideal value relative to the same distance of
`bigvgan`, if given) and the biggest surprises (far for our models, close for bigvgan).
"""
import json, os, re, sys, tempfile, time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
from scipy.ndimage import uniform_filter1d

os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "local" / "quality-models"
SR = 24000
NTHREADS = 2
BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4500), (4500, 6500), (6500, 9000), (9000, 12000)]
CLASSES = ["voiced", "unvoiced", "silence"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def load_clip(d, i, name):
    p = Path(d) / (f"{i}-teacher.flac" if name == "teacher" else f"{i}-{name}.wav")
    x, sr = sf.read(p, dtype="float32")
    assert sr == SR, (p, sr)
    return x if x.ndim == 1 else x.mean(1)


def to16(x):
    return resample_poly(x, 2, 3).astype(np.float32)


# ---------- per-signal features, computed once per clip and source ----------

def stub_torchaudio():
    """The venv torchaudio does not match torch (no wheel for it). torchcrepe imports it only to load files, which we do not use."""
    import types
    try:
        import torchaudio  # noqa
    except OSError:
        for k in [k for k in sys.modules if k.startswith("torchaudio")]:
            del sys.modules[k]
        m = types.ModuleType("torchaudio")
        m.functional = types.SimpleNamespace(resample=lambda w, orig_freq, new_freq: w)   # audiobox input is 16 kHz already
        sys.modules["torchaudio"] = m


def crepe(x16):
    """Pitch (Hz) and periodicity per 10 ms frame, torchcrepe tiny on CPU."""
    import torch
    stub_torchaudio()
    import torchcrepe
    f0, per = torchcrepe.predict(torch.from_numpy(x16)[None], 16000, hop_length=160, fmin=50, fmax=600, model="tiny",
                                 batch_size=256, device="cpu", return_periodicity=True)
    return f0[0].numpy(), per[0].numpy()


def mel_db(x, basis):
    n, h = 1024, 256
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n // 2)), n)[::h]
    P = np.abs(np.fft.rfft(fr * np.hanning(n), axis=1)) ** 2
    return 10 * np.log10(np.maximum(P @ basis.T, 1e-10))      # frames x mel bands


def energy_db(x, n=480, h=240):
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n // 2)), n)[::h]
    return 10 * np.log10(np.maximum((fr ** 2).mean(1), 1e-12))


def feats(x, basis):
    x16 = to16(x)
    f0, per = crepe(x16)
    return {"x": x, "x16": x16, "f0": f0, "per": per, "mel": mel_db(x, basis), "en": energy_db(x)}


# ---------- no-reference models ----------

class Nisqa:
    def __init__(self):
        sys.path.insert(0, str(MODELS / "nisqa-repo"))
        import torch
        torch.set_num_threads(NTHREADS)
        from nisqa.NISQA_model import nisqaModel
        self.cls = nisqaModel
        self.w = str(MODELS / "nisqa-repo" / "weights" / "nisqa.tar")

    def run(self, sigs):
        """sigs: list of 24 kHz arrays. Returns a list of dicts."""
        with tempfile.TemporaryDirectory() as td:
            for i, x in enumerate(sigs):
                sf.write(f"{td}/{i}.wav", x, SR)
            a = dict(mode="predict_dir", pretrained_model=self.w, data_dir=td, output_dir=None, csv_file=None,
                     csv_deg=None, num_workers=0, bs=1, ms_channel=None, tr_bs_val=1, tr_num_workers=0)
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                df = self.cls(a).predict()
        df["k"] = df["deg"].str.replace(".wav", "", regex=False).astype(int)
        df = df.sort_values("k")
        return [{"nisqa mos": r.mos_pred, "nisqa noi": r.noi_pred, "nisqa col": r.col_pred, "nisqa dis": r.dis_pred,
                 "nisqa loud": r.loud_pred} for r in df.itertuples()]


class Dnsmos:
    P = {"sig": [-0.08397278, 1.22083953, 0.0052439], "bak": [-0.13166888, 1.60915514, -0.39604546],
         "ovr": [-0.06766283, 1.11546468, 0.04602535]}

    def __init__(self):
        import onnxruntime as ort, librosa
        d = MODELS / "dns" / "DNSMOS" / "DNSMOS"
        o = ort.SessionOptions()
        o.intra_op_num_threads = NTHREADS
        o.inter_op_num_threads = 1
        self.a = ort.InferenceSession(str(d / "sig_bak_ovr.onnx"), o)
        self.b = ort.InferenceSession(str(d / "model_v8.onnx"), o)
        self.lib = librosa

    def mel(self, a):
        m = self.lib.feature.melspectrogram(y=a, sr=16000, n_fft=321, hop_length=160, n_mels=120)
        return ((self.lib.power_to_db(m, ref=np.max) + 40) / 40).T

    def run(self, x16):
        fs, L = 16000, int(9.01 * 16000)
        a = x16.astype(np.float64)
        while len(a) < L:
            a = np.append(a, a)
        out = {"sig": [], "bak": [], "ovr": [], "p808": []}
        for k in range(int(np.floor(len(a) / fs - 9.01)) + 1):
            s = a[k * fs: int((k + 9.01) * fs)]
            if len(s) < L:
                continue
            sig, bak, ovr = self.a.run(None, {"input_1": s.astype(np.float32)[None]})[0][0]
            out["p808"].append(self.b.run(None, {"input_1": self.mel(s[:-160]).astype(np.float32)[None]})[0][0][0])
            for n, v in (("sig", sig), ("bak", bak), ("ovr", ovr)):
                out[n].append(np.poly1d(self.P[n])(v))
        return {"dnsmos sig": np.mean(out["sig"]), "dnsmos bak": np.mean(out["bak"]), "dnsmos ovrl": np.mean(out["ovr"]),
                "dnsmos p808": np.mean(out["p808"])}


def norm_words(s):
    s = s.lower().replace("-", " ").replace("’", "'")
    return re.sub(r"[^a-z0-9' ]", " ", s).split()


def word_errors(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        p, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r != h))
    return d[-1]


class Whisper:
    def __init__(self):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(os.environ.get("QUALITY_WHISPER", "base.en"), device="cpu", compute_type="int8",
                              cpu_threads=NTHREADS)
        self.texts = json.load(open(ROOT / "compare" / "eval" / "texts.json"))

    def run(self, i, x16):
        segs, _ = self.m.transcribe(x16, language="en", beam_size=1, condition_on_previous_text=False)
        ref = norm_words(self.texts[i])
        return {"wer": word_errors(ref, norm_words(" ".join(s.text for s in segs))) / max(len(ref), 1)}


class Audiobox:
    """Meta Audiobox Aesthetics (CE, CU, PC, PQ); weights come from the HF hub on first use."""

    def __init__(self):
        import torch
        stub_torchaudio()
        from audiobox_aesthetics.infer import initialize_predictor
        self.torch = torch
        self.p = initialize_predictor()

    def run(self, x16):
        r = self.p.forward([{"path": self.torch.from_numpy(x16)[None], "sample_rate": 16000}])[0]
        return {"ab " + k.lower(): v for k, v in r.items()}


class Speaker:
    def __init__(self):
        from resemblyzer import VoiceEncoder
        self.enc = VoiceEncoder("cpu", verbose=False)

    def emb(self, x16):
        from resemblyzer import preprocess_wav
        return self.enc.embed_utterance(preprocess_wav(x16, source_sr=16000))


# ---------- hygiene ----------

def hygiene(x):
    import pyloudnorm
    d = np.diff(x.astype(np.float64))
    sd = np.sqrt(uniform_filter1d(d * d, 480) + 1e-12)
    hit = (np.abs(d) > 6 * sd) & (np.abs(d) > 2e-3)
    n50 = SR // 20
    db = lambda v: 20 * np.log10(max(float(v), 1e-6))
    try:
        lufs = pyloudnorm.Meter(SR).integrated_loudness(x.astype(np.float64))
    except Exception:
        lufs = np.nan
    return {"peak db": db(np.abs(x).max()), "clip n": float((np.abs(x) >= 0.999).sum()), "dc x1e-3": abs(float(x.mean())) * 1e3,
            "click n": float((hit[1:] & ~hit[:-1]).sum() + hit[0]), "head 50ms db": db(np.sqrt((x[:n50] ** 2).mean())),
            "tail 50ms db": db(np.sqrt((x[-n50:] ** 2).mean())), "edge db": db(max(abs(x[0]), abs(x[-1]))), "lufs": lufs}


def f0_std_st(f0, per):
    v = per > 0.5
    return float(np.std(12 * np.log2(f0[v] / 100))) if v.sum() > 10 else np.nan


# ---------- full reference ----------

def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 10 and a.std() > 0 and b.std() > 0 else np.nan


def dct_matrix(n, k):
    m = np.cos(np.pi / n * (np.arange(n) + 0.5)[None] * np.arange(1, k + 1)[:, None])
    return m * np.sqrt(2 / n)


def reference(T, Y, spk_t, spk_y):
    from pesq import pesq
    from pystoi import stoi
    n = min(len(T["x16"]), len(Y["x16"]))
    t16, y16 = T["x16"][:n], Y["x16"][:n]
    out = {"pesq wb": pesq(16000, t16, y16, "wb"), "stoi": stoi(t16, y16, 16000)}
    m = min(len(T["mel"]), len(Y["mel"]))
    top = T["mel"][:m].max()
    ln = lambda M: np.maximum(M[:m], top - 80) * (np.log(10) / 20)   # dB power to natural log of the magnitude, floor 80 dB under the peak
    sel = T["mel"][:m].max(1) > T["mel"][:m].max() - 40
    D = dct_matrix(T["mel"].shape[1], 24)
    c = (ln(T["mel"]) @ D.T)[sel] - (ln(Y["mel"]) @ D.T)[sel]
    out["mcd"] = float((10 / np.log(10)) * np.sqrt(2 * (c ** 2).sum(1)).mean())
    k = min(len(T["per"]), len(Y["per"]))
    pt, py = T["per"][:k], Y["per"][:k]
    out["per rmse"] = float(np.sqrt(((pt - py) ** 2).mean()))
    vt, vy = pt > 0.5, py > 0.5
    tp = (vt & vy).sum()
    out["vuv f1"] = float(2 * tp / max(vt.sum() + vy.sum(), 1))
    both = vt & vy
    ct, cy = 1200 * np.log2(T["f0"][:k][both]), 1200 * np.log2(Y["f0"][:k][both])
    out["f0 corr"] = corr(ct, cy)
    out["f0 rmse cents"] = float(np.sqrt(((ct - cy) ** 2).mean())) if both.sum() > 10 else np.nan
    e = min(len(T["en"]), len(Y["en"]))
    s = T["en"][:e] > T["en"][:e].max() - 50
    out["energy corr"] = corr(T["en"][:e][s], Y["en"][:e][s])
    out["spk cos"] = float(np.dot(spk_t, spk_y) / (np.linalg.norm(spk_t) * np.linalg.norm(spk_y)))
    return out


def classes(T):
    """Teacher frame class per mel frame: 0 voiced, 1 unvoiced speech, 2 silence."""
    m = len(T["mel"])
    idx = np.minimum(np.round(np.arange(m) * 256 / SR * 100).astype(int), len(T["per"]) - 1)
    loud = T["mel"].mean(1) > T["mel"].mean(1).max() - 35
    voiced = (T["per"][idx] > 0.5) & loud
    return np.where(voiced, 0, np.where(loud, 1, 2))


# ---------- driver ----------

NR = ["nisqa mos", "nisqa noi", "nisqa col", "nisqa dis", "nisqa loud", "dnsmos sig", "dnsmos bak", "dnsmos ovrl", "dnsmos p808",
      "ab ce", "ab cu", "ab pc", "ab pq", "wer", "f0 std st", "peak db", "clip n", "dc x1e-3", "click n", "head 50ms db", "tail 50ms db", "edge db", "lufs"]
FR = {"pesq wb": 4.64, "stoi": 1.0, "mcd": 0.0, "per rmse": 0.0, "vuv f1": 1.0, "f0 corr": 1.0, "f0 rmse cents": 0.0,
      "energy corr": 1.0, "spk cos": 1.0}
ORDER = NR[:13] + list(FR)[:9] + NR[13:]


def score(d, name, ids, models, teacher):
    """Per-clip measure dicts for one source; teacher = list of feats (None when scoring the teacher itself)."""
    t0 = time.time()
    sigs = [load_clip(d, i, name) for i in ids]
    F = [feats(x, models["basis"]) for x in sigs]
    log(f"  {name}: pitch done {time.time() - t0:.0f}s")
    rows = [dict() for _ in ids]
    for r, v in zip(rows, models["nisqa"].run(sigs)):
        r.update(v)
    log(f"  {name}: nisqa done {time.time() - t0:.0f}s")
    spk = []
    for k, i in enumerate(ids):
        f = F[k]
        rows[k].update(models["dns"].run(f["x16"]))
        rows[k].update(models["ab"].run(f["x16"]))
        rows[k].update(models["whisper"].run(i, f["x16"]))
        rows[k].update(hygiene(f["x"]))
        rows[k]["f0 std st"] = f0_std_st(f["f0"], f["per"])
        spk.append(models["spk"].emb(f["x16"]))
    log(f"  {name}: dns, whisper, speaker done {time.time() - t0:.0f}s")
    bands = np.full((3, len(BANDS)), 0.0)
    cnt = np.zeros(3)
    worst = []
    if teacher is not None:
        T, spk_t = teacher
        mf = models["mel_freq"]
        for k, i in enumerate(ids):
            rows[k].update(reference(T[k], F[k], spk_t[k], spk[k]))
            m = min(len(T[k]["mel"]), len(F[k]["mel"]))
            D = F[k]["mel"][:m] - T[k]["mel"][:m]
            cl = classes(T[k])[:m]
            for c in range(3):
                for b, (lo, hi) in enumerate(BANDS):
                    sel = (mf >= lo) & (mf < hi)
                    if (cl == c).any():
                        bands[c, b] += D[cl == c][:, sel].mean() * (cl == c).sum()
                cnt[c] += (cl == c).sum()
            w = 19                                                # 200 ms at hop 256 / 24 kHz
            for s in range(0, max(m - w, 1), 9):
                seg = D[s:s + w]
                worst.append((float(np.abs(seg).mean()), i, s * 256 / SR, seg.mean(0)))
    bands = bands / np.maximum(cnt, 1)[:, None]
    return rows, F, spk, bands, worst, time.time() - t0


def pick_worst(worst, mf):
    out, taken = [], {}
    for v, i, t, prof in sorted(worst, key=lambda w: -w[0]):
        if any(abs(t - u) < 0.2 for u in taken.get(i, [])):
            continue
        taken.setdefault(i, []).append(t)
        bd = []
        for nm, (lo, hi) in (("low", (0, 1000)), ("mid", (1000, 4000)), ("high", (4000, 12000))):
            sel = (mf >= lo) & (mf < hi)
            bd.append((nm, float(prof[sel].mean())))
        nm, sg = max(bd, key=lambda b: abs(b[1]))
        out.append({"clip": i, "t": round(t, 2), "mean_abs_db": round(v, 1), "band": nm, "diff_db": round(sg, 1)})
        if len(out) == 10:
            break
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    d, systems = sys.argv[1], sys.argv[2:]
    import torch, librosa
    torch.set_num_threads(NTHREADS)
    n = int(os.environ.get("QUALITY_CLIPS", 60))
    ids = list(range(n))
    basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=80, fmax=12000)
    models = {"basis": basis, "mel_freq": librosa.mel_frequencies(82, fmin=0, fmax=12000)[1:-1]}
    models["nisqa"], models["dns"], models["whisper"], models["spk"] = Nisqa(), Dnsmos(), Whisper(), Speaker()
    models["ab"] = Audiobox()
    res = {}
    log("teacher")
    rows, T, spk_t, _, _, dt = score(d, "teacher", ids, models, None)
    res["teacher"] = {"rows": rows, "time": dt}
    for s in systems:
        log(s)
        rows, _, _, bands, worst, dt = score(d, s, ids, models, (T, spk_t))
        res[s] = {"rows": rows, "time": dt, "bands": bands, "worst": pick_worst(worst, models["mel_freq"])}
        log(f"  {s}: {dt:.0f} s")
    names = ["teacher"] + systems
    mean = {s: {k: float(np.nanmean([r[k] for r in res[s]["rows"]])) for k in res[s]["rows"][0]} for s in names}
    for s in names:
        mean[s]["lufs spread"] = float(np.nanstd([r["lufs"] for r in res[s]["rows"]]))
    rowsn = ORDER + ["lufs spread"]
    w = 15
    print(f"{'measure':24s}" + "".join(f"{s[:w - 1]:>{w}s}" for s in names))
    for k in rowsn:
        cells = []
        for s in names:
            v = mean[s].get(k)
            cells.append(f"{'-':>{w}s}" if v is None or (s == "teacher" and k in FR) else f"{v:{w}.3f}")
        print(f"{k:24s}" + "".join(cells))
    print(f"{'time per source, s':24s}" + "".join(f"{res[s]['time']:{w}.0f}" for s in names))

    # gaps relative to bigvgan
    ideal = {k: mean["teacher"].get(k) for k in rowsn}
    ideal.update(FR)
    ideal["lufs spread"] = mean["teacher"]["lufs spread"]
    ref = "bigvgan" if "bigvgan" in systems else None
    gaps = {}
    if ref:
        scale = {k: (np.nanstd([r[k] for r in res[ref]["rows"]]) if k in FR else np.nanstd([r[k] for r in res["teacher"]["rows"]])) if k != "lufs spread" else 1.0 for k in rowsn}
        for k in rowsn:
            g0 = abs(mean[ref][k] - ideal[k])
            floor = max(0.1 * scale[k], 1e-6)
            for s in systems:
                if s != ref:
                    gaps.setdefault(k, {})[s] = abs(mean[s][k] - ideal[k]) / max(g0, floor)
        print("\ngap to ideal (teacher value, or perfect for ref. measures) relative to bigvgan's gap; floor 0.1 clip-std")
        print(f"{'measure':24s}" + "".join(f"{s[:w - 1]:>{w}s}" for s in systems if s != ref))
        for k in rowsn:
            print(f"{k:24s}" + "".join(f"{gaps[k][s]:{w}.1f}" for s in systems if s != ref))
        sc = sorted(((np.median(list(g.values())), k) for k, g in gaps.items()), reverse=True)
        print("\nbiggest surprises (median ratio over our systems):")
        for v, k in sc[:8]:
            print(f"  {k:22s} x{v:5.1f}   bigvgan {mean[ref][k]:.3f}  teacher {ideal[k]:.3f}  " +
                  "  ".join(f"{s} {mean[s][k]:.3f}" for s in systems if s != ref))

    # band differences
    print("\nsigned log-mel difference, system minus teacher, dB (teacher frame class x band)")
    print(f"{'class band':24s}" + "".join(f"{s[:w - 1]:>{w}s}" for s in systems))
    for c in range(3):
        for b, (lo, hi) in enumerate(BANDS):
            print(f"{CLASSES[c] + ' ' + str(lo // 100 / 10) + '-' + str(hi // 100 / 10) + 'k':24s}" +
                  "".join(f"{res[s]['bands'][c, b]:{w}.1f}" for s in systems))
    print("\nworst 200 ms segments (clip, start s, mean |diff| dB, band, signed diff dB)")
    for s in systems:
        print(f"{s}: " + "; ".join(f"{x['clip']}@{x['t']} {x['mean_abs_db']} {x['band']}{x['diff_db']:+}" for x in res[s]["worst"]))

    with open(HERE / "quality.jsonl", "a") as fh:
        for s in systems:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "dir": d, "system": s, "clips": n,
                                 "seconds": round(res[s]["time"]), "measures": mean[s], "teacher": mean["teacher"],
                                 "bands": {CLASSES[c]: res[s]["bands"][c].round(2).tolist() for c in range(3)},
                                 "worst": res[s]["worst"]}) + "\n")


if __name__ == "__main__":
    main()
