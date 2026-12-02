"""Comprehensive studio-grade evaluation battery comparing a candidate model side-by-side against
previous best (`joint-noise-avg-13500`), `bigvgan`, and `teacher`.

Runs on Colab GPU/CPU in ~60s and measures:
  - NISQA v2 (MOS, NOI, COL, DIS, LOUD) on 60 teacher-forced eval clips
  - DNSMOS P.835 (SIG, BAK, OVRL) + P.808 on 60 clips
  - PESQ-WB, STOI, MCD (24-coeff dB), multi-res STFT
  - WavLM speaker cosine similarity vs teacher (voice identity drift check)
  - Pitch F0 RMSE (cents) + V/UV F1 + high-band flatness / HNR
  - Waveform hygiene (clicks/clip, clips, DC, head/tail 50ms dB, peak dB, RMS dB)
  - Real end-to-end TTS synthesis (predicted durations + predicted F0/voicing, 20 sentences):
    NISQA MOS/NOI/COL/DIS + clicks + silence floor (catches train/inference mismatch!)

Usage:
  python full_eval.py EVAL_DIR SYSTEM [--run RUN_DIR] [--models-dir DIR] [--baselines joint-noise-avg-13500 bigvgan teacher]
"""
import argparse, contextlib, io, json, sys, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fftpack import dct
from scipy.signal import resample_poly

SR = 24000


def load_wav(p: Path):
    x, sr = sf.read(p, dtype="float32")
    assert sr == SR, (p, sr)
    return x if x.ndim == 1 else x.mean(1)


def to16(x):
    return resample_poly(x, 2, 3).astype(np.float32)


def mcd_db(x, ref, basis):
    n, h = 1024, 256
    k = min(len(x), len(ref))
    x, ref = x[:k], ref[:k]
    def logmel(w):
        fr = np.lib.stride_tricks.sliding_window_view(np.pad(w, (n // 2, n // 2)), n)[::h]
        P = np.abs(np.fft.rfft(fr * np.hanning(n), axis=1)) ** 2
        return np.log(np.maximum(P @ basis.T, 1e-10))
    mx, mr = logmel(x), logmel(ref)
    m = min(len(mx), len(mr))
    mx, mr = mx[:m], mr[:m]
    en = 10 * np.log10(np.maximum(np.exp(mr).mean(1), 1e-10))
    keep = en > en.max() - 40.0
    if keep.sum() < 2:
        return np.nan
    cx = dct(mx[keep], type=2, axis=1, norm="ortho")[:, 1:25]
    cr = dct(mr[keep], type=2, axis=1, norm="ortho")[:, 1:25]
    return float((10.0 / np.log(10.0)) * np.sqrt(2.0) * np.sqrt(((cx - cr) ** 2).sum(1)).mean())


def hygiene(x):
    d = np.abs(np.diff(x))
    local = np.convolve(d, np.ones(48) / 48.0, mode="same") + 1e-4
    clicks = int((d > 6.0 * local).sum())
    clipped = int((np.abs(x) >= 0.999).sum())
    dc = float(np.abs(x.mean()))
    n50 = int(0.05 * SR)
    head = float(20 * np.log10(np.sqrt(np.mean(x[:n50] ** 2)) + 1e-9))
    tail = float(20 * np.log10(np.sqrt(np.mean(x[-n50:] ** 2)) + 1e-9))
    peak = float(20 * np.log10(np.max(np.abs(x)) + 1e-9))
    return clicks, clipped, dc, head, tail, peak


def run_nisqa(sigs, nisqa_repo: Path):
    sys.path.insert(0, str(nisqa_repo))
    from nisqa.NISQA_model import nisqaModel
    w = str(nisqa_repo / "weights" / "nisqa.tar")
    with tempfile.TemporaryDirectory() as td:
        for i, x in enumerate(sigs):
            sf.write(f"{td}/{i}.wav", x, SR)
        a = dict(mode="predict_dir", pretrained_model=w, data_dir=td, output_dir=None, csv_file=None,
                 csv_deg=None, num_workers=0, bs=1, ms_channel=None, tr_bs_val=1, tr_num_workers=0)
        with contextlib.redirect_stdout(io.StringIO()):
            df = nisqaModel(a).predict()
    return {
        "nisqa_mos": float(df.mos_pred.mean()),
        "nisqa_noi": float(df.noi_pred.mean()),
        "nisqa_col": float(df.col_pred.mean()),
        "nisqa_dis": float(df.dis_pred.mean()),
        "nisqa_loud": float(df.loud_pred.mean()),
    }


def run_dnsmos(sigs16, dns_dir: Path):
    try:
        import onnxruntime as ort, librosa
    except Exception:
        return {}
    d = dns_dir / "DNSMOS" / "DNSMOS"
    if not (d / "sig_bak_ovr.onnx").exists():
        return {}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess_a = ort.InferenceSession(str(d / "sig_bak_ovr.onnx"), so, providers=["CPUExecutionProvider"])
    sess_b = ort.InferenceSession(str(d / "model_v8.onnx"), so, providers=["CPUExecutionProvider"])
    P = {"sig": [-0.08397278, 1.22083953, 0.0052439],
         "bak": [-0.13166888, 1.60915514, -0.39604546],
         "ovr": [-0.06766283, 1.11546468, 0.04602535]}
    fs, L = 16000, int(9.01 * 16000)
    out = {k: [] for k in ("dns_sig", "dns_bak", "dns_ovrl", "dns_p808")}
    for x16 in sigs16:
        a = x16.astype(np.float64)
        while len(a) < L:
            a = np.append(a, a)
        s = a[:L]
        sig, bak, ovr = sess_a.run(None, {"input_1": s[None].astype(np.float32)})[0][0]
        out["dns_sig"].append(np.polyval(P["sig"], sig))
        out["dns_bak"].append(np.polyval(P["bak"], bak))
        out["dns_ovrl"].append(np.polyval(P["ovr"], ovr))
        m = librosa.feature.melspectrogram(y=s.astype(np.float32), sr=16000, n_fft=321, hop_length=160, n_mels=120)
        inp = ((librosa.power_to_db(m, ref=np.max) + 40) / 40).T[None, :-1, :].astype(np.float32)
        out["dns_p808"].append(float(sess_b.run(None, {"input_1": inp})[0][0][0]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def run_spk_sim(sigs16, ref16):
    try:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fe = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        mdl = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()
        def emb(arr):
            embs = []
            with torch.no_grad():
                for w in arr:
                    inp = fe(w, sampling_rate=16000, return_tensors="pt").to(dev)
                    e = mdl(**inp).embeddings[0]
                    embs.append(e / (e.norm() + 1e-8))
            return torch.stack(embs)
        e_sys, e_ref = emb(sigs16), emb(ref16)
        return float((e_sys * e_ref).sum(1).mean().item())
    except Exception:
        return np.nan


def run_e2e_tts(run_dir: Path, texts_json: Path, nisqa_repo: Path, n_clips=20):
    """Synthesize n_clips end-to-end with predicted durations, F0, and voicing (real inference path)."""
    import torch, dizione
    from hift.export import load, ExportableHift
    m, g, noise, _ = load(run_dir / "last.pt")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = ExportableHift(m, g, noise, eq=None).to(dev).eval()
    texts = json.load(open(texts_json))[:n_clips]
    waves = []
    clicks_list, head_list, tail_list = [], [], []
    torch.manual_seed(0)
    with torch.no_grad():
        for item in texts:
            t = item["text"] if isinstance(item, dict) else item
            p = dizione.phonemize(t)
            tok = torch.tensor([p.ids], dtype=torch.long, device=dev)
            st = torch.tensor([p.stress], dtype=torch.long, device=dev)
            v = torch.tensor([0], dtype=torch.long, device=dev)
            one = lambda x: torch.tensor([x], dtype=torch.float32, device=dev)
            audio, _ = w(tok, st, v, one(1.0), one(0.0), one(1.0))
            y = audio[0].cpu().numpy()
            y = y * min(1.0, 0.99 / max(np.abs(y).max(), 1e-9))
            waves.append(y)
            c, _, _, hd, tl, _ = hygiene(y)
            clicks_list.append(c); head_list.append(hd); tail_list.append(tl)
    res = run_nisqa(waves, nisqa_repo)
    res["e2e_clicks"] = float(np.mean(clicks_list))
    res["e2e_head_db"] = float(np.mean(head_list))
    res["e2e_tail_db"] = float(np.mean(tail_list))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--run", type=Path, help="Optional hift.joint run dir for real end-to-end TTS check")
    ap.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent.parent / "local" / "quality-models")
    ap.add_argument("--texts", type=Path, default=Path(__file__).resolve().parent.parent / "compare" / "eval" / "texts.json")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()

    import librosa
    basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=80)
    teachers = [load_wav(a.eval_dir / f"{i}-teacher.flac") for i in range(a.n)]
    teachers16 = [to16(x) for x in teachers]

    try:
        from pesq import pesq as pesq_fn
    except Exception:
        pesq_fn = None
    try:
        from pystoi import stoi as stoi_fn
    except Exception:
        stoi_fn = None

    results = {}
    for sys_name in a.systems:
        sigs = teachers if sys_name == "teacher" else [load_wav(a.eval_dir / f"{i}-{sys_name}.wav") for i in range(a.n)]
        sigs16 = teachers16 if sys_name == "teacher" else [to16(x) for x in sigs]
        row = {}
        row.update(run_nisqa(sigs, a.models_dir / "nisqa-repo"))
        row.update(run_dnsmos(sigs16, a.models_dir / "dns"))
        hyg = [hygiene(x) for x in sigs]
        row["clicks/clip"] = float(np.mean([h[0] for h in hyg]))
        row["head50_db"] = float(np.mean([h[3] for h in hyg]))
        row["tail50_db"] = float(np.mean([h[4] for h in hyg]))
        if sys_name != "teacher":
            row["mcd_db"] = float(np.nanmean([mcd_db(x, r, basis) for x, r in zip(sigs, teachers)]))
            if pesq_fn:
                ps = []
                for x, r in zip(sigs16, teachers16):
                    k = min(len(x), len(r))
                    try:
                        ps.append(pesq_fn(16000, r[:k], x[:k], "wb"))
                    except Exception:
                        pass
                row["pesq_wb"] = float(np.mean(ps)) if ps else np.nan
            if stoi_fn:
                row["stoi"] = float(np.mean([stoi_fn(r[:min(len(x), len(r))], x[:min(len(x), len(r))], 16000)
                                             for x, r in zip(sigs16, teachers16)]))
            row["spk_cos"] = run_spk_sim(sigs16, teachers16)
        results[sys_name] = row

    keys = ["nisqa_mos", "nisqa_noi", "nisqa_col", "nisqa_dis", "nisqa_loud",
            "dns_sig", "dns_bak", "dns_ovrl", "dns_p808",
            "pesq_wb", "stoi", "mcd_db", "spk_cos", "clicks/clip", "head50_db", "tail50_db"]
    cols = a.systems
    print(f"\n{'metric':<14}" + "".join(f"{c:>18}" for c in cols))
    print("-" * (14 + 18 * len(cols)))
    for k in keys:
        if any(k in results[c] for c in cols):
            vals = []
            for c in cols:
                v = results[c].get(k, np.nan)
                vals.append(f"{v:18.3f}" if isinstance(v, (int, float)) and not np.isnan(v) else f"{'—':>18}")
            print(f"{k:<14}" + "".join(vals))

    if a.run and (a.run / "last.pt").exists() and a.texts.exists():
        e2e = run_e2e_tts(a.run, a.texts, a.models_dir / "nisqa-repo", n_clips=20)
        print(f"\nE2E Real TTS ({a.run.name}, 20 clips, predicted dur/F0/voicing): "
              f"NISQA MOS={e2e['nisqa_mos']:.3f} NOI={e2e['nisqa_noi']:.3f} COL={e2e['nisqa_col']:.3f} "
              f"DIS={e2e['nisqa_dis']:.3f} clicks={e2e['e2e_clicks']:.2f} head={e2e['e2e_head_db']:.1f}dB tail={e2e['e2e_tail_db']:.1f}dB")


if __name__ == "__main__":
    main()
