"""Validation losses of decoder checkpoints on held-out clips (full length, no cropping).

usage: eval_decoder48.py ENC_DIR HOLDOUT_TXT CKPT [CKPT ...]   (CKPT "mimi" = stock Pocket 18m Mimi decoder, 24 kHz)
HOLDOUT_TXT lines: id <TAB> category [<TAB> text]. Scores are printed for all clips and per category.
Prints one line per checkpoint: spectral convergence, log-magnitude, mel, phase, >12 kHz log-mag L1,\nhop-rate buzz vs the target (dB; 0 = as clean as the target), F0 error (median |cents| over frames voiced in
both, pYIN), voiced/unvoiced mismatch rate, wideband PESQ (16 kHz), and flutter (4-25 Hz level error in steady
voiced parts, dB RMS; heard as wobble). Scores of each clip go to
CKPT.clips.json, same order, plus flutter over frames picked from the target. Needs librosa and pesq.
"""
import json, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from decoder48 import FRAME, Decoder48, Mel, _log, _stft, mrstft_loss, phase_loss


def hf_logmag(y, t):  # log-magnitude L1 above 12 kHz at n_fft 2048 (bins 512+ of 1025 at 48 kHz)
    Y, T = _stft(y, 2048, 480, 1920).abs()[:, 512:], _stft(t, 2048, 480, 1920).abs()[:, 512:]
    return torch.nn.functional.l1_loss(_log(Y), _log(T))


def buzz_db(y, t, sr=48000):
    """Hop-rate buzz: how much stronger the 100 Hz and 200 Hz modulation of the 2-4 kHz envelope is than in
    the target (dB, averaged). The 'robot' sound of incoherent iSTFT phase shows up here (v1: +6-11 dB)."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    sos = butter(4, [2000, 4000], "bandpass", fs=sr, output="sos")
    def peaks(x):
        e = np.abs(hilbert(sosfiltfilt(sos, x)))[:: sr // 2000]; e = e - e.mean()
        P = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2; f = np.fft.rfftfreq(len(e), 1 / 2000)
        return np.array([10 * np.log10(P[(f > c - 3) & (f < c + 3)].max() / np.median(P[(f > c - 40) & (f < c + 40)])) for c in (100, 200)])
    return peaks(y) - peaks(t)  # [100 Hz, 200 Hz]; 100 Hz is pure artifact, 200 Hz mixes with a ~200 Hz voice pitch


def pitch_pesq(y, t):
    """F0 median |cents|, V/UV error rate, PESQ-wb; y, t: 48 kHz numpy."""
    import librosa
    from pesq import pesq
    from scipy.signal import resample_poly
    y16, t16 = resample_poly(y, 1, 3).astype(np.float32), resample_poly(t, 1, 3).astype(np.float32)
    f0 = lambda x: librosa.pyin(x, fmin=70, fmax=450, sr=16000, frame_length=1024, hop_length=160)[:2]
    (fy, vy), (ft, vt) = f0(y16), f0(t16)
    both = vy & vt
    cents = np.median(np.abs(1200 * np.log2(fy[both] / ft[both]))) if both.any() else np.nan
    return cents, float(np.mean(vy != vt)), pesq(16000, t16, y16, "wb")


def flutter_db(y, t, sr=48000, by_target=False):
    """RMS of the 4-25 Hz part of the level difference (dB) to the target, over voiced frames with steady pitch.
    by_target: pick the frames from the target, so that every checkpoint is judged on the same ones."""
    import librosa
    from scipy.signal import butter, resample_poly, sosfiltfilt
    band, slow, w = butter(4, [80, 8000], "bandpass", fs=sr, output="sos"), butter(2, [4, 25], "bandpass", fs=200, output="sos"), np.hanning(960)
    env = lambda x: 10 * np.log10(np.convolve(sosfiltfilt(band, x) ** 2, w / w.sum(), "same")[120::240] + 1e-9)  # 5 ms hop
    ey, et = env(y), env(t)
    m, em = (t, et) if by_target else (y, ey)
    f0 = librosa.yin(resample_poly(m, 1, 3).astype(np.float32), fmin=120, fmax=450, sr=16000, frame_length=640, hop_length=80)[: len(ey)]
    ok = (em > em.max() - 25) & (np.abs(np.gradient(1200 * np.log2(f0))) < 40)
    ok = np.convolve(ok, np.ones(21), "same") >= 21  # steady for 100 ms
    return float(np.sqrt(np.mean(sosfiltfilt(slow, ey - et)[ok] ** 2))) if ok.any() else np.nan


class MimiRef:
    """Stock Mimi decoder (english_18m_2026-10) as a baseline: 5 ms fade-in, resampled 24 -> 48 kHz."""

    def __init__(self):
        import pocket_tts.models.tts_model as T
        self.T, self.mimi = T, T.TTSModel.load_model(language="english_18m_2026-10").mimi.eval()

    def __call__(self, z):
        from scipy.signal import resample_poly
        y = self.mimi.decode_from_latent(z, self.T.init_states(self.mimi, batch_size=1, sequence_length=10000))[0, 0].numpy()
        y[:120] *= np.linspace(0, 1, 120)
        y = torch.from_numpy(resample_poly(y, 2, 1)[: z.shape[1] * FRAME].astype(np.float32))[None]
        win = torch.nn.functional.pad(torch.hann_window(1920), (64, 64))
        return y, torch.angle(torch.stft(y, 2048, 480, 2048, window=win, center=True, return_complex=True))


def main(enc, holdout, *ckpts):
    z_all = np.memmap(f"{enc}/latents.f16", np.float16, "r").reshape(-1, 32)
    a_all = np.memmap(f"{enc}/audio.i16", np.int16, "r")
    idx = {r["id"]: r for r in map(json.loads, open(f"{enc}/index.jsonl"))}
    rows = [l.rstrip("\n").split("\t") for l in open(holdout) if l.strip()]
    clips = [(idx[r[0]], r[1] if len(r) > 1 else "all") for r in rows]
    mel = Mel()
    for ck in ckpts:
        if ck == "mimi":
            m = MimiRef()
        else:
            c = torch.load(ck, map_location="cpu"); m = Decoder48(**c.get("cfg", {})); m.load_state_dict(c["model"]); m.eval()
        per, clip = {}, {}
        with torch.no_grad():
            for r, cat in clips:
                z = torch.from_numpy(np.array(z_all[r["f_off"]: r["f_off"] + r["frames"]], np.float32))[None]
                t = torch.from_numpy(a_all[r["a_off"]: r["a_off"] + r["frames"] * FRAME] / 32767.0).float()[None]
                y, ph = m(z)
                sc, lm = mrstft_loss(y, t)
                b100, b200 = buzz_db(y[0].numpy(), t[0].numpy())
                cents, vuv, pq = pitch_pesq(y[0].numpy(), t[0].numpy())
                per.setdefault(cat, []).append([float(sc), float(lm), float(torch.nn.functional.l1_loss(mel(y), mel(t))),
                                                float(phase_loss(ph, t)), float(hf_logmag(y, t)), b100, b200, cents, vuv, pq,
                                                flutter_db(y[0].numpy(), t[0].numpy())])
                clip[r["id"]] = [float(x) for x in per[cat][-1]] + [flutter_db(y[0].numpy(), t[0].numpy(), by_target=True)]
        if ck != "mimi":
            json.dump(clip, open(ck + ".clips.json", "w"))
        groups = {"ALL": [v for vs in per.values() for v in vs], **per}
        for g, vs in groups.items():
            a = np.nanmean(vs, 0)
            print(f"{os.path.basename(ck):16s} {g:9s} sc {a[0]:.4f} logmag {a[1]:.4f} mel {a[2]:.4f} phase {a[3]:.4f} "
                  f"hf>12k {a[4]:.4f} buzz100 {a[5]:+.1f}dB buzz200 {a[6]:+.1f}dB "
                  f"f0 {a[7]:.1f}c vuv {a[8]:.3f} pesq {a[9]:.2f} flutter {a[10]:.2f}dB", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
