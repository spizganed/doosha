"""Recording-quality checks for speaker mining: DNSMOS (noise/buzz) and close-mic harshness.

DNSMOS P.835 (Microsoft DNS Challenge, CC-BY 4.0): local/models/sig_bak_ovr.onnx
  https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
"""
import os
import numpy as np

MODEL = os.path.join(os.path.dirname(__file__), "..", "local", "models", "sig_bak_ovr.onnx")
_sess = None


def dnsmos(x16):
    """x16: mono float32 at 16 kHz. Returns (SIG, BAK, OVRL) on the 1-5 scale, averaged over 9 s windows."""
    global _sess
    if _sess is None:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.log_severity_level = 3
        _sess = ort.InferenceSession(MODEL, o)
    n = int(9.01 * 16000)
    while len(x16) < n:
        x16 = np.concatenate([x16, x16])
    starts = range(0, len(x16) - n + 1, 16000)
    out = np.array([_sess.run(None, {"input_1": x16[s:s + n][None].astype(np.float32)})[0][0] for s in starts])
    sig, bak, ovr = out.mean(0)
    # DNSMOS non-personalized polynomial calibration (dnsmos_local.py)
    return (float(np.poly1d([-0.08397278, 1.22083953, 0.0052439])(sig)),
            float(np.poly1d([-0.13166888, 1.60915514, -0.39604546])(bak)),
            float(np.poly1d([-0.06766283, 1.11546468, 0.04602535])(ovr)))


def harshness(x, sr):
    """Close-mic cues on speech frames (20 ms):
    sib_p95: 95th pct of (4-9 kHz minus 1-4 kHz) dB per frame; high = piercing s/z/t.
    pops_min: frames per minute where < 150 Hz energy beats 300-3000 Hz (plosive pops / breath blasts).
    boom: 100-300 Hz minus 1-4 kHz dB on speech frames (proximity bass)."""
    n = int(0.02 * sr) // 2 * 2
    fr = x[: len(x) // n * n].reshape(-1, n) * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    e = P.sum(1)
    sp = e > np.percentile(e, 40)
    band = lambda lo, hi: 10 * np.log10(P[:, (f >= lo) & (f < hi)].sum(1) + 1e-12)
    mid, hi = band(1000, 4000), band(4000, 9000)
    low, speech = band(20, 150), band(300, 3000)
    return {"sib_p95": round(float(np.percentile((hi - mid)[sp], 95)), 1),
            "pops_min": round(float(((low - speech) > 0)[sp].sum() / (len(x) / sr / 60)), 1),
            "boom": round(float(np.mean((band(100, 300) - mid)[sp])), 1)}
