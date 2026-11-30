"""A wide battery of measures, teacher against student models, on the 60 annotated sentences.

Usage (bench venv): python battery.py MODEL_DIR...   (bench/models/<name>; each model speaks the
annotated phonemes 2 times, the teacher clip is the reference). Prints one table: teacher, then each model.
Groups:
  level     loudness spread (frame level percentiles), crest factor, spectral tilt (dB/octave, 300 Hz to 8 kHz)
  voice     jitter and shimmer (5 ms frames, voiced runs), HNR per band (0-1, 1-2, 2-4, 4-8 kHz)
  pulse     glottal pulse sharpness: crest factor of the 0-4 kHz band per pitch period
  formant   formant sharpness in vowels: peak-to-valley of the LPC envelope (dB), first-formant bandwidth (Hz)
  timing    plosive attack (ms from -30 to -6 dB), word-final decay (ms from -6 to -30 dB), pause length
  sibilant  /s/ and /sh/: centroid (Hz) and level against the vowels (dB)
  modul     envelope modulation of 1-8 kHz: 2-16 Hz (syllables) and 30-200 Hz (rasp) energy shares
  pause     floor level, its 0-4 kHz spectral peakiness (comb), repeat correlation at 512 samples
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

SR = 24000
PAUSES = {"start", "end", "pause"}
STOPS = {"stop-", "stop+", "affr-", "affr+"}


def lpc_envelope(frame, order=24):
    a = np.correlate(frame, frame, "full")[len(frame) - 1:len(frame) + order]
    if a[0] <= 0:
        return None
    from scipy.linalg import solve_toeplitz
    try:
        coef = solve_toeplitz(a[:order], -a[1:order + 1])
    except Exception:
        return None
    w, h = signal.freqz([1.0], np.concatenate(([1.0], coef)), worN=512, fs=SR)
    return w, 20 * np.log10(np.abs(h) + 1e-9)


def measure(y, dur, symbols):
    out = {}
    hop5 = SR // 200
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, 480), 960)[::hop5]
    lev = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    top = np.percentile(lev, 95)
    rel = lev - top
    speech = rel > -35
    out["lev_p50"] = float(np.median(rel[speech]))
    out["lev_p10"] = float(np.percentile(rel[speech], 10))
    out["crest_db"] = float(20 * np.log10(np.abs(y).max() / (np.sqrt((y ** 2).mean()) + 1e-9)))
    f, P = signal.welch(y, SR, nperseg=2048)
    band = (f > 300) & (f < 8000)
    out["tilt"] = float(np.polyfit(np.log2(f[band]), 10 * np.log10(P[band] + 1e-14), 1)[0])
    # voice: f0 at 5 ms
    f0 = gap.f0_track(y)                                   # 10.7 ms frames, 0 = unvoiced
    v = f0 > 0
    run_j, run_s = [], []
    amp = np.sqrt((np.lib.stride_tricks.sliding_window_view(np.pad(y, 512), 1024)[::256][:len(f0)] ** 2).mean(1))
    for k in range(1, len(f0) - 1):
        if v[k - 1] and v[k] and v[k + 1]:
            run_j.append(abs(np.log(f0[k + 1]) - 2 * np.log(f0[k]) + np.log(f0[k - 1])))
            run_s.append(abs(np.log(amp[k + 1] + 1e-9) - 2 * np.log(amp[k] + 1e-9) + np.log(amp[k - 1] + 1e-9)))
    out["jitter"] = float(np.mean(run_j) * 100) if run_j else np.nan        # % (second difference of log f0)
    out["shimmer"] = float(np.mean(run_s) * 100) if run_s else np.nan
    # HNR per band in voiced frames (comb at k*f0 vs between)
    fS, _, Z = signal.stft(y, SR, nperseg=2048, noverlap=2048 - 256, boundary="even")
    S = np.abs(Z) ** 2
    n = min(S.shape[1], len(f0))
    for name, (a, b) in (("hnr_0_1k", (80, 1000)), ("hnr_1_2k", (1000, 2000)), ("hnr_2_4k", (2000, 4000)), ("hnr_4_8k", (4000, 8000))):
        sel = (fS >= a) & (fS < b)
        vals = []
        for j in np.where(v[:n])[0]:
            h = fS[sel] / f0[j]
            near = np.abs(h - np.round(h)) < 0.2
            far = np.abs(h - np.round(h)) > 0.35
            e = S[sel, j]
            if near.any() and far.any():
                vals.append(10 * np.log10(e[near].mean() / (e[far].mean() + 1e-14) + 1e-12))
        out[name] = float(np.mean(vals)) if vals else np.nan
    # glottal pulse sharpness: crest factor per pitch period of the 0-4 kHz band in voiced frames
    low = signal.sosfilt(signal.butter(6, 4000, fs=SR, output="sos"), y)
    crests = []
    for j in np.where(v)[0][::2]:
        period = int(SR / f0[j])
        seg = low[j * 256: j * 256 + 3 * period]
        if len(seg) == 3 * period:
            for p in range(3):
                c = seg[p * period:(p + 1) * period]
                crests.append(np.abs(c).max() / (np.sqrt((c ** 2).mean()) + 1e-9))
    out["pulse_crest"] = float(np.mean(crests)) if crests else np.nan
    # formants in vowel segments: LPC envelope peak-to-valley over 300-3500 Hz, and F1 bandwidth (-3 dB width)
    end = np.cumsum(dur)
    p2v, bw = [], []
    for i, sym in enumerate(symbols):
        if audit.phone_class(sym) == "vowel" and dur[i] >= 6:
            mid = (end[i] - dur[i] // 2) * 256
            frame = y[mid - 384: mid + 384]
            if len(frame) < 768:
                continue
            frame = signal.lfilter([1, -0.97], [1], frame) * np.hanning(768)
            env = lpc_envelope(signal.resample_poly(frame, 1, 2), order=16)
            if env is None:
                continue
            w, h = env
            w = w / 2                                         # resampled to 12 kHz: freqz used SR, halve
            r = (w > 300) & (w < 3500)
            p2v.append(h[r].max() - h[r].min())
            pk = np.argmax(np.where((w > 250) & (w < 1000), h, -1e9))
            half = h[pk] - 3
            lo = pk
            while lo > 0 and h[lo] > half:
                lo -= 1
            hi = pk
            while hi < len(h) - 1 and h[hi] > half:
                hi += 1
            bw.append(w[hi] - w[lo])
    out["formant_p2v"] = float(np.mean(p2v)) if p2v else np.nan
    out["f1_bw"] = float(np.median(bw)) if bw else np.nan
    # timing: plosive attack and word-final decay from the 5 ms level track
    attacks, decays = [], []
    for i, sym in enumerate(symbols):
        c = audit.phone_class(sym)
        a5, b5 = (end[i] - dur[i]) * 256 // hop5, end[i] * 256 // hop5
        if c in STOPS and dur[i] >= 2 and b5 + 10 < len(rel):
            seg = rel[a5: b5 + 6]
            pk = int(np.argmax(seg))
            lo = np.where(seg[:pk + 1] < seg[pk] - 24)[0]
            if len(lo):
                attacks.append((pk - lo[-1]) * 5)
        nxt = symbols[i + 1] if i + 1 < len(symbols) else "<eos>"
        if c == "vowel" and audit.phone_class(nxt) in PAUSES | {"space"} and b5 + 40 < len(rel):
            seg = rel[b5 - 6: b5 + 40]
            start = int(np.argmax(seg[:8]))
            below = np.where(seg[start:] < seg[start] - 24)[0]
            if len(below):
                decays.append(below[0] * 5)
    out["attack_ms"] = float(np.median(attacks)) if attacks else np.nan
    out["decay_ms"] = float(np.median(decays)) if decays else np.nan
    pauses = [dur[i] * 256 / SR * 1000 for i, s in enumerate(symbols) if audit.phone_class(s) == "pause"]
    out["pause_ms"] = float(np.mean(pauses)) if pauses else np.nan
    # sibilants
    vowel_lev = [lev[(end[i] - dur[i]) * 256 // hop5:end[i] * 256 // hop5].mean() for i, s in enumerate(symbols)
                 if audit.phone_class(s) == "vowel" and dur[i] >= 3]
    cent, slev = [], []
    for i, sym in enumerate(symbols):
        if sym in ("s", "ʃ") and dur[i] >= 4:
            seg = y[(end[i] - dur[i]) * 256:end[i] * 256]
            ff, pp = signal.welch(seg, SR, nperseg=min(512, len(seg)))
            cent.append((ff * pp).sum() / (pp.sum() + 1e-14))
            slev.append(10 * np.log10((seg ** 2).mean() + 1e-12))
    out["sib_centroid"] = float(np.mean(cent)) if cent else np.nan
    out["sib_level"] = float(np.mean(slev) - np.mean(vowel_lev)) if cent and vowel_lev else np.nan
    # envelope modulation of 1-8 kHz
    env = np.abs(signal.hilbert(signal.sosfilt(signal.butter(4, [1000, 8000], "bandpass", fs=SR, output="sos"), y)))
    env = signal.resample_poly(env, 1, 24)                    # 1 kHz
    M = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env)))) ** 2
    fm = np.fft.rfftfreq(len(env), 1 / 1000)
    tot = M[(fm > 1) & (fm < 400)].sum() + 1e-14
    out["mod_syll"] = float(M[(fm >= 2) & (fm < 16)].sum() / tot)
    out["mod_rasp"] = float(M[(fm >= 30) & (fm < 200)].sum() / tot)
    # pauses: floor, comb peakiness, repeat at 512
    floors, combs, reps = [], [], []
    for i, sym in enumerate(symbols):
        if audit.phone_class(sym) == "pause" and dur[i] >= 8:
            seg = y[(end[i] - dur[i] + 2) * 256:(end[i] - 2) * 256]
            if len(seg) < 1024:
                continue
            floors.append(10 * np.log10((seg ** 2).mean() + 1e-14) - top)
            ff, pp = signal.welch(seg, SR, nperseg=1024)
            sel = (ff > 80) & (ff < 4000)
            lp = 10 * np.log10(pp[sel] + 1e-16)
            combs.append(float(np.std(lp - signal.medfilt(lp, 9))))
            s0 = seg - seg.mean()
            reps.append(np.dot(s0[:-512], s0[512:]) / ((s0 ** 2).sum() + 1e-14))
    out["pause_floor"] = float(np.mean(floors)) if floors else np.nan
    out["pause_comb"] = float(np.mean(combs)) if combs else np.nan
    out["pause_rep512"] = float(np.mean(reps)) if reps else np.nan
    return out


def job(args):
    name, row, path = args
    if name == "teacher":
        return measure(audit.load(path), np.array(row["durations"]), row["symbols"].split())
    y, d = audit.synthesize(HERE.parent / "bench" / "models" / name, row)
    return measure(y, d, row["symbols"].split())


def main():
    names = ["teacher"] + sys.argv[1:]
    audio = {}
    for f in ("test.jsonl", "validation.jsonl"):
        for line in open(HERE / f):
            r = json.loads(line)
            audio[r["id"]] = HERE / r["audio"]
    rows = [json.loads(l) for f in ("test", "validation") for l in open(HERE / f"annotations/{f}.jsonl")]
    results = {}
    with ProcessPoolExecutor(8) as pool:
        for name in names:
            reps = 1 if name == "teacher" else 2
            res = list(pool.map(job, [(name, r, audio[r["id"]]) for r in rows for _ in range(reps)]))
            results[name] = {k: float(np.nanmean([x[k] for x in res])) for k in res[0]}
    keys = list(results["teacher"])
    print(f"{'measure':14}" + "".join(f"{n[:14]:>15}" for n in names))
    for k in keys:
        print(f"{k:14}" + "".join(f"{results[n][k]:15.3f}" for n in names))
    (HERE / "battery.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
