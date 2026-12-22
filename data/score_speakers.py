"""Score HiFiTTS-2 candidate readers from a short ranged fetch of one chapter each.

usage: score_speakers.py speakers.json librispeech_speakers.txt out_dir [n_candidates]
Writes out_dir/scores.jsonl (one row per reader) and keeps up to 3 FLAC clips per reader in out_dir/clips/<spk>/.
The fetched MP3 bytes live only in memory; nothing else lands on disk.
"""
import json, os, subprocess, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SR = 44100
FETCH = 2_600_000  # bytes: >= 160 s even at 128 kbps


def gender_table(path):
    g = {}
    for line in open(path):
        if line.startswith(";"):
            continue
        f = [x.strip() for x in line.split("|")]
        if len(f) >= 2:
            g[f[0]] = f[1]
    return g


def fetch_pcm(url):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{FETCH - 1}", "User-Agent": "speaker-miner"})
    with urllib.request.urlopen(req, timeout=60) as r:
        mp3 = r.read(FETCH)
    p = subprocess.run(["ffmpeg", "-v", "quiet", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                       input=mp3, capture_output=True)
    return np.frombuffer(p.stdout, np.float32)


def band_db(x, lo, hi):
    n = 2048
    fr = x[: len(x) // n * n].reshape(-1, n) * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / SR)
    e = P.sum(1)
    P = P[e > np.percentile(e, 50)]  # louder half of frames: speech, not pauses
    return 10 * np.log10(P[:, (f >= lo) & (f < hi)].mean() + 1e-20)


def score(job):
    import librosa
    spk, d = job
    row = {"spk": spk, "hours": d["hours"], "bw": d["bw_med"], "gender": d.get("gender", "?")}
    try:
        x = fetch_pcm(d["probe"]["url"])
    except Exception as e:
        return {**row, "error": str(e)[:120]}
    utts = [x[int(o * SR): int((o + du) * SR)] for o, du in d["probe"]["utts"]]
    utts = [u for u in utts if len(u) > 3 * SR][:10]
    if len(utts) < 3:
        return {**row, "error": "short fetch"}
    f0s, sd_st, rates, voiced_all = [], [], [], []
    for u in utts:
        u16 = librosa.resample(u, orig_sr=SR, target_sr=16000)
        f0, v, _ = librosa.pyin(u16, fmin=70, fmax=450, sr=16000, frame_length=1024, hop_length=320)
        f0 = f0[v]
        if len(f0) < 20:
            continue
        f0s.append(f0)
        st = 12 * np.log2(f0 / np.median(f0))
        sd_st.append(1.4826 * np.median(np.abs(st)))  # MAD: robust to pYIN octave jumps
        # speaking-rate proxy: prominent energy peaks (syllable nuclei) per second of voiced span
        rms = librosa.feature.rms(y=u16, frame_length=640, hop_length=320)[0]
        db = librosa.amplitude_to_db(rms + 1e-9)
        pk = librosa.util.peak_pick(db, pre_max=2, post_max=2, pre_avg=4, post_avg=4, delta=1.0, wait=5)
        pk = pk[v[pk[pk < len(v)]]] if len(pk) else pk
        span = (np.flatnonzero(v)[-1] - np.flatnonzero(v)[0] + 1) * 0.02
        rates.append(len(pk) / max(span, 0.5))
    if len(f0s) < 3:
        return {**row, "error": "unvoiced"}
    allf0 = np.concatenate(f0s)
    frame_db = 20 * np.log10(np.sqrt(np.convolve(x ** 2, np.ones(882) / 882, "valid")[::441]) + 1e-9)
    rates = np.array(rates)
    row.update(
        f0_med=round(float(np.median(allf0)), 1),
        f0_sd_st=round(float(np.mean(sd_st)), 2),                 # within-utterance pitch movement, semitones
        f0_range_st=round(float(12 * np.log2(np.percentile(allf0, 90) / np.percentile(allf0, 10))), 2),
        rate=round(float(rates.mean()), 2),
        rate_cv=round(float(rates.std() / rates.mean()), 3),      # utterance-to-utterance tempo change
        snr=round(float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10)), 1),
        sib=round(float(band_db(x, 4000, 9000) - band_db(x, 1000, 4000)), 1),
        hf=round(float(band_db(x, 12000, 16000) - band_db(x, 1000, 4000)), 1),
    )
    if 170 <= row["f0_med"] <= 265:  # keep clips for plausible female readers only
        os.makedirs(cdir := os.path.join(OUT, "clips", spk), exist_ok=True)
        import soundfile as sf
        best = sorted(range(len(utts)), key=lambda i: -sd_st[i] if i < len(sd_st) else 0)[:3]
        for i in best:
            u = utts[i]
            fade = np.minimum(1, np.minimum(np.arange(len(u)), np.arange(len(u))[::-1]) / 441)
            sf.write(os.path.join(cdir, f"{i}.flac"), (u * fade).astype(np.float32), SR)
    return row


def main(spk_json, gender_txt, out, n="160"):
    global OUT
    OUT = out
    os.makedirs(out, exist_ok=True)
    g = gender_table(gender_txt)
    spk = json.load(open(spk_json))
    pool = []
    for s, d in spk.items():
        d["gender"] = g.get(s, "?")
        if d["hours"] >= 3 and d["probe"] and d["gender"] != "M":
            pool.append((s, d))
    # known women first, then unknown gender; inside each, higher bandwidth then more hours
    pool.sort(key=lambda t: (t[1]["gender"] != "F", -t[1]["bw_med"], -t[1]["hours"]))
    done = set()
    path = os.path.join(out, "scores.jsonl")
    if os.path.exists(path):
        done = {json.loads(l)["spk"] for l in open(path)}
    jobs = [j for j in pool[: int(n)] if j[0] not in done]
    print(f"{len(pool)} non-male readers >= 3 h; scoring {len(jobs)}", flush=True)
    with ProcessPoolExecutor(5, initializer=_init, initargs=(out,)) as ex, open(path, "a") as f:
        for r in ex.map(score, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r.get("spk"), r.get("gender"), r.get("f0_med"), r.get("f0_sd_st"), r.get("snr"), r.get("error", ""), flush=True)


def _init(out):
    global OUT
    OUT = out


if __name__ == "__main__":
    main(*sys.argv[1:])
