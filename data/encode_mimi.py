"""Encode speech into frozen Pocket TTS Mimi latents + aligned 48 kHz targets for the 48 kHz decoder.

usage:
  encode_mimi.py vctk  OUT [CACHE]      all VCTK mic1 except p307, 85 Hz high-pass (data from HF sanchit-gandhi/vctk);
                                        CACHE = an earlier OUT: reuse its latents (clip ids and frame counts must match)
  encode_mimi.py dir   OUT SRC_DIR NAME clips in SRC_DIR (already cleaned, e.g. p307 by data/clean.py), speaker NAME

OUT gets audio.i16 (48 kHz int16, appended), latents.f16 ([N, 32]), index.jsonl
(one row per clip: spk, id, a_off, f_off, frames), and stats.json (per-channel latent mean/std).
Each clip is zero-padded to a multiple of 3840 samples (one 80 ms frame), so audio = frames * 3840 exactly.
The Mimi encoder is identical in english_18m_2026-10, english_2026-10 and the 24-layer teachers.
"""
import io, json, os, sys
import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

FRAME48 = 3840


def load_mimi(device):
    from pocket_tts.models.tts_model import TTSModel
    return TTSModel.load_model(language="english_18m_2026-10").mimi.to(device).eval()


class Writer:
    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.out = out
        self.a = open(f"{out}/audio.i16", "ab")
        self.z = open(f"{out}/latents.f16", "ab")
        self.ix = open(f"{out}/index.jsonl", "a")
        self.a_off = os.path.getsize(f"{out}/audio.i16") // 2
        self.f_off = os.path.getsize(f"{out}/latents.f16") // (2 * 32)
        self.s1 = np.zeros(32); self.s2 = np.zeros(32); self.n = 0

    def add(self, mimi, device, x48, spk, cid, cache=None):
        x48 = np.pad(x48, (0, -len(x48) % FRAME48)).astype(np.float32)
        if cache:
            z = cache.get(cid, len(x48) // FRAME48)
        else:
            x24 = resample_poly(x48, 1, 2).astype(np.float32)
            with torch.no_grad():
                z = mimi.encode_to_latent(torch.from_numpy(x24)[None, None].to(device))[0].float().cpu().numpy()
        frames = len(x48) // FRAME48
        assert z.shape == (frames, 32), (z.shape, frames)
        self.a.write((np.clip(x48, -1, 1) * 32767).astype(np.int16).tobytes())
        self.z.write(z.astype(np.float16).tobytes())
        self.ix.write(json.dumps({"spk": spk, "id": cid, "a_off": self.a_off, "f_off": self.f_off, "frames": frames}) + "\n")
        self.a_off += len(x48); self.f_off += frames
        self.s1 += z.sum(0); self.s2 += (z.astype(np.float64) ** 2).sum(0); self.n += frames

    def close(self):
        for f in (self.a, self.z, self.ix):
            f.close()
        mean = self.s1 / max(self.n, 1)
        std = np.sqrt(np.maximum(self.s2 / max(self.n, 1) - mean ** 2, 1e-8))
        json.dump({"mean": mean.tolist(), "std": std.tolist(), "frames": self.n}, open(f"{self.out}/stats.json", "w"))


class Cache:
    """Latents of an earlier encode, looked up by clip id; the frame count must match the fresh audio."""

    def __init__(self, d):
        self.z = np.memmap(f"{d}/latents.f16", np.float16, "r").reshape(-1, 32)
        self.ix = {r["id"]: r for r in map(json.loads, open(f"{d}/index.jsonl"))}

    def get(self, cid, frames):
        r = self.ix.pop(cid)
        assert r["frames"] == frames, (cid, r["frames"], frames)
        return np.array(self.z[r["f_off"]: r["f_off"] + frames], np.float32)


def vctk(out, device, cache_dir=None):
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    root = snapshot_download("sanchit-gandhi/vctk", repo_type="dataset", allow_patterns=["data/*.parquet"])
    hp = None
    cache = Cache(cache_dir) if cache_dir else None
    mimi, w = (None if cache else load_mimi(device)), Writer(out)
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs if f.endswith(".parquet"))
    for i, f in enumerate(files):
        for r in pq.read_table(f, columns=["speaker_id", "audio", "file", "text_id"]).to_pylist():
            if r["speaker_id"] == "p307" or "mic1" not in r["file"]:
                continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            assert sr == 48000, sr
            hp = hp if hp is not None else butter(6, 85, "highpass", fs=sr, output="sos")
            w.add(mimi, device, sosfiltfilt(hp, x), r["speaker_id"], f"{r['speaker_id']}_{r['text_id']}", cache)
        print(f"{i + 1}/{len(files)} shards, {w.f_off * 0.08 / 3600:.1f} h", flush=True)
    assert not cache or not cache.ix, f"{len(cache.ix)} cached clips not in this VCTK download"
    w.close()


def from_dir(out, src, spk, device):
    mimi, w = load_mimi(device), Writer(out)
    for f in sorted(os.listdir(src)):
        if f.endswith((".flac", ".wav")):
            x, sr = sf.read(os.path.join(src, f), dtype="float32")
            assert sr == 48000, (f, sr)
            w.add(mimi, device, x, spk, os.path.splitext(f)[0])
    w.close()
    print(f"{spk}: {w.f_off * 0.08 / 60:.1f} min", flush=True)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if sys.argv[1] == "vctk":
        vctk(sys.argv[2], dev, sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        from_dir(sys.argv[2], sys.argv[3], sys.argv[4], dev)
