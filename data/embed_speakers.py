"""ECAPA speaker embedding per reader (mean of clip embeddings, L2-normalized).
usage: embed_speakers.py clips_root out.npz   (clips_root/<spk>/*.flac)"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import ta_stub; ta_stub.install()
import numpy as np, soundfile as sf, librosa, torch
from speechbrain.inference.speaker import EncoderClassifier

ECAPA_DIR = os.path.join(os.path.dirname(__file__), "..", "local", "models", "ecapa")


def load():
    torch.set_num_threads(4)
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=ECAPA_DIR, run_opts={"device": "cpu"})


def embed_files(m, files):
    es = []
    for f in files:
        x, sr = sf.read(f, dtype="float32")
        x = librosa.resample(x, orig_sr=sr, target_sr=16000) if sr != 16000 else x
        with torch.no_grad():
            e = m.encode_batch(torch.from_numpy(x)[None])[0, 0].numpy()
        es.append(e / np.linalg.norm(e))
    e = np.mean(es, 0)
    return e / np.linalg.norm(e)


if __name__ == "__main__":
    root, out = sys.argv[1:3]
    m = load()
    ids, E = [], []
    for s in sorted(os.listdir(root)):
        fs = [os.path.join(root, s, f) for f in sorted(os.listdir(os.path.join(root, s))) if f.endswith(".flac")]
        if fs:
            ids.append(s); E.append(embed_files(m, fs))
            if len(ids) % 50 == 0:
                print(len(ids), flush=True)
    np.savez(out, ids=np.array(ids), emb=np.array(E))
    print("saved", len(ids), out)
