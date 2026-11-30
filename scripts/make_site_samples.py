"""Make the audio samples of the web site (site/samples/*.mp3 and samples.json).

Usage (bench venv, in the repo root): python scripts/make_site_samples.py MODEL_FOLDER
MODEL_FOLDER holds onnx/model.onnx (for example bench/models/doosha-avg13500-eq). Needs ffmpeg and DIZIONE_DATA.
Two kinds: the first 3 test sentences (clips 30 to 32 of train/eval-small, not picked) as the teacher read them and as
Doosha reads them, and the 3 long texts of compare/long-texts.json read by Doosha sentence by sentence.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("DIZIONE_DATA", str(ROOT / "bench" / "phonemizer"))
import dizione                                    # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from doosha.splitting import finished, sentences  # noqa: E402

SR, GAP = 24000, 0.3
out = ROOT / "site" / "samples"
out.mkdir(parents=True, exist_ok=True)
options = ort.SessionOptions()
options.intra_op_num_threads = 4
session = ort.InferenceSession(str(Path(sys.argv[1]) / "onnx" / "model.onnx"), options)
one = lambda v: np.array([v], dtype=np.float32)


def say(text):
    waves = []
    for sentence in sentences(finished(text)):
        p = dizione.phonemize(sentence)
        wave = session.run(None, {"tokens": np.array([p.ids], dtype=np.int64), "stress": np.array([p.stress], dtype=np.int64),
                                  "voice": np.array([0], dtype=np.int64), "speed": one(1.0), "pitch_shift": one(0.0),
                                  "pitch_range": one(1.0)})[0][0]
        waves += [wave, np.zeros(int(GAP * SR), dtype=np.float32)]
    wave = np.concatenate(waves[:-1])
    return wave * min(1.0, 0.95 / max(float(np.abs(wave).max()), 1e-9))


def mp3(wave, name, rate=SR):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "x.wav"
        sf.write(wav, wave, rate)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-b:a", "80k", str(out / name)], check=True)


texts = json.load(open(ROOT / "compare" / "eval" / "texts.json"))
manifest = {"pairs": [], "long": []}
for i in (30, 31, 32):
    teacher, rate = sf.read(ROOT / "train" / "eval-small" / f"{i}-teacher.flac", dtype="float32")
    teacher = teacher * min(1.0, 0.95 / max(float(np.abs(teacher).max()), 1e-9))
    mp3(teacher, f"pair{i}-teacher.mp3", rate)
    mp3(say(texts[i]), f"pair{i}-doosha.mp3")
    manifest["pairs"].append({"text": texts[i], "teacher": f"pair{i}-teacher.mp3", "doosha": f"pair{i}-doosha.mp3"})
for k, item in enumerate(json.load(open(ROOT / "compare" / "long-texts.json"))):
    wave = say(item["text"])
    mp3(wave, f"long{k}.mp3")
    manifest["long"].append({"title": item["title"], "text": item["text"], "file": f"long{k}.mp3", "seconds": round(len(wave) / SR, 1)})
json.dump(manifest, open(out / "samples.json", "w"), indent=1, ensure_ascii=False)
print("samples:", len(manifest["pairs"]) * 2 + len(manifest["long"]), "files in", out)
