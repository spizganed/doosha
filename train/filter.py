"""Filter new teacher clips and add them to the training set.

Usage (in the container, in train/): python filter.py OUT.jsonl GEN_DIR...
Each GEN_DIR has meta.jsonl and wav/<id>.wav from clone.py. A clip is kept when
- Whisper small.en reads it with a word error rate of 15 % or less,
- its speech rate is 6 to 22 characters per second (no cut-off or stretched clip),
- it is under 20 s and has no clipping.
Kept clips are written as flac/<id>.flac; OUT.jsonl gets one training row for each.
A summary with the reasons for each dropped clip goes to OUT.jsonl.report.
Whisper runs on the GPU when there is one (in batches), the rest on 4 CPU cores.
"""
import json, os, re, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import soundfile as sf
import torch
import librosa
from transformers import pipeline

from score import wer

torch.set_num_threads(4)


def main():
    out, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=device,
                   torch_dtype=torch.float16 if device != "cpu" else torch.float32)
    rows, report = [], []
    Path("flac").mkdir(exist_ok=True)
    clips = [(d, json.loads(line)) for d in dirs for line in open(d / "meta.jsonl")]
    audio = {}
    for d, m in clips:
        y, sr = sf.read(d / "wav" / f"{m['id']}.wav", dtype="float32")
        audio[m["id"]] = (y, sr)
    hyps = asr([librosa.resample(audio[m["id"]][0], orig_sr=audio[m["id"]][1], target_sr=16000) for _, m in clips], batch_size=32)
    for (d, m), h in zip(clips, hyps):
        y, sr = audio[m["id"]]
        seconds = len(y) / sr
        trimmed, _ = librosa.effects.trim(y, top_db=40)
        rate = len(re.sub(r"\s", "", m["text"])) / max(len(trimmed) / sr, 1e-3)
        hyp = h["text"].strip()
        error = wer(m["text"], hyp)
        reason = ("wer" if error > 0.15 else "rate" if not 6 <= rate <= 22 else
                  "long" if seconds > 20 else "clip" if np.abs(y).max() >= 0.999 else "")
        report.append({"id": m["id"], "wer": round(error, 3), "rate": round(rate, 1), "seconds": round(seconds, 2),
                       "dropped": reason, "text": m["text"], "hyp": hyp})
        if reason:
            continue
        sf.write(f"flac/{m['id']}.flac", y, sr)
        rows.append({"id": m["id"], "text": m["text"], "voice_id": "P4", "audio": f"flac/{m['id']}.flac", "split": "train"})
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(out) + ".report").write_text("".join(json.dumps(r) + "\n" for r in report))
    dropped = [r["dropped"] for r in report if r["dropped"]]
    print(f"kept {len(rows)} of {len(report)}; dropped: " + ", ".join(f"{k} {dropped.count(k)}" for k in sorted(set(dropped))))


if __name__ == "__main__":
    main()
