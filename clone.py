"""Make training speech in the picked voice with Qwen3-TTS Base.

Usage: python clone.py [BATCH [LINES.jsonl OUTDIR]]  (defaults: 8, data/lines.jsonl, the current folder)
Reads data/ref.wav and data/ref.txt (the picked candidate) and LINES (one sentence for each line).
Writes OUTDIR/wav/<id>.wav (24 kHz) and appends one json line for each clip to OUTDIR/meta.jsonl.
A clip that exists already is skipped, so a second run continues the first.
"""
import json, pathlib, sys, time
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 8
LINES = sys.argv[2] if len(sys.argv) > 2 else "data/lines.jsonl"
root = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else ".")
out = root / "wav"; out.mkdir(parents=True, exist_ok=True)
lines = [json.loads(l) for l in open(LINES)]
todo = [l for l in lines if not (out / f"{l['id']}.wav").exists()]
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=dtype)
prompt = model.create_voice_clone_prompt(ref_audio="data/ref.wav", ref_text=open("data/ref.txt").read().strip())[0]
meta = open(root / "meta.jsonl", "a")
print(f"{len(todo)} of {len(lines)} to do", flush=True)
for i in range(0, len(todo), BATCH):
    batch = todo[i:i + BATCH]
    torch.manual_seed(i)
    t = time.time()
    wavs, sr = model.generate_voice_clone(text=[l["text"] for l in batch], language=["English"] * len(batch),
                                          voice_clone_prompt=[prompt] * len(batch), max_new_tokens=600)
    for l, w in zip(batch, wavs):
        sf.write(out / f"{l['id']}.wav", w, sr)
        meta.write(json.dumps({**l, "seconds": round(len(w) / sr, 2), "sample_rate": sr}) + "\n")
    meta.flush()
    print(f"{i + len(batch)}/{len(todo)} {time.time() - t:.0f}s", flush=True)
