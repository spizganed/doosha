"""Make voice candidates with Qwen3-TTS VoiceDesign.

Each line of prompts.txt gives one voice description. For each description, the script makes
SEEDS candidates. Each candidate is one wav and one json (instruct, seed, text) in out/.
"""
import json, pathlib, sys
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
TEXT = ("Hi! I'm so glad you're here. Let's see what we can make today. "
        "Wait, did that really work? No way, that's amazing!")

prompts = [l.strip() for l in open("prompts.txt") if l.strip() and not l.startswith("#")]
out = pathlib.Path("out"); out.mkdir(exist_ok=True)
# bfloat16 where the GPU has it (MI300X), else float32 (Kaggle T4: float16 can overflow).
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                                      device_map="cuda:0", dtype=dtype)
for p, instruct in enumerate(prompts):
    for seed in range(SEEDS):
        name = f"p{p:02d}-s{seed}"
        torch.manual_seed(seed)
        wavs, sr = model.generate_voice_design(text=TEXT, language="English", instruct=instruct)
        sf.write(out / f"{name}.wav", wavs[0], sr)
        json.dump({"instruct": instruct, "seed": seed, "text": TEXT}, open(out / f"{name}.json", "w"))
        print(name, flush=True)
