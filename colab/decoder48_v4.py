"""Colab VM job, decoder v4: Vocos-size decoder (15.9M) started from LavaSR's pretrained Vocos generator
(Apache-2.0); new latent input layers warm up for 2k steps, then MPD + MRD GAN on VCTK (minus 3 val speakers),
0.64 s crops. Checkpoints every 2k steps to HF; pick by buzz + listening, then fine-tune on p307.
Needs /content/doosha.tar (code + enc_p307). Re-encodes VCTK if /content/enc_vctk is missing.
"""
import json, os, random, subprocess

REPO = "spizganed/doosha-data"
STEPS = int(os.environ.get("STEPS", "30000"))
VAL_SPK = ["p299", "p303", "p341"]
LOG = open("/content/job.log", "a", buffering=1)


def sh(cmd, cwd="/content/doosha"):
    LOG.write(f"\n$ {cmd}\n")
    r = subprocess.run(cmd, shell=True, cwd=cwd, stdout=LOG, stderr=subprocess.STDOUT,
                       env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    if r.returncode:
        LOG.write(f"FAILED ({r.returncode})\n"); raise SystemExit(r.returncode)


sh("tar xf /content/doosha.tar -C /content", cwd="/content")
sh("pip -q install pocket-tts pyarrow >/dev/null 2>&1")
if not os.path.exists("/content/enc_vctk/stats.json"):
    sh("python data/encode_mimi.py vctk /content/enc_vctk")
from huggingface_hub import hf_hub_download
vocos = hf_hub_download("YatharthS/LavaSR", "enhancer_v2/pytorch_model.bin")

random.seed(0)
rows = [json.loads(l) for l in open("/content/enc_vctk/index.jsonl")]
val = []
for s in VAL_SPK:
    ids = [r["id"] for r in rows if r["spk"] == s and r["frames"] >= 20]
    val += [f"{i}\t{s}" for i in random.sample(ids, 10)]
open("/content/doosha/data/vctk_val.txt", "w").write("\n".join(val) + "\n")

sh(f"python model/train_decoder48.py --data /content/enc_vctk --exclude-spk {','.join(VAL_SPK)} --gan "
   f"--init-vocos {vocos} --warmup-steps 2000 --out /content/runs/pre_v4 --steps {STEPS} --lr 2e-4 "
   f"--batch 16 --seg 8 --ckpt-every 2000 --hf-repo {REPO}")
LOG.write("V4 DONE\n")
