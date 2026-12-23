"""Colab VM job, decoder v3b (review fixes): chunk-causal trunk, exp cap 400, no zero-padded crops,
Vocos-style GAN from step 0 (MPD + MRD, 45 x mel + adv + 2 x fm, no phase / per-bin losses).
Pretrain on VCTK minus 3 validation speakers, then score every 2k-step checkpoint on those speakers
(high-passed like training) and on the 25 p307 holdouts. No automatic pick: GAN checkpoints are chosen
by buzz + listening. Needs /content/enc_vctk and fresh code in /content/doosha.
"""
import json, os, random, re, subprocess

REPO = "spizganed/doosha-data"
STEPS = int(os.environ.get("STEPS", "30000"))
VAL_SPK = ["p299", "p303", "p341"]
LOG = open("/content/job.log", "a", buffering=1)


def sh(cmd):
    LOG.write(f"\n$ {cmd}\n")
    r = subprocess.run(cmd, shell=True, cwd="/content/doosha", stdout=LOG, stderr=subprocess.STDOUT,
                       env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    if r.returncode:
        LOG.write(f"FAILED ({r.returncode})\n"); raise SystemExit(r.returncode)


random.seed(0)
rows = [json.loads(l) for l in open("/content/enc_vctk/index.jsonl")]
val = []
for s in VAL_SPK:
    ids = [r["id"] for r in rows if r["spk"] == s and r["frames"] >= 20]
    val += [f"{i}\t{s}" for i in random.sample(ids, 10)]
open("/content/doosha/data/vctk_val.txt", "w").write("\n".join(val) + "\n")

run = "/content/runs/pre_v3b"
sh(f"python model/train_decoder48.py --data /content/enc_vctk --exclude-spk {','.join(VAL_SPK)} --gan "
   f"--out {run} --steps {STEPS} --lr 2e-4 --batch 16 --seg 16 --ckpt-every 2000 --hf-repo {REPO}")
cks = sorted((f for f in os.listdir(run) if re.fullmatch(r"step\d+\.pt", f)), key=lambda f: int(f[4:-3]))
paths = " ".join(f"{run}/{c}" for c in cks)
sh(f"python model/eval_decoder48.py /content/enc_vctk data/vctk_val.txt {paths} > {run}/scores_vctk.txt")
sh(f"python model/eval_decoder48.py /content/doosha/enc_p307 data/p307_holdout.txt {paths} > {run}/scores_p307.txt")
from huggingface_hub import HfApi
for f in ("scores_vctk.txt", "scores_p307.txt"):
    HfApi().upload_file(path_or_fileobj=f"{run}/{f}", path_in_repo=f"decoder48/pre_v3b/{f}", repo_id=REPO)
LOG.write("V3B DONE\n")
