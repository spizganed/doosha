"""Colab VM job, decoder v6: pre_v4's trunk (already chunk-causal, VCTK-trained) plus a new 2x -> 2x -> 2x
upsampler; 1k warm-up steps for the new input layers (mel only), then GAN with the 0-6 kHz loss (lowband),
MPD at 24 kHz, bf16 trunk, 1.28 s crops. Every 1k steps: checkpoint to HF and val scores (F0 cents, V/UV,
PESQ-wb, buzz, flutter) on 3 held-out VCTK speakers into /content/runs/pre_v6/val.log.
If HF has decoder48/pre_v6/last.pt (Colab took the last VM), the run resumes from it.
Needs /content/doosha.tar (code). VCTK audio is downloaded fresh; latents come from HF vctk_latents/.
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
sh("pip -q install pocket-tts pyarrow pesq librosa >/dev/null 2>&1")
from huggingface_hub import file_exists, hf_hub_download, snapshot_download
if not os.path.exists("/content/enc_vctk/stats.json"):
    cache = snapshot_download(REPO, allow_patterns=["vctk_latents/*"]) + "/vctk_latents"
    sh(f"python data/encode_mimi.py vctk /content/enc_vctk {cache}")
init = hf_hub_download(REPO, "decoder48/pre_v4/last.pt")
LAST = "decoder48/pre_v6/last.pt"
resume = hf_hub_download(REPO, LAST) if file_exists(REPO, LAST) else None

random.seed(0)
rows = [json.loads(l) for l in open("/content/enc_vctk/index.jsonl")]
val = []
for s in VAL_SPK:
    ids = [r["id"] for r in rows if r["spk"] == s and r["frames"] >= 20]
    val += [f"{i}\t{s}" for i in random.sample(ids, 10)]
open("/content/doosha/data/vctk_val.txt", "w").write("\n".join(val) + "\n")
os.makedirs("/content/runs/pre_v6", exist_ok=True)  # baselines: pre_v4 and Mimi small on the same val clips, CPU, in the background
subprocess.Popen(f"python model/eval_decoder48.py /content/enc_vctk data/vctk_val.txt {init} mimi >> /content/runs/pre_v6/val.log 2>&1",
                 shell=True, cwd="/content/doosha", env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"})

TRAIN = (f"python model/train_decoder48.py --data /content/enc_vctk --exclude-spk {','.join(VAL_SPK)} --gan "
         f"--{'resume' if resume else 'init'} {resume or init} --hier --mpd24 --lowband 4.5,30 --warm-train ctx,ups,stages --lr 2e-4 --batch 16 --seg 16 ")
# preflight: 98 GAN steps on this GPU (bf16, unfreeze, dL/dy log, real s/it); a crash or NaN stops here, not at step 1000
if not resume:
    sh(TRAIN + "--warmup-steps 2 --steps 100 --out /content/runs/preflight > /content/preflight.log 2>&1; r=$?; "
       "cat /content/preflight.log; [ $r = 0 ] && ! grep -Eiqw 'nan|inf' /content/preflight.log")
sh(TRAIN + f"--warmup-steps 1000 --steps {STEPS} --out /content/runs/pre_v6 --ckpt-every 1000 "
   f"--val data/vctk_val.txt --hf-repo {REPO}")
LOG.write("V6 DONE\n")
