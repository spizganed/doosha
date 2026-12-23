"""Colab VM job, decoder v5 = v4 + a causal latent-rate transformer (LatentContext, 4 layers) as the only change.
Starts from v4's VCTK pretrain (pre_v4/last.pt, with discriminators); warm-up trains only the transformer
(mel loss, 2k steps), then GAN on VCTK, then p307 fine-tune with 20% VCTK replay. Ckpts to HF decoder48/{pre,ft}_v5/."""
import os, subprocess
LOG = open("/content/job.log", "a", buffering=1)
PRE, FT = int(os.environ.get("PRE_STEPS", "16000")), int(os.environ.get("FT_STEPS", "3000"))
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
base = hf_hub_download("spizganed/doosha-data", "decoder48/pre_v4/last.pt", local_dir="/content/base")
T = "python model/train_decoder48.py --gan --batch 16 --seg 8 --hf-repo spizganed/doosha-data"
sh(f"{T} --data /content/enc_vctk --exclude-spk p299,p303,p341 --init {base} --ctx-layers 4 --warm-train ctxformer "
   f"--warmup-steps 2000 --out /content/runs/pre_v5 --steps {PRE} --lr 2e-4 --ckpt-every 2000")
sh(f"{T} --data /content/doosha/enc_p307 --data /content/enc_vctk --mix 0.8,0.2 --exclude-ids data/p307_holdout.txt "
   f"--exclude-spk p299,p303,p341 --init /content/runs/pre_v5/last.pt --out /content/runs/ft_v5 --steps {FT} --lr 5e-5 --ckpt-every 500")
LOG.write("V5 DONE\n")
