"""Colab VM job: fine-tune the v4 decoder on cleaned p307 with 20% VCTK replay (GAN, discriminators carried over
from pretrain last.pt). Holdout clips and VCTK val speakers stay excluded. Checkpoints every 500 steps to HF."""
import os, subprocess
STEPS = int(os.environ.get("FT_STEPS", "4000"))
LOG = open("/content/job.log", "a", buffering=1)
cmd = ("python model/train_decoder48.py --data /content/doosha/enc_p307 --data /content/enc_vctk --mix 0.8,0.2 "
       "--exclude-ids data/p307_holdout.txt --exclude-spk p299,p303,p341 --gan --init /content/runs/pre_v4/last.pt "
       f"--out /content/runs/ft_v4 --steps {STEPS} --lr 5e-5 --batch 16 --seg 8 --ckpt-every 500 --hf-repo spizganed/doosha-data")
LOG.write(f"\n$ {cmd}\n")
r = subprocess.run(cmd, shell=True, cwd="/content/doosha", stdout=LOG, stderr=subprocess.STDOUT,
                   env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
LOG.write(f"FT exit {r.returncode}\nV4FT DONE\n")
