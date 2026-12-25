"""Colab VM job, decoder v7 = v6 (step 29000) + 2 causal transformer layers at the latent rate (LatentContext, 5 s look-back)
for pitch and wobble, 2.56 s crops, and the hop buzz loss. 1000 warm-up steps train only the new layers (mel), then GAN on VCTK.
Checkpoint and val scores every 1000 steps (30 VCTK clips, as v6): HF decoder48/pre_v7/. Resumes from there.
Needs /content/arms3.tar (code), /content/enc_vctk and /content/doosha/data/vctk_val.txt from the v6 job."""
import os, subprocess
RUN = r'''
exec >> job.log 2>&1
mkdir -p v7 runs/pre_v7 && tar xf arms3.tar -C v7 && cp doosha/data/vctk_val.txt v7/doosha/data/
cd v7/doosha
get() { python -c "from huggingface_hub import hf_hub_download as d; print(d('spizganed/doosha-data','decoder48/$1/last.pt'))" 2>/dev/null | tail -1; }
R=$(get pre_v7); if [ -n "$R" ]; then SRC="--resume $R"; else SRC="--init /content/runs/ft_init.pt"; fi
T="python model/train_decoder48.py --data /content/enc_vctk --exclude-spk p299,p303,p341 --gan --hier --mpd24 --lowband 4.5,30 --buzz 1.5 --ctx-layers 2 --warm-train ctxformer --lr 1e-4 --ramp 200 --seg 32"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B=16
if [ -z "$R" ]; then
  $T $SRC --batch 16 --warmup-steps 2 --steps 200 --out /content/runs/pre7 > /content/pre7.log 2>&1 || { tail -3 /content/pre7.log; B=8; echo "batch 16 does not fit, using 8"; }
  grep -E '^step|params|new|dropped|discriminators' /content/pre7.log | sed 's/^step/preflight/'; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  grep -Eiqw 'nan|inf' /content/pre7.log && { echo "FAILED v7 preflight: nan"; exit 1; }
fi
$T $SRC --batch $B --warmup-steps 1000 --steps 20000 --ckpt-every 1000 --out /content/runs/pre_v7 --val data/vctk_val.txt --hf-repo spizganed/doosha-data && echo "V7 DONE" || echo "FAILED v7 training"
'''
subprocess.Popen(["bash", "-c", RUN], cwd="/content", start_new_session=True, env=dict(os.environ)).wait()
