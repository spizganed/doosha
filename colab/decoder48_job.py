"""Colab VM job: 48 kHz decoder gate experiment. Run with `colab exec -s doosha-dec -f colab/decoder48_job.py`
after uploading /content/doosha.tar (code + encoded p307). Keeps the kernel busy for the whole run.

1. Encode all VCTK mic1 (except p307) with the frozen Mimi encoder, 85 Hz high-pass -> /content/enc_vctk;
   push latents + index + stats to the HF data repo.
2. Pretrain the decoder on VCTK.  3. Fine-tune on cleaned p307 (holdout excluded).
Log: /content/job.log. Checkpoints: HF repo decoder48/<run>/.
"""
import os, subprocess, sys, time

REPO = os.environ.get("HF_REPO", "spizganed/doosha-data")
PRE_STEPS = int(os.environ.get("PRE_STEPS", "30000"))
FT_STEPS = int(os.environ.get("FT_STEPS", "5000"))
LOG = open("/content/job.log", "a", buffering=1)


def sh(cmd):
    LOG.write(f"\n$ {cmd}\n")
    p = subprocess.Popen(cmd, shell=True, stdout=LOG, stderr=subprocess.STDOUT,
                         cwd="/content/doosha" if os.path.isdir("/content/doosha") else "/content")
    if p.wait() != 0:
        LOG.write(f"FAILED ({p.returncode}): {cmd}\n"); raise SystemExit(p.returncode)


t0 = time.time()
sh("tar xf /content/doosha.tar -C /content")
sh("pip -q install pocket-tts noisereduce pyarrow >/dev/null 2>&1 || pip install pocket-tts pyarrow")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

from huggingface_hub import HfApi
api = HfApi()
# The 48 kHz targets (~15 GB) are not cached, so the decoder always re-encodes; the pushed latents
# (~130 MB) serve later TTS work and latent-only reruns.
sh("python data/encode_mimi.py vctk /content/enc_vctk")
for f in ("latents.f16", "index.jsonl", "stats.json"):
    api.upload_file(path_or_fileobj=f"/content/enc_vctk/{f}", path_in_repo=f"vctk_latents/{f}", repo_id=REPO)
LOG.write(f"encode done in {(time.time() - t0) / 60:.1f} min, latents pushed\n")

T = "python model/train_decoder48.py"
sh(f"{T} --data /content/enc_vctk --out /content/runs/pre_vctk --steps {PRE_STEPS} --hf-repo {REPO}")
sh(f"{T} --data /content/doosha/enc_p307 --out /content/runs/ft_p307 --init /content/runs/pre_vctk/last.pt "
   f"--exclude-ids data/p307_holdout.txt --steps {FT_STEPS} --lr 5e-5 --hf-repo {REPO}")
LOG.write(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h\n")
