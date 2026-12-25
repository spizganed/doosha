"""Colab VM job: Multi-speaker 48 kHz decoder polish (pre_v6 -> pre_v6_clean).
Polishes pre_v6 (all ~100 VCTK male + female speakers) with --seg 32 and --buzz 1.0
to eliminate 100 Hz buzz and noise on arbitrary cloned male/female voices.
Uploads checkpoints + val.log to HF spizganed/doosha-data under decoder48/pre_v6_clean/.
"""
import os, subprocess

REPO = "spizganed/doosha-data"
RUN = "/content/runs/pre_v6_clean"
LOG = open("/content/job.log", "a", buffering=1)
env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
try:
    from huggingface_hub import HfApi, file_exists, hf_hub_download
    os.makedirs("/content/arms3", exist_ok=True)
    if not os.path.isdir("/content/arms3/doosha"):
        subprocess.run("tar xf /content/arms3.tar -C /content/arms3", shell=True, check=True)
    INIT = "/content/runs/ft_init.pt"
    if not os.path.exists(INIT):
        INIT = hf_hub_download(REPO, "decoder48/ft_v6/ft_init.pt")
    last = "decoder48/pre_v6_clean/last.pt"
    os.makedirs(RUN, exist_ok=True)
    src = "--resume " + hf_hub_download(REPO, last) if file_exists(REPO, last) else "--init " + INIT
    cmd = (f"python model/train_decoder48.py --data /content/enc_vctk --exclude-spk p299,p303,p341 "
           f"--gan --hier --mpd24 --lowband 4.5,30 --buzz 1.5 --pump 0.3 {src} --out {RUN} "
           f"--steps 4000 --lr 4e-5 --ramp 200 --batch 12 --seg 32 --ckpt-every 500 --hf-repo {REPO}")
    LOG.write(f"\nMULTI_CLEAN\n$ {cmd}\n")
    rc = subprocess.run(cmd, shell=True, cwd="/content/arms3/doosha", stdout=LOG, stderr=subprocess.STDOUT, env=env).returncode
    if rc:
        raise RuntimeError(f"pre_v6_clean exit {rc}")
    HfApi().upload_folder(folder_path=RUN, path_in_repo="decoder48/pre_v6_clean", repo_id=REPO, allow_patterns=["val.log", "*.clips.json"])
    LOG.write("MULTI_CLEAN DONE\n")
except BaseException as e:
    LOG.write(f"FAILED multi_clean: {e!r}\n")
    raise
