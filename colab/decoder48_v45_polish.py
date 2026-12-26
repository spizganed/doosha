"""Colab VM job: v4.5 polish of pre_v6_clean (4000 -> 8000) and ft_v6_pure (6000 -> 9000).
Adds 2-5 kHz presence boost (--presence 10.0) and >10 kHz one-sided hiss cap (--hiss-cap 0.3 / 0.2).
Uploads checkpoints every 500 steps to HF spizganed/doosha-data.
"""
import os, subprocess

REPO = "spizganed/doosha-data"
LOG = open("/content/job.log", "a", buffering=1)
env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def run_cmd(label, cmd):
    LOG.write(f"\n=== {label} ===\n$ {cmd}\n")
    rc = subprocess.run(cmd, shell=True, cwd="/content/v45/doosha", stdout=LOG, stderr=subprocess.STDOUT, env=env).returncode
    if rc:
        raise RuntimeError(f"{label} exit {rc}")


try:
    from huggingface_hub import HfApi, file_exists, hf_hub_download, snapshot_download

    os.makedirs("/content/v45", exist_ok=True)
    subprocess.run("tar xf /content/doosha_v45.tar -C /content/v45", shell=True, check=True)

    # 1. Polish pre_v6_clean: step 4000 -> 8000 (multi-speaker VCTK)
    run_pre = "/content/runs/pre_v6_clean"
    os.makedirs(run_pre, exist_ok=True)
    last_pre = hf_hub_download(REPO, "decoder48/pre_v6_clean/last.pt")
    cmd_pre = (
        f"python model/train_decoder48.py --data /content/enc_vctk --exclude-spk p299,p303,p341 "
        f"--gan --hier --mpd24 --lowband 4.5,30 --buzz 1.5 --pump 0.3 --presence 10.0 --hiss-cap 0.3 "
        f"--resume {last_pre} --out {run_pre} --steps 8000 --lr 4e-5 --ramp 200 "
        f"--batch 12 --seg 32 --ckpt-every 500 --hf-repo {REPO}"
    )
    run_cmd("PRE_V6_CLEAN_V45", cmd_pre)
    HfApi().upload_folder(
        folder_path=run_pre,
        path_in_repo="decoder48/pre_v6_clean",
        repo_id=REPO,
        allow_patterns=["val.log", "*.clips.json"],
    )

    # 2. Polish ft_v6_pure: step 6000 -> 9000 (p307 90% + VCTK 10%)
    p307 = snapshot_download(REPO, allow_patterns=["p307_enc/*"]) + "/p307_enc"
    run_ft = "/content/runs/ft_v6_pure"
    os.makedirs(run_ft, exist_ok=True)
    last_ft = hf_hub_download(REPO, "decoder48/ft_v6_pure/last.pt")
    cmd_ft = (
        f"python model/train_decoder48.py --data {p307} --data /content/enc_vctk --mix 0.90,0.10 "
        f"--exclude-ids data/p307_holdout.txt --exclude-spk p299,p303,p341 "
        f"--gan --hier --mpd24 --lowband 4.5,30 --buzz 1.0 --presence 10.0 --hiss-cap 0.2 "
        f"--resume {last_ft} --out {run_ft} --steps 9000 --lr 8e-5 --ramp 200 "
        f"--batch 12 --seg 32 --ckpt-every 500 --val data/p307_holdout.txt --hf-repo {REPO}"
    )
    run_cmd("FT_V6_PURE_V45", cmd_ft)
    HfApi().upload_folder(
        folder_path=run_ft,
        path_in_repo="decoder48/ft_v6_pure",
        repo_id=REPO,
        allow_patterns=["val.log", "*.clips.json"],
    )
    LOG.write("V45_POLISH DONE\n")
except BaseException as e:
    LOG.write(f"FAILED v45_polish: {e!r}\n")
    raise
