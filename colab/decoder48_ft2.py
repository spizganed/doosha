"""Colab VM job: p307 fine-tune v2 on v6 architecture (zero C changes needed).
Two 6000-step arms with --seg 32 (2.56 s) and higher p307 share to keep speaker texture/warmth:
  - ft_v6_bph_long: mix 0.85,0.15, buzz 1.5, pump 0.5, harm 0.5
  - ft_v6_pure:     mix 0.90,0.10, buzz 1.0 only (no pump/harm smoothing)
Uploads checkpoints + val.log to HF decoder48/<arm>/.
"""
import os, subprocess

REPO = "spizganed/doosha-data"
ARMS = {
    "ft_v6_bph_long": "--mix 0.85,0.15 --buzz 1.5 --pump 0.5 --harm 0.5",
    "ft_v6_pure":     "--mix 0.90,0.10 --buzz 1.0",
}
LOG = open("/content/job.log", "a", buffering=1)
env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
try:
    from huggingface_hub import HfApi, file_exists, hf_hub_download, snapshot_download
    subprocess.run("pkill -9 -f train_decoder48.py || true; sleep 2", shell=True)
    os.makedirs("/content/arms3", exist_ok=True)
    if not os.path.isdir("/content/arms3/doosha"):
        subprocess.run("tar xf /content/arms3.tar -C /content/arms3", shell=True, check=True)
    P307 = snapshot_download(REPO, allow_patterns=["p307_enc/*"]) + "/p307_enc"
    INIT = "/content/runs/ft_init.pt"
    if not os.path.exists(INIT):
        INIT = hf_hub_download(REPO, "decoder48/ft_v6/ft_init.pt")
    for arm, flags in ARMS.items():
        run, last = f"/content/runs/{arm}", f"decoder48/{arm}/last.pt"
        os.makedirs(run, exist_ok=True)
        src = "--resume " + hf_hub_download(REPO, last) if file_exists(REPO, last) else "--init " + INIT
        cmd = (f"python model/train_decoder48.py --data {P307} --data /content/enc_vctk --exclude-ids data/p307_holdout.txt "
               f"--exclude-spk p299,p303,p341 --gan --hier --mpd24 --lowband 4.5,30 {src} --out {run} --steps 6000 --lr 5e-5 --ramp 200 "
               f"--batch 12 --seg 32 --ckpt-every 500 --val data/p307_holdout.txt --hf-repo {REPO} {flags}")
        LOG.write(f"\nARM {arm}\n$ {cmd}\n")
        rc = subprocess.run(cmd, shell=True, cwd="/content/arms3/doosha", stdout=LOG, stderr=subprocess.STDOUT, env=env).returncode
        if rc:
            raise RuntimeError(f"{arm} exit {rc}")
        HfApi().upload_folder(folder_path=run, path_in_repo=f"decoder48/{arm}", repo_id=REPO, allow_patterns=["val.log", "*.clips.json"])
    LOG.write("FT2 DONE\n")
except BaseException as e:
    LOG.write(f"FAILED ft2: {e!r}\n")
    raise
